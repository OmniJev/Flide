"""The checkpoints' audio encoders and adaptors, as the release runs them (qwen_audio_jev.hf.audio_jev and
modeling_jev.encode_audio). Tiny: two strided convolutions, Qwen3 layers that read both ways inside blocks of four
frames and causally across blocks, then four frames joined into one decoder embedding. The full-size checkpoint
("base"): the same convolutions, 32 layers of rotary self-attention over the whole window with a depthwise convolution
over the values beside it (FSMN memory), then two frames joined and two adaptor layers of plain self-attention over the
clip's embeddings. A clip longer than a window (60 s) is
encoded window by window; the windows of one request are grouped by length and padded within a group, as the release
groups them, so every request's embeddings are the release's whatever else shares its round. On a GPU the layers'
attention runs PyTorch's memory-efficient kernel: cuDNN's, which PyTorch picks otherwise, builds a plan for every new
clip length (about 50 ms on an H200), and almost every clip has a length of its own. With CUDA graphs a window that runs
alone (`EncoderGraphs`) replays the graph of its size; the short ones of all the round's requests share replays of one
graph of BATCH windows."""
from __future__ import annotations

import json
import logging
import time
from pathlib import Path

import torch
from safetensors import safe_open
from torch import nn
from torch.nn import functional as F

from flide.backbones.parallel import capturing
from flide.kernels import gpu


log = logging.getLogger("flide.qwen_audio_jev")
STEP = 32   # encoder frames (after the two convolutions) between two graph sizes
SHORT = 8   # encoder frames: a window this short that runs alone (a live stream's 160 ms part has 4 or 5) runs in the
BATCH = 4   # graph of BATCH such windows, with the other short windows of the round (4: as fast alone as 1)


def _frames(n: int) -> int:
    """Encoder frames of `n` mel frames: two stride-2 convolutions."""
    return ((n + 1) // 2 + 1) // 2


def _valid(lengths: torch.Tensor, size: int) -> torch.Tensor:
    return torch.arange(size, device=lengths.device)[None, :] < lengths[:, None]


class Conv1d(nn.Module):
    def __init__(self, cin: int, cout: int):
        super().__init__()
        self.conv = nn.Conv1d(cin, cout, 3, stride=2, padding=1)

    def forward(self, x):
        return self.conv(x)


class TinyEncoder(nn.Module):
    """Qwen3 audio layers read both ways within each block of `block_causal_size` frames, causally across blocks."""

    def __init__(self, c: dict):
        from transformers.models.qwen3.configuration_qwen3 import Qwen3Config
        from transformers.models.qwen3.modeling_qwen3 import Qwen3DecoderLayer, Qwen3RMSNorm, Qwen3RotaryEmbedding

        super().__init__()
        size = c["encoder_dim"]
        self.conv1 = Conv1d(c["input_size"], c["conv_dim"])
        self.conv2 = Conv1d(c["conv_dim"], size)
        self.block_size = c["block_causal_size"]
        cfg = Qwen3Config(hidden_size=size, intermediate_size=c["intermediate_size"], num_hidden_layers=c["num_blocks"],
                          num_attention_heads=c["attention_heads"], num_key_value_heads=c["kv_heads"],
                          head_dim=c["head_dim"], rms_norm_eps=c["rms_norm_eps"], use_cache=False,
                          rope_parameters={"rope_type": "default", "rope_theta": c["rope_theta"]})
        cfg._attn_implementation = "sdpa"
        self.rotary_emb = Qwen3RotaryEmbedding(cfg)
        self.layers = nn.ModuleList([Qwen3DecoderLayer(cfg, i) for i in range(cfg.num_hidden_layers)])
        self.norm = Qwen3RMSNorm(size, eps=cfg.rms_norm_eps)

    def forward(self, speech: torch.Tensor, lengths: torch.Tensor):
        x = F.gelu(self.conv1(speech.transpose(1, 2)))
        x = F.gelu(self.conv2(x)).transpose(1, 2)
        lengths = ((lengths + 1) // 2 + 1) // 2
        valid = _valid(lengths, x.shape[1])
        positions = torch.arange(x.shape[1], device=x.device)
        blocks = positions // self.block_size
        mask = valid[:, None, None, :] & (blocks[None, :] <= blocks[:, None])
        rope = self.rotary_emb(x, positions[None, :])
        for layer in self.layers:
            x = layer(x, attention_mask=mask, position_embeddings=rope)
        return self.norm(x).masked_fill(~valid[..., None], 0), lengths


class FsmnAttention(nn.Module):
    """The full-size encoder's attention: rotary self-attention over the window's valid frames (the rotary table in
    float32, rounded to the activations' type, as the release computes it each call) plus a depthwise convolution over
    the masked values (FSMN memory) and the values themselves."""

    def __init__(self, size: int, heads: int, kernel: int, theta: float):
        super().__init__()
        self.heads, self.theta = heads, theta
        self.query = nn.Linear(size, size)
        self.key = nn.Linear(size, size, bias=False)
        self.value = nn.Linear(size, size)
        self.out = nn.Linear(size, size)
        self.fsmn_block = nn.Conv1d(size, size, kernel, groups=size, bias=False)
        self.padding = (kernel - 1) // 2

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        batch, time, size = x.shape
        hd = size // self.heads
        q, k, v = self.query(x), self.key(x), self.value(x)
        kept = v * mask[..., None]
        memory = self.fsmn_block(F.pad(kept.transpose(1, 2), (self.padding, self.padding)))
        memory = (memory.transpose(1, 2) + kept) * mask[..., None]
        q, k, v = [t.reshape(batch, time, self.heads, hd).transpose(1, 2) for t in (q, k, v)]
        freq = 1.0 / (self.theta ** (torch.arange(0, hd, 2, device=x.device).float() / hd))
        angle = torch.outer(torch.arange(time, device=x.device).float(), freq)
        angle = torch.cat((angle, angle), dim=-1)
        cos, sin = angle.cos().to(x.dtype)[None, None], angle.sin().to(x.dtype)[None, None]

        def rotate(t):
            left, right = t.chunk(2, dim=-1)
            return t * cos + torch.cat((-right, left), dim=-1) * sin

        o = F.scaled_dot_product_attention(rotate(q), rotate(k), v, attn_mask=mask[:, None, None, :], dropout_p=0.0)
        o = o.masked_fill(~mask[:, None, :, None], 0)
        return self.out(o.transpose(1, 2).reshape(batch, time, size)) + memory


class FsmnLayer(nn.Module):
    def __init__(self, c: dict):
        super().__init__()
        size = c["encoder_dim"]
        self.attn = FsmnAttention(size, c["attention_heads"], c["kernel_size"], c["rope_theta"])
        self.attn_ln = nn.LayerNorm(size)
        self.mlp = nn.Sequential(nn.Linear(size, size * 4), nn.GELU(), nn.Linear(size * 4, size))
        self.mlp_ln = nn.LayerNorm(size)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.attn_ln(x), mask)
        return x + self.mlp(self.mlp_ln(x))


class Encoder(nn.Module):
    """The full-size checkpoint's encoder: the convolutions, `num_blocks` FsmnLayers, a final LayerNorm. Frames past a
    window's length keep the values its padding gives (the release does not zero them)."""

    def __init__(self, c: dict):
        super().__init__()
        size = c["encoder_dim"]
        self.conv1, self.conv2 = Conv1d(c["input_size"], size), Conv1d(size, size)
        self.blocks = nn.ModuleList([FsmnLayer(c) for _ in range(c["num_blocks"])])
        self.ln_post = nn.LayerNorm(size)

    def layers(self, x: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        for block in self.blocks:
            x = block(x, valid)
        return self.ln_post(x)

    def forward(self, speech: torch.Tensor, lengths: torch.Tensor):
        x = F.gelu(self.conv1(speech.transpose(1, 2)))
        x = F.gelu(self.conv2(x)).transpose(1, 2)
        lengths = ((lengths + 1) // 2 + 1) // 2
        return self.layers(x, _valid(lengths, x.shape[1])), lengths


class AdaptorAttention(nn.Module):
    """Plain self-attention over a clip's embeddings: scores, softmax and products in the activations' type."""

    def __init__(self, size: int, heads: int):
        super().__init__()
        self.heads = heads
        self.w_qs, self.w_ks, self.w_vs, self.linear = [nn.Linear(size, size) for _ in range(4)]

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        batch, time, size = x.shape
        q, k, v = [f(x).reshape(batch, time, self.heads, -1).transpose(1, 2) for f in (self.w_qs, self.w_ks, self.w_vs)]
        scores = (q @ k.transpose(-2, -1)) / (q.shape[-1] ** 0.5)
        invalid = ~mask[:, None, None, :]
        p = scores.masked_fill(invalid, -float("inf")).softmax(-1).masked_fill(invalid, 0.0)
        return self.linear((p @ v).transpose(1, 2).reshape(batch, time, size))


class AdaptorFeedForward(nn.Module):
    def __init__(self, size: int):
        super().__init__()
        self.w_1, self.w_2 = nn.Linear(size, size // 4), nn.Linear(size // 4, size)

    def forward(self, x):
        return self.w_2(F.relu(self.w_1(x)))


class AdaptorLayer(nn.Module):
    def __init__(self, size: int, heads: int):
        super().__init__()
        self.self_attn = AdaptorAttention(size, heads)
        self.feed_forward = AdaptorFeedForward(size)
        self.norm1, self.norm2 = nn.LayerNorm(size, eps=1e-12), nn.LayerNorm(size, eps=1e-12)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        x = x + self.self_attn(self.norm1(x), mask)
        return x + self.feed_forward(self.norm2(x))


class Adaptor(nn.Module):
    """`k` encoder frames joined into one decoder embedding by a two-layer MLP, then the adaptor layers (none in Tiny)
    over the clip's embeddings."""

    def __init__(self, c: dict, hidden: int):
        super().__init__()
        self.k = c["adaptor_downsample_rate"]
        self.linear1 = nn.Linear(c["encoder_dim"] * self.k, c["adaptor_ffn_dim"])
        self.linear2 = nn.Linear(c["adaptor_ffn_dim"], hidden)
        self.blocks = nn.ModuleList([AdaptorLayer(hidden, c["adaptor_attention_heads"])
                                     for _ in range(c.get("adaptor_num_layers", 0))])

    def layers(self, x: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        for block in self.blocks:
            x = block(x, valid)
        return x

    def forward(self, x: torch.Tensor, lengths: torch.Tensor):
        batch, time, size = x.shape
        chunks = (time + self.k - 1) // self.k
        x = F.pad(x, (0, 0, 0, chunks * self.k - time)).reshape(batch, chunks, size * self.k)
        x = self.linear2(F.relu(self.linear1(x)))
        lengths = (lengths + self.k - 1) // self.k
        return self.layers(x, _valid(lengths, chunks)), lengths


class Audio(nn.Module):
    """Encoder and adaptor of a checkpoint (`variant` "tiny" or "base"); `encode` turns one request's clips into their
    decoder embeddings."""

    def __init__(self, c: dict, hidden: int, variant: str = "tiny"):
        super().__init__()
        if variant not in ("tiny", "base"):
            raise NotImplementedError(f"qwen_audio_jev: variant {variant!r}")
        self.c = c
        self.audio_encoder = TinyEncoder(c) if variant == "tiny" else Encoder(c)
        self.audio_adaptor = Adaptor(c, hidden)
        self.graphs = None

    @classmethod
    def load(cls, model_dir: str, raw: dict, device, weights: bool = True) -> "Audio":
        """Built on the CPU in bfloat16 as the release's from_pretrained builds it (the rotary table in float32), the
        checkpoint's encoder and adaptor tensors read in strictly, then moved to `device`; without `weights` the
        tensors are zeros (kernels depend on shapes only)."""
        from transformers.initialization import no_init_weights

        prev = torch.get_default_dtype()
        torch.set_default_dtype(torch.bfloat16)
        try:
            with no_init_weights():
                m = cls(raw["audio_config"], raw["hidden_size"], raw.get("variant", "tiny"))
        finally:
            torch.set_default_dtype(prev)
        if not weights:
            with torch.no_grad():
                for t in m.parameters():
                    t.zero_()
            return m.to(device).eval().requires_grad_(False)
        root = Path(model_dir)
        index = root / "model.safetensors.index.json"
        files = sorted(set(json.loads(index.read_text())["weight_map"].values())) if index.is_file() else \
            ["model.safetensors"]
        state = {}
        for name in files:
            with safe_open(str(root / name), framework="pt", device="cpu") as f:
                state.update({k: f.get_tensor(k) for k in f.keys() if k.startswith(("audio_encoder.", "audio_adaptor."))})
        m.load_state_dict(state, strict=True)
        return m.to(device).eval().requires_grad_(False)

    @torch.inference_mode()
    def encode(self, speech: list[torch.Tensor]) -> torch.Tensor:
        """Decoder embeddings [rows, hidden] of one request's clips ([frames, mel bins] each), clip after clip."""
        return self.encode_many([speech])[0]

    @torch.inference_mode()
    def encode_many(self, speeches: list[list[torch.Tensor]]) -> list[torch.Tensor]:
        """`encode` of several requests' clips: each request's windows grouped by length as the release groups them.
        With the graphs, a window that runs alone replays the graph of its size, and the short ones (SHORT encoder
        frames or fewer) of all the requests run BATCH at a time in the graph of BATCH windows, where a window's rows
        are the same bits whatever the other windows are (`EncoderGraphs.run_short`)."""
        c = self.c
        window = c["window_size"]
        p = self.audio_encoder.conv1.conv.weight
        outputs, short = {}, []
        with gpu.tower_attention(p.device):
            for r, speech in enumerate(speeches):
                chunks = [(i, start, value[start:start + window]) for i, value in enumerate(speech)
                          for start in range(0, len(value), window)]
                chunks.sort(key=lambda item: len(item[2]))
                bins, current = [], []
                for chunk in chunks:
                    if current and (len(current) >= c["max_windows_per_batch"]
                                    or len(chunk[2]) > len(current[-1][2]) + c["bin_threshold"]):
                        bins.append(current)
                        current = []
                    current.append(chunk)
                bins.append(current)
                for group in bins:
                    if self.graphs is not None and len(group) == 1:   # a window alone: its size's graph
                        item = group[0]
                        if _frames(len(item[2])) <= SHORT:
                            short.append(((r, item[0], item[1]), item[2]))
                        else:
                            outputs[(r, item[0], item[1])] = self.graphs.run(item[2].to(p.device, p.dtype))
                        continue
                    feats = nn.utils.rnn.pad_sequence([item[2].to(p.device, p.dtype) for item in group],
                                                      batch_first=True)
                    lengths = torch.tensor([len(item[2]) for item in group], device=p.device)
                    encoded, lengths = self.audio_encoder(feats, lengths)
                    adapted, lengths = self.audio_adaptor(encoded, lengths)
                    for item, value, n in zip(group, adapted, lengths.tolist()):
                        outputs[(r, item[0], item[1])] = value[:n]
            for at in range(0, len(short), BATCH):
                some = short[at: at + BATCH]
                for (key, _), rows in zip(some, self.graphs.run_short([w for _, w in some])):
                    outputs[key] = rows
        per: list[list] = [[] for _ in speeches]
        for key in sorted(outputs):
            per[key[0]].append(outputs[key])
        return [torch.cat(x) for x in per]

    def capture_graphs(self) -> None:
        """CUDA graphs of every window size, captured now (`EncoderGraphs`)."""
        self.graphs = EncoderGraphs(self)


class EncoderGraphs:
    """The encoder and adaptor of a window that runs alone, from CUDA graphs, one a size: its encoder frames rounded up
    to a multiple of STEP. The mel frames past the window are zero, so are the first convolution's frames past the
    window's own (as the second convolution's padding is when the window runs at its length), attention masks the
    encoder frames past the window, and the norm's output there is zero, as the release's padding does. Every row of
    the window then comes out as at its own length, but for the rounding of products over more rows. Short windows
    (SHORT encoder frames or fewer) run in one graph of BATCH windows of SHORT frames, each its own row of the batch:
    the products' shapes are the graph's, so a window's rows are the same bits beside any others or alone."""

    def __init__(self, audio: Audio):
        self.a = audio
        p = audio.audio_encoder.conv1.conv.weight
        self.dev, self.dt = p.device, p.dtype
        top = -(-_frames(audio.c["window_size"]) // STEP) * STEP
        self.sizes = list(range(STEP, top + 1, STEP))
        k = audio.audio_adaptor.k
        hidden, mels = audio.audio_adaptor.linear2.out_features, audio.c["input_size"]
        self.mel = torch.zeros(1, 4 * top, mels, device=self.dev, dtype=self.dt)
        self.n = torch.zeros(1, dtype=torch.long, device=self.dev)   # the window's mel frames
        self.out = torch.zeros(1, top // k, hidden, device=self.dev, dtype=self.dt)
        self.mel_short = torch.zeros(BATCH, 4 * SHORT, mels, device=self.dev, dtype=self.dt)
        self.n_short = torch.zeros(BATCH, dtype=torch.long, device=self.dev)
        self.out_short = torch.zeros(BATCH, SHORT // k, hidden, device=self.dev, dtype=self.dt)
        self.pool = torch.cuda.graph_pool_handle()
        self.graphs = {}
        t0 = time.perf_counter()
        with torch.inference_mode(), gpu.tower_attention(self.dev):
            # the largest first: the smaller ones reuse its memory; the short windows' graph last
            for size, bufs in [(s, (self.mel, self.n, self.out)) for s in sorted(self.sizes, reverse=True)] + \
                    [(SHORT, (self.mel_short, self.n_short, self.out_short))]:
                bufs[1].fill_(4 * size)
                self._body(size, *bufs)
                torch.cuda.synchronize(self.dev)
                g = torch.cuda.CUDAGraph()
                with capturing(g, pool=self.pool):
                    self._body(size, *bufs)
                torch.cuda.synchronize(self.dev)
                self.graphs[size if bufs[0] is self.mel else "short"] = g
        log.info("captured %d audio encoder graphs in %.1fs", len(self.graphs), time.perf_counter() - t0)

    def _body(self, size: int, mel: torch.Tensor, n: torch.Tensor, out: torch.Tensor) -> None:
        """Windows of `size` encoder frames, one a row of `mel` [windows, mel frames, bins] with `n` mel frames each,
        into `out` [windows, rows, hidden]."""
        enc, ada = self.a.audio_encoder, self.a.audio_adaptor
        n1 = (n + 1) // 2
        n2 = (n1 + 1) // 2
        h = F.gelu(enc.conv1(mel[:, :4 * size].transpose(1, 2)))
        h = h * (torch.arange(2 * size, device=self.dev) < n1[:, None]).to(h.dtype)[:, None, :]
        h = F.gelu(enc.conv2(h)).transpose(1, 2)
        pos = torch.arange(size, device=self.dev)
        valid = pos < n2[:, None]
        if isinstance(enc, TinyEncoder):
            blocks = pos // enc.block_size
            mask = valid[:, None, None, :] & (blocks[None, :] <= blocks[:, None])
            rope = enc.rotary_emb(h, pos[None, :])
            for layer in enc.layers:
                h = layer(h, attention_mask=mask, position_embeddings=rope)
            h = enc.norm(h)
        else:   # attention over the valid frames only, the rotary table of the graph's size (a row's angle is its own)
            h = enc.layers(h, valid)
        # zero past the window, as the adaptor's own padding is when the window runs alone
        h = h.masked_fill(~valid[..., None], 0).reshape(mel.shape[0], size // ada.k, -1)
        h = ada.linear2(F.relu(ada.linear1(h)))
        if len(ada.blocks):
            h = ada.layers(h, torch.arange(size // ada.k, device=self.dev) < (n2[:, None] + ada.k - 1) // ada.k)
        out[:, :size // ada.k].copy_(h)

    def run(self, feats: torch.Tensor) -> torch.Tensor:
        """Decoder rows of one window [frames, mel bins] on the device."""
        n = feats.shape[0]
        frames = _frames(n)
        size = -(-frames // STEP) * STEP
        self.mel[0, :n].copy_(feats)
        self.mel[0, n:4 * size].zero_()
        self.n.fill_(n)
        self.graphs[size].replay()
        return self.out[0, :-(-frames // self.a.audio_adaptor.k)].clone()

    def run_short(self, windows: list[torch.Tensor]) -> list[torch.Tensor]:
        """Decoder rows of up to BATCH short windows ([frames, mel bins] each, on the host) from one replay, the inputs
        sent without waiting for the device."""
        staged = torch.zeros(BATCH, 4 * SHORT, self.mel_short.shape[-1], dtype=windows[0].dtype, pin_memory=True)
        n = torch.zeros(BATCH, dtype=torch.long, pin_memory=True)
        for i, w in enumerate(windows):
            staged[i, :len(w)] = w
            n[i] = len(w)
        self.mel_short.copy_(staged.to(self.dev, non_blocking=True))
        self.n_short.copy_(n, non_blocking=True)
        self.graphs["short"].replay()
        out = self.out_short.clone()
        k = self.a.audio_adaptor.k
        return [out[i, :-(-_frames(len(w)) // k)] for i, w in enumerate(windows)]

# SPDX-License-Identifier: Apache-2.0 AND MIT AND BSD-3-Clause
