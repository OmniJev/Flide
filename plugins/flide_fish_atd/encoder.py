# SPDX-License-Identifier: Apache-2.0
# From fishaudio/realtime1-mini-atd at b7cab5a (audio_encoder_fish_atd.py), for windows a fixed number at a time.
"""The checkpoint's audio encoder as the release runs it (audio_encoder_fish_atd.FishAtdAudioEncoder, which
streaming_engine.AtdStreamingEngine calls with one window of 300 log-mel frames a chunk, in the model's type): three
stride-2 convolutions over each 100-frame block of the window, the blocks' 13 frames each in order (39 for a window), 32
pre-norm layers of rotary self-attention over the window's frames (a (255, 0) sliding window: causal over 39 frames),
a final LayerNorm and a two-layer projection to the decoder's width. A chunk reads rows [35, 39) of its window
(turn_detection.chunk_encoder_frames). Windows go through the encoder a fixed number at a time (`batch`,
FLIDE_FISH_ATD_WINDOWS, 4 by default), the last group of a call padded with windows of zeros, so every forward has
one shape (with CUDA graphs, one graph's replay) and each of its operations reads a window's own rows alone (the
convolutions each block, the products, norms and activations each row, attention within the window): a window's rows
are the same bits wherever it sits in a group and whatever shares it. The rotary table is the release's: made on the
host in float32 for max_source_positions rows and kept in bfloat16, applied in float32. Attention is the release's SDPA
path for one segment, the windows of a group its batch; the release runs FlashAttention's varlen kernel instead when
that package is installed, the same causal softmax attention. On a GPU SDPA runs the memory-efficient kernel
(gpu.tower_attention), as Flide's other towers do."""
from __future__ import annotations

import json
import logging
import os
import time
from pathlib import Path

import torch
from safetensors import safe_open
from torch import Tensor, nn
from torch.nn import functional as F

from flide.backbones.parallel import capturing
from flide.kernels import gpu


log = logging.getLogger("flide.fish_atd")
PREFIX = "audio_encoder."
BLOCK = 100   # mel frames a block the convolutions read on its own (2 * n_window)
WINDOWS = int(os.environ.get("FLIDE_FISH_ATD_WINDOWS", "4"))   # windows a forward of the encoder takes


def encoder_frames(mel_frames: int) -> int:
    """Encoder frames of `mel_frames` mel frames (get_feat_extract_output_lengths): three stride-2 convolutions over
    each block of 100."""
    leave = mel_frames % BLOCK
    feat_lengths = (leave - 1) // 2 + 1
    return (((feat_lengths - 1) // 2 + 1 - 1) // 2 + 1) + (mel_frames // BLOCK) * 13


def precompute_freqs_cis(seq_len: int, n_elem: int, base: float = 10000.0) -> Tensor:
    """Precompute RoPE cos/sin pairs stored in BF16 with shape ``[seq_len, n_elem // 2, 2]``."""
    freqs = 1.0 / (
        float(base) ** (torch.arange(0, n_elem, 2)[: (n_elem // 2)].float() / n_elem)
    )
    t = torch.arange(seq_len, device=freqs.device)
    freqs = torch.outer(t, freqs)
    freqs_cis = torch.polar(torch.ones_like(freqs), freqs)
    cache = torch.stack([freqs_cis.real, freqs_cis.imag], dim=-1)
    return cache.to(dtype=torch.bfloat16)


def apply_rotary_emb(x: Tensor, freqs_cis: Tensor) -> Tensor:
    """Apply interleaved complex rotary embeddings in fp32 and cast back to ``x.dtype``."""
    xshaped = x.float().reshape(*x.shape[:-1], -1, 2)
    if freqs_cis.ndim == 3:
        freqs_cis = freqs_cis.view(1, xshaped.size(1), 1, xshaped.size(3), 2)
    else:
        freqs_cis = freqs_cis.unsqueeze(2)
    x_out2 = torch.stack(
        [
            xshaped[..., 0] * freqs_cis[..., 0] - xshaped[..., 1] * freqs_cis[..., 1],
            xshaped[..., 1] * freqs_cis[..., 0] + xshaped[..., 0] * freqs_cis[..., 1],
        ],
        dim=-1,
    )
    return x_out2.flatten(3).type_as(x)


def normalize_audio_attention_window(value):
    if value is None:
        return None
    if len(value) != 2:
        raise ValueError(f"attention_window_size must have 2 entries, got {value!r}")
    left, right = int(value[0]), int(value[1])
    if left < -1 or right < -1:
        raise ValueError(f"attention window entries must be >= -1, got {(left, right)!r}")
    if left == -1 and right == -1:
        return None
    return (left, right)


def window_of_layer(c: dict, i: int):
    """A layer's (left, right) attention window, None for the whole segment (audio_attention_window_for_layer)."""
    first = c.get("first_layer_attention_window_size")
    if i == 0 and first is not None:
        return normalize_audio_attention_window(first)
    return normalize_audio_attention_window(c.get("attention_window_size", [255, 0]))


def attend(q: Tensor, k: Tensor, v: Tensor, window, scale: float) -> Tensor:
    """Attention within each window, q, k, v [windows, frames, heads, hd], as the release's SDPA path computes one
    segment (_sdpa_varlen_attention): the whole segment, causal, or a mask of the sliding window; the windows are the
    batch of one call."""
    n = q.shape[1]
    q, k, v = (t.transpose(1, 2) for t in (q, k, v))
    if window is None:
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=None, is_causal=False, scale=scale)
    elif window[1] == 0 and (window[0] < 0 or window[0] >= n - 1):
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=None, is_causal=True, scale=scale)
    else:
        left, right = window
        idx = torch.arange(n, device=q.device)
        mask = torch.ones((n, n), dtype=torch.bool, device=q.device)
        if left >= 0:
            mask &= idx.unsqueeze(0) >= idx.unsqueeze(1) - left
        if right >= 0:
            mask &= idx.unsqueeze(0) <= idx.unsqueeze(1) + right
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, is_causal=False, scale=scale)
    return out.transpose(1, 2)


class Attention(nn.Module):
    """FishAtdAudioAttention within each window, x [windows, frames, d_model]."""

    def __init__(self, size: int, heads: int, window):
        super().__init__()
        self.num_heads, self.head_dim = heads, size // heads
        if self.head_dim * heads != size:
            raise ValueError(f"d_model ({size}) must be divisible by heads ({heads})")
        self.scaling = self.head_dim ** -0.5
        self.k_proj = nn.Linear(size, size, bias=True)
        self.v_proj = nn.Linear(size, size, bias=True)
        self.q_proj = nn.Linear(size, size, bias=True)
        self.out_proj = nn.Linear(size, size, bias=True)
        self.window = window

    def forward(self, x: Tensor, freqs_cis: Tensor | None) -> Tensor:
        w, n = x.shape[:2]
        q = self.q_proj(x).reshape(w, n, self.num_heads, self.head_dim)
        k = self.k_proj(x).reshape(w, n, self.num_heads, self.head_dim)
        v = self.v_proj(x).reshape(w, n, self.num_heads, self.head_dim)
        if freqs_cis is not None:
            q = apply_rotary_emb(q, freqs_cis)
            k = apply_rotary_emb(k, freqs_cis)
        out = attend(q, k, v, self.window, self.scaling)
        return self.out_proj(out.reshape(w, n, -1).contiguous())


class Layer(nn.Module):
    """FishAtdAudioEncoderLayer: pre-norm attention and GELU MLP."""

    def __init__(self, c: dict, i: int):
        super().__init__()
        size = c["d_model"]
        self.self_attn = Attention(size, c["encoder_attention_heads"], window_of_layer(c, i))
        self.self_attn_layer_norm = nn.LayerNorm(size)
        self.fc1 = nn.Linear(size, c["encoder_ffn_dim"])
        self.fc2 = nn.Linear(c["encoder_ffn_dim"], size)
        self.final_layer_norm = nn.LayerNorm(size)

    def forward(self, x: Tensor, freqs_cis: Tensor | None) -> Tensor:
        x = x + self.self_attn(self.self_attn_layer_norm(x), freqs_cis)
        x = x + self.fc2(F.gelu(self.fc1(self.final_layer_norm(x))))
        if x.dtype == torch.float16:
            clamp = torch.finfo(x.dtype).max - 1000
            x = torch.clamp(x, min=-clamp, max=clamp)
        return x


class AudioEncoder(nn.Module):
    """FishAtdAudioEncoder for windows of `frames` mel frames; `encode` gives each window's rows `rows` (lo, hi),
    running them `batch` at a time."""

    def __init__(self, c: dict, frames: int, rows: tuple[int, int], batch: int = WINDOWS):
        super().__init__()
        if int(c.get("n_window", 50)) * 2 != BLOCK:
            raise NotImplementedError(f"fish_atd: n_window {c.get('n_window')}; the release takes 50")
        if frames <= 0 or frames % BLOCK:
            raise NotImplementedError(f"fish_atd: windows of {frames} mel frames; whole blocks of {BLOCK} only")
        mode = c.get("attention_segment_mode") or "block"
        n = encoder_frames(frames)
        if mode not in ("sample", "block") or \
                (mode == "block" and n > 13 * (int(c.get("n_window_infer", 800)) // BLOCK)):
            raise NotImplementedError(f"fish_atd: attention_segment_mode {mode!r} over {n} encoder frames")
        if not 0 <= rows[0] < rows[1] <= n:
            raise ValueError(f"fish_atd: rows {rows} of a window's {n} encoder frames")
        if batch < 1:
            raise ValueError(f"fish_atd: {batch} windows a forward (FLIDE_FISH_ATD_WINDOWS); one or more")
        self.c, self.frames, self.n, self.rows = c, frames, n, (int(rows[0]), int(rows[1]))
        self.batch = int(batch)
        self.mels = int(c.get("num_mel_bins", 128))
        ds, size = c["downsample_hidden_size"], c["d_model"]
        self.conv2d1 = nn.Conv2d(1, ds, 3, 2, padding=1)
        self.conv2d2 = nn.Conv2d(ds, ds, 3, 2, padding=1)
        self.conv2d3 = nn.Conv2d(ds, ds, 3, 2, padding=1)
        self.conv_out = nn.Linear(ds * ((((self.mels + 1) // 2 + 1) // 2 + 1) // 2), size, bias=False)
        self.layers = nn.ModuleList([Layer(c, i) for i in range(c["encoder_layers"])])
        self.ln_post = nn.LayerNorm(size)
        hidden = c.get("proj_hidden_dim") or size
        self.proj1 = nn.Linear(size, hidden)
        self.proj2 = nn.Linear(hidden, c["output_dim"])
        self.freqs_cis = None   # the rotary table's first `n` rows (`place`)
        self.graph = None

    @classmethod
    def load(cls, model_dir: str, raw: dict, device, dtype, weights: bool = True,
             batch: int = WINDOWS) -> "AudioEncoder":
        """The encoder of a checkpoint (its config.json read as `raw`) with its `audio_encoder.` tensors read strictly,
        in `dtype` on `device`, `batch` windows a forward; without `weights` the tensors are zeros (kernels depend on
        shapes only)."""
        state = None
        if weights:
            root = Path(model_dir)
            index = root / "model.safetensors.index.json"
            files = sorted(set(json.loads(index.read_text())["weight_map"].values())) if index.is_file() else \
                ["model.safetensors"]
            state = {}
            for name in files:
                with safe_open(str(root / name), framework="pt", device="cpu") as f:
                    state.update({k[len(PREFIX):]: f.get_tensor(k) for k in f.keys() if k.startswith(PREFIX)})
        return cls.place(raw, state, device, dtype, batch)

    @classmethod
    def place(cls, raw: dict, state: dict | None, device, dtype, batch: int = WINDOWS) -> "AudioEncoder":
        """The encoder of config `raw` from `state` (its tensors without the `audio_encoder.` prefix; None: zeros) in
        `dtype` on `device`, `batch` windows a forward, with the release's rotary table."""
        c = raw["audio_encoder_config"]
        td = raw.get("turn_detection") or {}
        frames = int(td.get("chunk_frames") or c.get("chunk_frames") or 300)
        rows = tuple(td.get("chunk_encoder_frames") or c.get("chunk_encoder_frames") or (35, 39))
        with torch.device("meta"):
            m = cls(c, frames, rows, batch)
        if state is None:
            m = m.to_empty(device=device).to(dtype)
            with torch.no_grad():
                for p in m.parameters():
                    p.zero_()
        else:
            m.load_state_dict(state, strict=True, assign=True)
            m = m.to(device=device, dtype=dtype)
        if c.get("pe_mode", "rope") == "rope":   # made on the host, as the release makes it, then moved
            table = precompute_freqs_cis(int(c.get("max_source_positions", 32000)),
                                         c["d_model"] // c["encoder_attention_heads"], base=c.get("rope_base", 10000.0))
            m.freqs_cis = table[: m.n].contiguous().to(device)
        return m.eval().requires_grad_(False)

    def forward(self, mel: Tensor) -> Tensor:
        """Every encoder row [windows, n, output_dim] of windows `mel` [windows, mel bins, frames], in the weights' type
        on their device, each window's from its own frames alone."""
        w = mel.shape[0]
        x = mel.transpose(1, 2).contiguous().view(-1, BLOCK, self.mels).transpose(1, 2).unsqueeze(1)
        # PyTorch's own convolution: cuDNN's gives a window other bits by its slot in the group on H200
        with torch.backends.cudnn.flags(enabled=False):
            x = F.gelu(self.conv2d1(x))
            x = F.gelu(self.conv2d2(x))
            x = F.gelu(self.conv2d3(x))
        b, c, f, t = x.size()
        x = self.conv_out(x.permute(0, 3, 1, 2).contiguous().view(b, t, c * f)).reshape(w, self.n, -1)
        for layer in self.layers:
            x = layer(x, self.freqs_cis)
        return self.proj2(F.gelu(self.proj1(self.ln_post(x))))

    def rows_of(self, mel: Tensor) -> Tensor:
        """Rows `rows` of windows [windows, mel bins, frames]: [windows, hi - lo, output_dim]."""
        lo, hi = self.rows
        return self(mel)[:, lo:hi]

    @torch.inference_mode()
    def encode(self, mel: Tensor) -> Tensor:
        """Rows `rows` of each window of `mel` [windows, mel bins, frames] (float32, any device), the windows' rows one
        after another: [windows * (hi - lo), output_dim] in the weights' type on their device. The windows go `batch`
        at a time, the last group padded with windows of zeros, through the one forward of that shape (the graph's
        replay, or eagerly)."""
        if mel.dim() != 3 or tuple(mel.shape[1:]) != (self.mels, self.frames):
            raise ValueError(f"fish_atd: mel windows {tuple(mel.shape)}; [windows, {self.mels}, {self.frames}]")
        p = self.conv2d1.weight
        k = (self.rows[1] - self.rows[0]) * self.proj2.out_features
        x = mel.to(device=p.device, dtype=p.dtype)
        out = torch.empty(mel.shape[0], k, device=p.device, dtype=p.dtype)
        with gpu.tower_attention(p.device):
            for a in range(0, mel.shape[0], self.batch):
                m = min(self.batch, mel.shape[0] - a)
                if self.graph is not None:
                    rows = self.graph.run(x[a: a + m])
                else:
                    group = x[a: a + m] if m == self.batch else torch.cat([x[a:], x.new_zeros(self.batch - m,
                                                                                               *x.shape[1:])])
                    rows = self.rows_of(group)
                out[a: a + m].copy_(rows[:m].reshape(m, k))
        return out.view(-1, self.proj2.out_features)

    def capture_graphs(self) -> None:
        """The CUDA graph of `batch` windows, captured now (`EncoderGraph`)."""
        self.graph = EncoderGraph(self)


class EncoderGraph:
    """The encoder of `batch` windows from a CUDA graph: every group has the same shape, so one graph serves every
    round, with the eager forward's kernels and bits."""

    def __init__(self, enc: AudioEncoder):
        self.enc = enc
        p = enc.conv2d1.weight
        self.mel = torch.zeros(enc.batch, enc.mels, enc.frames, device=p.device, dtype=p.dtype)
        self.out = torch.zeros(enc.batch, enc.rows[1] - enc.rows[0], enc.proj2.out_features, device=p.device,
                               dtype=p.dtype)
        t0 = time.perf_counter()
        with torch.inference_mode(), gpu.tower_attention(p.device):
            self._body()
            torch.cuda.synchronize(p.device)
            self.g = torch.cuda.CUDAGraph()
            with capturing(self.g, pool=torch.cuda.graph_pool_handle()):
                self._body()
            torch.cuda.synchronize(p.device)
        log.info("captured the audio encoder graph of %d windows in %.1fs", enc.batch, time.perf_counter() - t0)

    def _body(self) -> None:
        self.out.copy_(self.enc.rows_of(self.mel))

    def run(self, mel: Tensor) -> Tensor:
        """Rows `rows` of `batch` windows or fewer [windows, mel bins, frames] on the device, the slots past them zeros:
        [windows, hi - lo, output_dim] (the graph's output, until the next replay)."""
        m = mel.shape[0]
        self.mel[:m].copy_(mel)
        self.mel[m:].zero_()
        self.g.replay()
        return self.out[:m]

# SPDX-License-Identifier: Apache-2.0
