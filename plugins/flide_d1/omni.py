"""d1-omni-600M (LiquidAI, model_type d1_omni): an encoder read both ways and a decision head, as its release's
modeling_d1.py, encoder.py, prompt.py, vision.py and audio.py run it.

Each question is one sequence over its state, `<bos> <state> state <q> instructions` and per option `<opt> <mask>
text </opt>`, then `<decide>` (delimiters from the tokenizer's reserved block, `<|name|>` in caller text written
`<¦name¦>`), its options' text cut to an even share of the option budget and the state cut on the right to the room
left. The trunk (LFM2.5-Encoder-350M) reads every sequence both ways: attention without a causal mask, a centred 3-tap
convolution. The head adds a question-type embedding, runs two pre-norm transformer layers over the sequence's text
positions and scores the hidden state at each option's `<mask>`; a text request's scores take the checkpoint's
temperature per question kind and option count, and a noul is read as [false, true].

Pictures (`images`) or one clip (`audio`: a 16 kHz mono 16-bit WAV) head every sequence as a prefix of embeddings that
never reads the text (its attention stays inside it and its last position's convolution reads nothing to its right),
so the prefix is one shared start under attention "blocks" and runs once a request. Pictures go through LFM2-VL's
tiling, a SigLIP2 NaFlex tower and a pixel-unshuffle projector; a clip through a log-mel front end, a FastConformer,
an adapter and a residual. With media the text is cut to the checkpoint's image or audio length, a noul without
criteria reads "no" and "yes", no temperature applies, and after a clip a choice's options are written `option_000:
text` and a noul's `false: no`, `true: yes`, as they were trained.
"""
from __future__ import annotations

import io
import json
import math
import re
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from flide import backbones
from flide.api.answers import make_choice, make_noul, make_score
from flide.api.schema import SystemOneRequest, SystemOneResponse, Usage
from flide.backbones.base import Backbone
from flide.formats import register
from flide.formats.base import FINAL, Format, Plan, Read

QTYPES = {"choice": 0, "score": 1, "noul": 2}
DELIM = {"state": "<|reserved_7|>", "q": "<|reserved_8|>", "opt": "<|reserved_9|>", "opt_end": "<|reserved_10|>",
         "decide": "<|reserved_11|>"}
MARKER = "<|mask|>"
MEDIA = "<|reserved_13|>"   # the media prefix's placeholder: the prompt never writes it, escaped text cannot
_SPECIAL = re.compile(r"<\|([A-Za-z0-9_]+)\|>")
YES_NO = {"false": "no", "true": "yes"}   # how picture and clip questions were trained
HEAD = "hidden"
SAMPLE_RATE, MIN_SAMPLES, MAX_SECONDS = 16000, 8000, 30


# ---------------------------------------------------------------------------------------------------------- prompt

def escape(text: str) -> str:
    """`<|name|>` -> `<¦name¦>`, so caller text cannot write a delimiter or marker token."""
    return _SPECIAL.sub(r"<¦\1¦>", text)


def serialize(state: Any) -> str:
    return state if isinstance(state, str) else json.dumps(state, ensure_ascii=False)


def criterion(value: Any) -> str:
    return value if isinstance(value, str) else json.dumps(value, ensure_ascii=False, separators=(", ", ": "),
                                                           default=str)


def _given(model) -> dict:
    if model is None:
        return {}
    if isinstance(model, dict):
        return model
    return {k: getattr(model, k) for k in model.model_fields_set} | dict(model.model_extra or {})


def options_text(q, noul_default: dict | None = None, audio: bool = False) -> list[str]:
    """Option texts in the model's order; a noul is [false, true]."""
    if q.type == "choice":
        if audio:
            return [f"option_{i:03d}: {criterion(k if v is None or v == '' else v)}"
                    for i, (k, v) in enumerate(q.criteria.items())]
        return [k if v is None or v == "" else f"{k}: {criterion(v)}" for k, v in q.criteria.items()]
    if q.type == "score":
        return [f"level {i}: {criterion(c)}" for i, c in enumerate(q.criteria)]
    if audio:
        return ["false: no", "true: yes"]
    crit = _given(q.criteria) or noul_default or {}
    false, true = crit.get("false", crit.get("no")), crit.get("true", crit.get("yes"))
    return ["false: " + (criterion(false) if false not in (None, "") else "no, the statement does not hold"),
            "true: " + (criterion(true) if true not in (None, "") else "yes, the statement holds")]


def encode(tok, state: Any, q, max_len: int, noul_default: dict | None = None, audio: bool = False,
           per_option: int = 24) -> tuple[list[int], list[int]]:
    """Token ids of one question over one state and each option marker's position: the option block gets
    max(96, min(24 k + 32, max_len / 2)) tokens, shared out evenly; the state is cut on the right to what is left."""
    ids_of = tok.convert_tokens_to_ids
    enc = lambda s: tok(escape(s), add_special_tokens=False)["input_ids"]  # noqa: E731
    opts = options_text(q, noul_default, audio)
    budget = max(96, min(len(opts) * per_option + 32, max_len // 2))
    per = max(2, (budget - 3 * len(opts)) // len(opts))
    question = ([ids_of(DELIM["q"])] + enc(str(q.instructions)))[: max(16, budget)]
    markers = []
    for text in opts:
        markers.append(len(question) + 1)
        question += [ids_of(DELIM["opt"]), ids_of(MARKER)] + enc(" " + text)[:per] + [ids_of(DELIM["opt_end"])]
    question.append(ids_of(DELIM["decide"]))
    room = max(0, max_len - len(question) - 2)
    state_ids = [ids_of(DELIM["state"])] + enc(serialize(state))[:room]
    ids = ([tok.bos_token_id] + state_ids + question)[:max_len]
    markers = [m + 1 + len(state_ids) for m in markers]
    if markers[-1] >= max_len:
        raise ValueError("the options do not fit in the context")
    return ids, markers


def temperature_key(q) -> str:
    k = 2 if q.type == "noul" else len(q.criteria)
    return f"{q.type}:" + ("2" if k <= 2 else "3-5" if k <= 5 else "6-10" if k <= 10 else "11+")


# ---------------------------------------------------------------------------------------------------------- media

TILE, PATCH, MAX_PATCHES = 512, 16, 1024


def layout(width: int, height: int) -> dict:
    """LFM2-VL's smart resize, tile grid and thumbnail (64 to 256 projected patches a crop)."""
    if min(width, height) < 1:
        raise ValueError("images: an empty image")
    factor, maximum, minimum = 32, 256 * 1024, 64 * 1024
    h, w = max(factor, round(height / factor) * factor), max(factor, round(width / factor) * factor)
    if h * w > maximum:
        beta = math.sqrt(height * width / maximum)
        h = max(factor, math.floor(height / beta / factor) * factor)
        w = max(factor, math.floor(width / beta / factor) * factor)
    elif h * w < minimum:
        beta = math.sqrt(minimum / (height * width))
        h = math.ceil(height * beta / factor) * factor
        w = math.ceil(width * beta / factor) * factor
    large = max(16, round(height / factor) * factor) * max(16, round(width / factor) * factor) > maximum * 2
    grid = (1, 1)
    if large:
        ratios = sorted({(x, y) for n in range(2, 11) for x in range(1, n + 1) for y in range(1, n + 1)
                         if 2 <= x * y <= 10}, key=lambda r: r[0] * r[1])
        best = float("inf")
        for ratio in ratios:
            diff = abs(width / height - ratio[0] / ratio[1])
            if diff < best or (diff == best and width * height > 0.5 * TILE * TILE * ratio[0] * ratio[1]):
                grid, best = ratio, diff
    return {"grid": grid, "thumbnail": (h, w), "tiled": large}


def picture(image) -> dict:
    """One RGB picture as SigLIP2 NaFlex inputs for its tiles and thumbnail (in [-1, 1], 16 px patches)."""
    from torchvision.transforms.v2 import functional as tvf

    image = image.convert("RGB")
    plan = layout(*image.size)
    x = tvf.pil_to_tensor(image)
    crops = []
    if plan["tiled"]:
        gw, gh = plan["grid"]
        big = tvf.resize(x, [gh * TILE, gw * TILE], interpolation=tvf.InterpolationMode.BILINEAR, antialias=True)
        crops = [big[:, r * TILE:(r + 1) * TILE, c * TILE:(c + 1) * TILE] for r in range(gh) for c in range(gw)]
    crops.append(tvf.resize(x, list(plan["thumbnail"]), interpolation=tvf.InterpolationMode.BILINEAR, antialias=True))
    pixels, shapes, masks = [], [], []
    for crop in crops:
        crop = tvf.normalize(crop.to(torch.float32), [127.5] * 3, [127.5] * 3)
        _, h, w = crop.shape
        ph, pw = h // PATCH, w // PATCH
        patches = crop.reshape(3, ph, PATCH, pw, PATCH).permute(1, 3, 2, 4, 0).reshape(ph * pw, 3 * PATCH * PATCH)
        pixels.append(F.pad(patches, (0, 0, 0, MAX_PATCHES - ph * pw)))
        shapes.append([ph, pw])
        masks.append(torch.arange(MAX_PATCHES) < ph * pw)
    return {"pixel_values": torch.stack(pixels), "spatial_shapes": torch.tensor(shapes),
            "pixel_attention_mask": torch.stack(masks).to(torch.int32)}


def picture_rows(inputs: dict) -> int:
    return sum(h * w // 4 for h, w in inputs["spatial_shapes"].tolist())


def read_clip(ref: str) -> torch.Tensor:
    """A clip as the release's audio.waveform reads one: 16 kHz mono 16-bit samples over 32768 in float32 [1, N],
    cut to 30 s and padded with zeros to 0.5 s. The clip is a data URL or base64 string of a WAV file."""
    import wave

    import numpy as np

    from flide.formats.base import media_bytes

    if not isinstance(ref, str):
        raise ValueError("audio: a data URL or base64 string of a WAV file")
    try:
        with wave.open(io.BytesIO(media_bytes(ref, "audio"))) as f:
            if f.getsampwidth() != 2 or f.getnchannels() != 1 or f.getframerate() != SAMPLE_RATE:
                raise ValueError(f"audio: a 16 kHz mono 16-bit PCM WAV, not {f.getframerate()} Hz, "
                                 f"{f.getnchannels()} channels, {8 * f.getsampwidth()} bits")
            x = np.frombuffer(f.readframes(f.getnframes()), dtype="<i2")
    except (wave.Error, EOFError) as exc:
        raise ValueError(f"audio: not a readable WAV file ({exc})") from None
    x = x[: MAX_SECONDS * SAMPLE_RATE].astype(np.float32) / np.float32(32768.0)
    if len(x) < MIN_SAMPLES:
        x = np.pad(x, (0, MIN_SAMPLES - len(x)))
    return torch.from_numpy(x)[None]


def clip_rows(samples: int) -> int:
    """Prefix rows of a clip: its 10 ms frames, three stride-2 subsamplings."""
    n = samples // 160
    for _ in range(3):
        n = (n - 1) // 2 + 1
    return n


# ---------------------------------------------------------------------------------------------------------- modules

class DecisionHead(nn.Module):
    """A question-type embedding, two pre-norm transformer layers over the text positions, one MLP scoring each
    option marker (the release's encoder.DecisionHead, its module names)."""

    def __init__(self, d: int, layers: int):
        super().__init__()
        self.type_emb = nn.Embedding(3, d)
        layer = nn.TransformerEncoderLayer(d, d // 64, 4 * d, 0.0, batch_first=True, norm_first=True)
        self.head = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.scorer = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d), nn.GELU(), nn.Linear(d, 1))

    def forward(self, h, pad, marker_pos, marker_mask, qtype):
        h = h + self.type_emb(qtype)[:, None, :]
        for layer in self.head.layers:
            h = layer(h, src_key_padding_mask=~pad)
        g = torch.gather(h, 1, marker_pos[:, :, None].expand(-1, -1, h.size(-1)))
        return self.scorer(g).squeeze(-1).float().masked_fill(~marker_mask, -1e4)


class Projector(nn.Module):
    """LFM2-VL's 2x2 pixel unshuffle and two-layer GELU MLP into the trunk's width."""

    def __init__(self, vision_dim: int, hidden: int, out: int, factor: int = 2):
        super().__init__()
        self.factor = factor
        self.linear_1 = nn.Linear(vision_dim * factor ** 2, hidden)
        self.linear_2 = nn.Linear(hidden, out)

    def forward(self, x):
        b, h, w, c = x.shape
        f = self.factor
        x = x.reshape(b, h, w // f, c * f).permute(0, 2, 1, 3)
        x = x.reshape(b, w // f, h // f, c * f * f).permute(0, 2, 1, 3)
        return self.linear_2(F.gelu(self.linear_1(x))).reshape(b, -1, self.linear_2.out_features)


class Vision(nn.Module):
    """The SigLIP2 NaFlex tower (transformers', SDPA) and the projector, named as the checkpoint names them."""

    def __init__(self, cfg: dict, projector_hidden: int, out: int):
        super().__init__()
        from transformers import Siglip2VisionConfig, Siglip2VisionModel

        c = Siglip2VisionConfig(**cfg)
        c._attn_implementation = "sdpa"
        self.tower = Siglip2VisionModel(c)
        self.projector = Projector(c.hidden_size, projector_hidden, out)

    def forward(self, pics: list) -> torch.Tensor:
        """[P, D] prefix rows: every picture's tiles then thumbnail, pictures in order."""
        param = next(self.tower.parameters())
        out = []
        for inputs in pics:
            inputs = {k: v.to(param.device, dtype=param.dtype if k == "pixel_values" else v.dtype)
                      for k, v in inputs.items()}
            hidden = self.tower(**inputs).last_hidden_state
            for i, (h, w) in enumerate(inputs["spatial_shapes"].tolist()):
                out.append(self.projector(hidden[i: i + 1, : h * w].reshape(1, h, w, -1)))
        return torch.cat(out, dim=1)[0]


def slaney_filterbank(sr: int = SAMPLE_RATE, n_fft: int = 512, n_mels: int = 128):
    """librosa.filters.mel(sr, n_fft, n_mels, norm="slaney") in float32, computed as librosa computes it."""
    import numpy as np

    f_sp, min_log_hz, logstep = 200.0 / 3, 1000.0, np.log(6.4) / 27.0
    min_log_mel = min_log_hz / f_sp

    def hz_to_mel(f):
        f = np.asanyarray(f, dtype=np.float64)[()]
        return min_log_mel + np.log(f / min_log_hz) / logstep if f >= min_log_hz else f / f_sp

    def mel_to_hz(m):
        m = np.asanyarray(m, dtype=np.float64)
        f = f_sp * m
        high = m >= min_log_mel
        f[high] = min_log_hz * np.exp(logstep * (m[high] - min_log_mel))
        return f

    weights = np.zeros((n_mels, 1 + n_fft // 2), dtype=np.float32)
    mel_f = mel_to_hz(np.linspace(hz_to_mel(0.0), hz_to_mel(sr / 2), n_mels + 2))
    fdiff = np.diff(mel_f)
    ramps = np.subtract.outer(mel_f, np.fft.rfftfreq(n=n_fft, d=1.0 / sr))
    for i in range(n_mels):
        weights[i] = np.maximum(0, np.minimum(-ramps[i] / fdiff[i], ramps[i + 2] / fdiff[i + 1]))
    weights *= (2.0 / (mel_f[2:n_mels + 2] - mel_f[:n_mels]))[:, np.newaxis]
    return weights


class MelFrontend(nn.Module):
    """NeMo's FilterbankFeatures in eval mode, in float32 on the model's device: preemphasis, |STFT|^2, Slaney mel,
    log, per-feature normalization."""

    def __init__(self, features: int = 128, n_fft: int = 512, window: int = 400, hop: int = 160):
        super().__init__()
        self.n_fft, self.window, self.hop, self.features = n_fft, window, hop, features
        self._fb = None

    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x = x.float()
        n = torch.tensor([x.shape[1]], device=x.device)
        frames = torch.floor_divide(n + self.n_fft // 2 * 2 - self.n_fft, self.hop)
        x = torch.cat((x[:, :1], x[:, 1:] - 0.97 * x[:, :-1]), dim=1)
        window = torch.hann_window(self.window, periodic=False).to(x.device)   # built on the CPU, as NeMo does
        x = torch.stft(x, n_fft=self.n_fft, hop_length=self.hop, win_length=self.window, center=True,
                       window=window, return_complex=True, pad_mode="constant")
        x = torch.sqrt(torch.view_as_real(x).pow(2).sum(-1)).pow(2.0)
        if self._fb is None or self._fb.device != x.device:
            self._fb = torch.from_numpy(slaney_filterbank(n_fft=self.n_fft, n_mels=self.features))[None].to(x.device)
        x = torch.log(torch.matmul(self._fb, x) + 2 ** -24)
        valid = torch.arange(x.shape[2], device=x.device)[None] < frames[:, None]
        count = valid.sum(1)
        mean = torch.where(valid[:, None], x, 0.0).sum(2) / count[:, None]
        std = torch.sqrt(torch.where(valid[:, None], x - mean[:, :, None], 0.0).pow(2).sum(2) / (count[:, None] - 1.0))
        x = (x - mean[:, :, None]) / (std.masked_fill(std.isnan(), 0.0) + 1e-5)[:, :, None]
        return x.masked_fill(~valid[:, None], 0.0), frames


def _time_mask(x: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
    t = torch.arange(x.shape[2], device=x.device)[None] < lengths.long()[:, None]
    return t[:, None, :, None].to(x.dtype)


class ConvSubsampling(nn.Module):
    """8x time subsampling: a 3x3 stride-2 convolution, two depthwise-separable stride-2 ones, a linear."""

    def __init__(self, feat_in: int, channels: int, d_model: int):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(1, channels, 3, 2, 1), nn.ReLU(True),
            nn.Conv2d(channels, channels, 3, 2, 1, groups=channels), nn.Conv2d(channels, channels, 1), nn.ReLU(True),
            nn.Conv2d(channels, channels, 3, 2, 1, groups=channels), nn.Conv2d(channels, channels, 1), nn.ReLU(True))
        freq = feat_in
        for _ in range(3):
            freq = (freq - 1) // 2 + 1
        self.out = nn.Linear(channels * freq, d_model)

    def forward(self, x, lengths):
        x = x.unsqueeze(1)
        lengths = lengths.float()
        for layer in self.conv:
            x = x * _time_mask(x, lengths)
            x = layer(x)
            if isinstance(layer, nn.Conv2d) and layer.stride != (1, 1):
                lengths = torch.div(lengths + 2 - 3, 2, rounding_mode="floor") + 1
        x = x * _time_mask(x, lengths)
        b, c, t, f = x.shape
        return self.out(x.transpose(1, 2).reshape(b, t, c * f)), lengths.long()


class FeedForward(nn.Module):
    def __init__(self, d: int, d_ff: int):
        super().__init__()
        self.linear1, self.linear2 = nn.Linear(d, d_ff), nn.Linear(d_ff, d)

    def forward(self, x):
        return self.linear2(F.silu(self.linear1(x)))


class RelPositionAttention(nn.Module):
    """Transformer-XL relative-position attention with per-layer biases u and v."""

    def __init__(self, d: int, heads: int):
        super().__init__()
        self.h, self.d_k = heads, d // heads
        self.linear_q, self.linear_k, self.linear_v = nn.Linear(d, d), nn.Linear(d, d), nn.Linear(d, d)
        self.linear_out = nn.Linear(d, d)
        self.linear_pos = nn.Linear(d, d, bias=False)
        self.pos_bias_u = nn.Parameter(torch.zeros(heads, self.d_k))
        self.pos_bias_v = nn.Parameter(torch.zeros(heads, self.d_k))

    def forward(self, x, pos_emb, mask):
        b, t, _ = x.shape
        q = self.linear_q(x).view(b, t, self.h, self.d_k)
        k = self.linear_k(x).view(b, t, self.h, self.d_k).transpose(1, 2)
        v = self.linear_v(x).view(b, t, self.h, self.d_k).transpose(1, 2)
        p = self.linear_pos(pos_emb).view(1, -1, self.h, self.d_k).transpose(1, 2)
        ac = torch.matmul((q + self.pos_bias_u).transpose(1, 2), k.transpose(-2, -1))
        bd = torch.matmul((q + self.pos_bias_v).transpose(1, 2), p.transpose(-2, -1))
        bh, hh, qlen, pos_len = bd.shape
        bd = F.pad(bd, (1, 0)).view(bh, hh, pos_len + 1, qlen)[:, :, 1:].view(bh, hh, qlen, pos_len)
        scores = (ac + bd[:, :, :, :t]) / math.sqrt(self.d_k)
        scores = scores.masked_fill(mask[:, None], -10000.0)
        attn = torch.softmax(scores, dim=-1).masked_fill(mask[:, None], 0.0)
        return self.linear_out(torch.matmul(attn, v).transpose(1, 2).reshape(b, t, -1))


class ConvModule(nn.Module):
    def __init__(self, d: int, kernel: int):
        super().__init__()
        self.pointwise_conv1 = nn.Conv1d(d, 2 * d, 1)
        self.depthwise_conv = nn.Conv1d(d, d, kernel, groups=d)
        self.batch_norm = nn.BatchNorm1d(d)
        self.pointwise_conv2 = nn.Conv1d(d, d, 1)
        self.pad = (kernel - 1) // 2

    def forward(self, x, pad_mask):
        x = F.glu(self.pointwise_conv1(x.transpose(1, 2)), dim=1)
        x = self.depthwise_conv(F.pad(x.masked_fill(pad_mask[:, None], 0.0), (self.pad, self.pad)))
        return self.pointwise_conv2(F.silu(self.batch_norm(x))).transpose(1, 2)


class ConformerLayer(nn.Module):
    def __init__(self, d: int, d_ff: int, heads: int, kernel: int):
        super().__init__()
        self.norm_feed_forward1, self.feed_forward1 = nn.LayerNorm(d), FeedForward(d, d_ff)
        self.norm_self_att, self.self_attn = nn.LayerNorm(d), RelPositionAttention(d, heads)
        self.norm_conv, self.conv = nn.LayerNorm(d), ConvModule(d, kernel)
        self.norm_feed_forward2, self.feed_forward2 = nn.LayerNorm(d), FeedForward(d, d_ff)
        self.norm_out = nn.LayerNorm(d)

    def forward(self, x, pos_emb, att_mask, pad_mask):
        x = x + self.feed_forward1(self.norm_feed_forward1(x)) * 0.5
        x = x + self.self_attn(self.norm_self_att(x), pos_emb, att_mask)
        x = x + self.conv(self.norm_conv(x), pad_mask)
        x = x + self.feed_forward2(self.norm_feed_forward2(x)) * 0.5
        return self.norm_out(x)


class Conformer(nn.Module):
    def __init__(self, cfg: dict):
        super().__init__()
        d = cfg["d_model"]
        self.d_model = d
        self.pre_encode = ConvSubsampling(cfg["feat_in"], cfg["subsampling_conv_channels"], d)
        self.layers = nn.ModuleList(ConformerLayer(d, d * cfg["ff_expansion_factor"], cfg["n_heads"],
                                                   cfg["conv_kernel_size"]) for _ in range(cfg["n_layers"]))

    def pos_emb(self, t: int, device) -> torch.Tensor:
        """Sinusoids for relative positions t-1 .. -(t-1), built on the CPU, as NeMo does."""
        positions = torch.arange(t - 1, -t, -1, dtype=torch.float32)[:, None]
        div = torch.exp(torch.arange(0, self.d_model, 2, dtype=torch.float32) * -(math.log(10000.0) / self.d_model))
        pe = torch.zeros(len(positions), self.d_model)
        pe[:, 0::2], pe[:, 1::2] = torch.sin(positions * div), torch.cos(positions * div)
        return pe[None].to(device)

    def forward(self, mel, lengths):
        x, lengths = self.pre_encode(mel.transpose(1, 2), lengths)
        t = x.shape[1]
        valid = torch.arange(t, device=x.device)[None] < lengths[:, None]
        att_mask = ~(valid[:, None, :] & valid[:, :, None])
        pos_emb = self.pos_emb(t, x.device).to(x.dtype)
        for layer in self.layers:
            x = layer(x, pos_emb, att_mask, ~valid)
        return x, lengths


class Adapter(nn.Module):
    def __init__(self, d_in: int, d_out: int):
        super().__init__()
        self.norm, self.linear_1, self.linear_2 = nn.LayerNorm(d_in), nn.Linear(d_in, d_out), nn.Linear(d_out, d_out)

    def forward(self, x):
        return self.linear_2(F.gelu(self.linear_1(self.norm(x))))


class Residual(nn.Module):
    def __init__(self, d: int, width: int):
        super().__init__()
        self.ln, self.down, self.up = nn.LayerNorm(d), nn.Linear(d, width), nn.Linear(width, d)

    def forward(self, x):
        return x + self.up(F.gelu(self.down(self.ln(x))))


class Audio(nn.Module):
    """The log-mel front end, the FastConformer, the adapter and the residual, named as the checkpoint names them."""

    def __init__(self, cfg: dict, out: int):
        super().__init__()
        self.frontend = MelFrontend(cfg["feat_in"])
        self.encoder = Conformer(cfg)
        self.adapter = Adapter(cfg["d_model"], out)
        self.residual = Residual(out, cfg["residual_width"])

    def forward(self, wave: torch.Tensor) -> torch.Tensor:
        """[P, D] prefix rows of one clip [1, N] (read_clip)."""
        param = next(self.encoder.parameters())
        mel, frames = self.frontend(wave.to(param.device))
        x, lengths = self.encoder(mel.to(param.dtype), frames)
        return self.residual(self.adapter(x[:, : int(lengths[0])]))[0]


# ---------------------------------------------------------------------------------------------------------- backbone

def conv_next(T: int, Tp: int, cu_prefix: torch.Tensor, cu_suffix: torch.Tensor, branch: torch.Tensor) -> torch.Tensor:
    """[T] stream index of each token's next token in its own sequence, T where there is none: a prefix's last token
    reads nothing after it (a branch never feeds its prefix), a branch's last token nothing either."""
    dev = branch.device
    t = torch.arange(T, device=dev)
    out = torch.full((T,), T, dtype=torch.long, device=dev)
    if Tp:
        jp = torch.bucketize(t[:Tp], cu_prefix[1:], right=True)
        out[:Tp] = torch.where(t[:Tp] + 1 < cu_prefix[jp + 1], t[:Tp] + 1, T)
    if T > Tp:
        end = Tp + cu_suffix[branch[Tp:] + 1]
        out[Tp:] = torch.where(t[Tp:] + 1 < end, t[Tp:] + 1, T)
    return out


def _centred(base):
    class Centred(base):
        """The fused LFM2 layers with the encoder's centred convolution: taps [T, 2] give each token's previous and
        next token in its own sequence (T: none, the zero padding); attention by the key ranges alone, which the
        "blocks" plans spell out whole (a sequence read both ways)."""

        exact_ranges = True

        def conv(self, bx, weight, taps):
            T, C = bx.shape
            padded = torch.cat([bx, bx.new_zeros(1, C)])
            w = weight.float()
            acc = bx.float() * w[:, 1]
            acc += padded.index_select(0, taps[:, 0]).float() * w[:, 0]
            acc += padded.index_select(0, taps[:, 1]).float() * w[:, 2]
            return acc.to(bx.dtype)

    return Centred


LADDER = (tuple(range(64, 512, 32)) + tuple(range(512, 4096, 64)) + tuple(range(4096, 8192, 128))
          + tuple(range(8192, 16384, 256)) + tuple(range(16384, 65537, 1024)))   # to the 64k-token micro-batch budget


class D1OmniTrunk(Backbone):
    """The trunk read both ways on flide's LFM2 layers (attention "blocks": a sequence of its own is one block;
    a media prefix sees itself, each text branch the prefix and itself), and the media encoders and decision head the
    family reads. With CUDA graphs, a micro-batch of up to LADDER[-1] tokens is padded to the next rung of the ladder and
    replayed from that rung's graph: its embeddings (media rows written in before), positions, attention metadata and
    convolution taps staged in fixed buffers, padding tokens jobs of their own that see only themselves and read zeros
    around them; the graph gives every row's final-norm hidden state."""

    model_types = ("d1_omni",)
    block_attention = True
    session_states = False

    @classmethod
    def load(cls, model_dir: str, device: str = "cuda:0", dtype: str = "bfloat16", vision: bool | None = None,
             loader: str = "direct", merge_lora: bool = False, **options) -> "D1OmniTrunk":
        import transformers

        from flide.backbones.load import blank, build, load_into

        from types import SimpleNamespace

        raw = json.loads((Path(model_dir) / "config.json").read_text())
        tc = dict(raw["text_config"])
        tc["rope_parameters"] = {"rope_type": "default", "rope_theta": tc.pop("rope_theta")}
        lc = transformers.Lfm2Config(**tc)
        dev, dt = torch.device(device), getattr(torch, dtype)
        d = tc["hidden_size"]
        own = SimpleNamespace()   # modules of this file: no transformers config to set the dtype in
        parts = {"trunk": (build(transformers.Lfm2Model, lc, dev, dt), [(r"^encoder\.", "")]),
                 "head": (build(lambda _: DecisionHead(d, raw["head_layers"]), own, dev, dt), [(r"^head\.", "")])}
        if vision is not False:
            vision_names = [(r"^vision\.tower\.vision_model\.", "vision.tower."), (r"^vision\.", "")]   # transformers'
            # SigLIP2 drops the checkpoint's vision_model level
            parts["vision"] = (build(lambda _: Vision(raw["vision_config"], raw["projector_hidden_size"], d), own,
                                     dev, dt), vision_names)
            parts["audio"] = (build(lambda _: Audio(raw["audio_config"], d), own, dev, dt), [(r"^audio\.", "")])
        for m, key_map in parts.values():
            if loader == "none":
                blank(m)
            elif loader == "direct":
                load_into(m, model_dir, device, key_map=key_map)
            else:
                raise ValueError(f"d1_omni: loader {loader!r}; it reads checkpoints with the direct loader only")
            m.eval()
        return cls(parts["trunk"][0], parts["head"][0], parts.get("vision", (None,))[0],
                   parts.get("audio", (None,))[0], **options)

    def __init__(self, lm, head, vision=None, audio=None, cuda_graphs: bool = False, quantize: str | None = None,
                 tp=None, **_):
        if tp is not None and tp[1] > 1:
            raise NotImplementedError("d1_omni: tensor parallel is not supported yet")
        if quantize:
            raise NotImplementedError("d1_omni: quantization is not supported yet")
        self.lm, self.head, self.vision, self.audio = lm, head, vision, audio
        self.config = lm.config
        self.num_layers = self.config.num_hidden_layers
        p0 = next(lm.parameters())
        self.device, self.dtype = p0.device, p0.dtype
        self.cuda_graphs = cuda_graphs and self.device.type == "cuda"
        from flide.backbones.lfm2.fused import FusedDecoder

        self._fused = _centred(FusedDecoder)(lm)
        self._graphs, self._failed, self._bufs = {}, set(), None
        self.forward_counts = {"graph": 0, "packed": 0}   # micro-batches from a graph or eager (the engine's path)

    def decoder(self):
        return self._fused

    def output_head(self):
        return self.lm.embed_tokens.weight, None

    def vision_positions(self, ids, vision):
        """Every token at its index."""
        return None, 0

    def encode_vision(self, ids: torch.Tensor, h: torch.Tensor, visions: list) -> torch.Tensor:
        """Embeddings with each job's media prefix rows in its placeholders (`token`), jobs in order."""
        rows = []
        for v in visions:
            if "pictures" in v:
                if self.vision is None:
                    raise ValueError("this checkpoint was loaded without its vision tower")
                rows.append(self.vision(v["pictures"]))
            else:
                if self.audio is None:
                    raise ValueError("this checkpoint was loaded without its audio encoder")
                rows.append(self.audio(v["clip"]))
        feats = torch.cat(rows).to(h.dtype)
        mask = ids == visions[0]["token"]
        if int(mask.sum()) != feats.shape[0]:
            raise ValueError(f"{int(mask.sum())} media positions for {feats.shape[0]} media rows")
        return h.masked_scatter(mask[:, None], feats)

    @torch.inference_mode()
    def forward(self, b, pad_to: int | None = None) -> dict:
        from flide.backbones.lfm2.fused import conv_prev
        from flide.backbones.lfm2.meta import _Meta
        from flide.kernels import attention as attn_kernel

        if b.ctx is not None or b.resumes or b.marks:
            raise NotImplementedError("d1_omni: the session cache is not supported")
        if not all(j.blocks for j in b.jobs):
            raise NotImplementedError("d1_omni reads every sequence both ways (attention \"blocks\")")
        ints = [k for k in b.reads if k is not FINAL]
        tok = (b.job.int(), b.branch.int(), b.positions.int())
        meta = _Meta(tok, b.key_ranges, b.attn_runs or attn_kernel.runs(b.key_ranges.cpu().numpy(), by_row=True))
        ids = b.input_ids
        emb = self.lm.embed_tokens(ids)
        if b.vision:
            emb = self.encode_vision(ids, emb, b.vision)
        dec = self.decoder()
        T = ids.shape[0]
        prev = conv_prev(T, b.n_prefix_tokens, b.cu_prefix, b.cu_suffix, b.branch, b.branch_job, 1)
        nxt = conv_next(T, b.n_prefix_tokens, b.cu_prefix, b.cu_suffix, b.branch)
        taps = torch.cat([prev, nxt[:, None]], 1)
        if self.cuda_graphs and not ints and FINAL in b.reads:
            h = self._replay(emb, b, tok, taps)
            if h is not None:
                self.forward_counts["graph"] += 1
                return {FINAL: h.index_select(0, b.reads[FINAL])}
        self.forward_counts["packed"] += 1
        top = self.num_layers if FINAL in b.reads else max(ints, default=0)
        h, res = dec(emb, b.positions, meta, taps, top=top, reads={k: b.reads[k] for k in ints})
        if FINAL in b.reads:
            res[FINAL] = dec.final(h[b.reads[FINAL]])
        return res

    # ------------------------------------------------------------------ CUDA graphs

    @staticmethod
    def _groups(L: int) -> int:
        """A bound on the runs of one attention group a rung's rows make: two per sequence (its block, the copy of its
        last token a sequence of its own carries) and the padding; a sequence holds at least 16 tokens."""
        return 2 * (L // 16) + 1

    def _buffers(self):
        if self._bufs is None:
            n, dev = LADDER[-1], self.device
            self._bufs = {"emb": torch.zeros(n, self.config.hidden_size, device=dev, dtype=self.dtype),
                          "pos": torch.zeros(n, dtype=torch.long, device=dev),
                          "meta": torch.zeros(3, n, dtype=torch.int32, device=dev),
                          "ranges": torch.zeros(n, 4, dtype=torch.int32, device=dev),
                          "taps": torch.zeros(n, 2, dtype=torch.long, device=dev),
                          "out": torch.zeros(n, self.config.hidden_size, device=dev, dtype=self.dtype),
                          "pool": torch.cuda.graph_pool_handle()}
        return self._bufs

    def _body(self, L: int) -> None:
        from flide.backbones.lfm2.meta import _Meta

        g, dec = self._bufs, self.decoder()
        meta = _Meta((g["meta"][0, :L], g["meta"][1, :L], g["meta"][2, :L]), g["ranges"][:L], groups=self._groups(L))
        h, _ = dec(g["emb"][:L], g["pos"][:L], meta, g["taps"][:L])
        g["out"][:L].copy_(dec.final(h))

    def _pad(self, T: int, L: int) -> None:
        """Rows T..L of the buffers as padding: jobs of their own, each seeing only itself, no neighbours."""
        g = self._bufs
        ar = torch.arange(T, L, device=self.device)
        g["emb"][T:L].zero_()
        g["pos"][T:L].zero_()
        g["meta"][0, T:L].copy_(-1 - ar)
        g["meta"][1, T:L].fill_(-2)
        g["meta"][2, T:L].zero_()
        g["ranges"][T:L, :2].zero_()
        g["ranges"][T:L, 2].copy_(ar)
        g["ranges"][T:L, 3].copy_(ar + 1)
        g["taps"][T:L].fill_(L)

    def _capture(self, L: int) -> bool:
        import logging

        if L in self._graphs:
            return True
        if L in self._failed:
            return False
        self._buffers()
        try:
            self._pad(0, L)
            self._body(L)
            torch.cuda.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, pool=self._bufs["pool"], capture_error_mode="thread_local"):
                self._body(L)
            torch.cuda.synchronize()
        except (RuntimeError, torch.OutOfMemoryError) as exc:
            logging.getLogger("flide.graphs").warning("CUDA graph (d1_omni, %d tokens) not captured (%s: %s); "
                                                           "that length runs eagerly", L, type(exc).__name__,
                                                           str(exc)[:200])
            self._failed.add(L)
            torch.cuda.empty_cache()
            return False
        self._graphs[L] = graph
        return True

    def _replay(self, emb, b, tok, taps):
        """Every row's final-norm hidden state of the micro-batch from the graph of its rung, or None when it is
        longer than the ladder, holds more runs of one attention group than the rung's tiles (sequences shorter than
        `_groups` assumes), or the rung's graph would not capture."""
        import bisect

        T = emb.shape[0]
        i = bisect.bisect_left(LADDER, T)
        if i == len(LADDER) or (b.attn_runs or 0) + (T < LADDER[i]) > self._groups(LADDER[i]) \
                or not self._capture(LADDER[i]):
            return None
        L, g = LADDER[i], self._bufs
        g["emb"][:T].copy_(emb)
        g["pos"][:T].copy_(b.positions)
        for k in range(3):
            g["meta"][k, :T].copy_(tok[k])
        g["ranges"][:T].copy_(b.key_ranges)
        g["taps"][:T].copy_(torch.where(taps == T, L, taps))   # "none" is the zero row after the stream: L here
        self._pad(T, L)
        self._graphs[L].replay()
        return g["out"][:T]


backbones.register(D1OmniTrunk)


# ---------------------------------------------------------------------------------------------------------- family

class _Rows:
    """The final-norm hidden states of a question's text rows, left on the device for the decision head (`finish`)."""

    on_device = True

    def __call__(self, h):
        return h


def head_batches(lengths: list, max_tokens: int = 65536) -> list:
    """Question indices in batches, longest first, each at most `max_tokens` padded rows, as the release batches its
    rows (its _run)."""
    order = sorted(range(len(lengths)), key=lambda i: lengths[i], reverse=True)
    out = []
    while order:
        longest, size = lengths[order[0]], 1
        while size < len(order) and (size + 1) * longest <= max_tokens:
            size += 1
        out.append(order[:size])
        order = order[size:]
    return out


@register("d1_omni")
class D1Omni(Format):
    backbones = ("d1_omni",)
    attention = "blocks"
    dtype = "float16"   # as its README loads it on a GPU; bfloat16 moves its answers several times as far
    max_choice_options = 255
    max_score_levels = 10

    def __init__(self, model_dir: str, tokenizer=None, max_request_tokens: int = 262144):
        import transformers

        self.model_dir = model_dir
        self.tokenizer = tokenizer or transformers.PreTrainedTokenizerFast.from_pretrained(model_dir,
                                                                                         local_files_only=True)
        self.cfg = json.loads((Path(model_dir) / "config.json").read_text())
        self.temperatures = self.cfg.get("temperatures") or {}
        self.max_request_tokens = int(max_request_tokens)
        self.media_id = self.tokenizer.convert_tokens_to_ids(MEDIA)

    @classmethod
    def detect(cls, model_dir: str, config: Any, decision_config: dict | None) -> bool:
        d = Path(model_dir)
        if getattr(config, "model_type", None) not in cls.backbones:
            return False
        try:
            auto = json.loads((d / "config.json").read_text()).get("auto_map") or {}
        except (OSError, ValueError):
            return False
        return str(auto.get("AutoModel", "")).startswith("modeling_d1") and (d / "prompt.py").is_file()

    def load_heads(self, backbone) -> dict:
        from flide import settings

        if settings.batch_invariant:
            raise ValueError("d1_omni does not run with --batch-invariant yet")
        self._head = backbone.head
        return {HEAD: _Rows()}

    def check(self, q) -> None:
        """The release's limits: a choice of two or more options, a score of 2 to 10 levels, instructions given."""
        if "instructions" not in q.model_fields_set:
            raise ValueError("a question needs its instructions")
        if q.type == "choice" and len(q.criteria) < 2:
            raise ValueError("a choice needs criteria {name: description} with at least two options")
        if q.type == "score" and not 2 <= len(q.criteria) <= 10:
            raise ValueError("a score needs criteria: a list of 2 to 10 level descriptions, lowest first")

    def plan(self, request: SystemOneRequest, **_) -> Plan:
        qs = list(request.questions.items())
        if not qs:
            raise ValueError("no questions")
        for _, q in qs:
            self.check(q)
        images = getattr(request, "images", None) or []
        clips = getattr(request, "audio", None) or []
        if not isinstance(clips, list):
            raise ValueError("audio: a list of one clip, a data URL or base64 string of a WAV file")
        if images and clips:
            raise ValueError("a request carries images or audio, not both")
        if len(clips) > 1:
            raise ValueError("audio: one clip a request")
        cfg, state, rows, media = self.cfg, request.state, 0, None
        if images:
            from flide.formats.next_token import NextToken

            pics = [picture(NextToken._open(r)) for r in images]
            rows = sum(picture_rows(p) for p in pics)
            media = {"pictures": pics, "token": self.media_id}
            max_len, noul, calibrate, spoken = cfg["image_text_length"], YES_NO, False, False
        elif clips:
            wave = read_clip(clips[0])
            rows = clip_rows(wave.shape[1])
            media = {"clip": wave, "token": self.media_id}
            max_len, noul, calibrate, spoken = cfg["audio_text_length"], YES_NO, False, True
            state = {} if state is None else state   # how the clip questions were trained
        else:
            max_len, noul, calibrate, spoken = cfg["max_length"], None, True, False
        max_len = min(max_len, cfg["max_length"] - rows)
        if max_len < 64:
            raise ValueError(f"the media take {rows} of the {cfg['max_length']} positions; send fewer images")
        state = "" if state is None else state
        seqs = [encode(self.tokenizer, state, q, max_len, noul, spoken) for _, q in qs]
        total = rows + sum(len(ids) for ids, _ in seqs)
        if total > self.max_request_tokens:
            raise ValueError(f"request is {total} tokens, limit is {self.max_request_tokens}")
        reads = [(Read(HEAD, positions=tuple(range(-len(ids), 0))),) for ids, _ in seqs]
        data = [(name, q, markers, calibrate) for (name, q), (_, markers) in zip(qs, seqs)]
        return Plan([self.media_id] * rows, [ids for ids, _ in seqs], reads, data, attention="blocks", vision=media)

    def finish(self, request: SystemOneRequest, plan: Plan, outputs, **_):
        hs = [out[0] for out in outputs]   # each question's text rows, final norm applied
        logits = [None] * len(hs)
        for batch in head_batches([h.shape[0] for h in hs]):
            logits_of = self.head([hs[i] for i in batch], [plan.data[i] for i in batch])
            for i, z in zip(batch, logits_of):
                logits[i] = z
        answers = {}
        for (name, q, m, calibrate), z in zip(plan.data, logits):
            z = z[: len(m)]
            if calibrate:
                z = z / self.temperatures.get(temperature_key(q), self.temperatures.get(q.type, 1.0))
            p = z.softmax(-1).tolist()
            if q.type == "noul":   # read as [false, true]
                answers[name] = make_noul(p[1])
            elif q.type == "choice":
                answers[name] = make_choice([str(c) for c in q.criteria], p)
            else:
                answers[name] = make_score(list(q.criteria), p)
        usage = Usage(input_tokens=plan.tokens, output_tokens=0)
        return SystemOneResponse(model="", answers=answers, usage=usage), {"format": "d1_omni", "tokens": plan.tokens}

    def head(self, hs: list, data: list):
        """The decision head over some questions' text rows, right-padded into one batch: each one's option logits."""
        dev = hs[0].device
        n = [h.shape[0] for h in hs]
        h = torch.nn.utils.rnn.pad_sequence(hs, batch_first=True)
        pad = torch.arange(h.shape[1], device=dev)[None] < torch.tensor(n, device=dev)[:, None]
        k = max(len(m) for _, _, m, _ in data)
        pos = torch.zeros(len(hs), k, dtype=torch.long, device=dev)
        mask = torch.zeros(len(hs), k, dtype=torch.bool, device=dev)
        for i, (_, _, m, _) in enumerate(data):
            pos[i, : len(m)] = torch.tensor(m, device=dev)
            mask[i, : len(m)] = True
        qtype = torch.tensor([QTYPES[q.type] for _, q, _, _ in data], device=dev)
        with torch.inference_mode():
            return self._head(h.to(self._head.type_emb.weight.dtype), pad, pos, mask, qtype)

# SPDX-License-Identifier: Apache-2.0
