"""Qwen-Audio-Jev Tiny on a Mac (flide.apple, MLX), found by the engine through the `flide.apple.backbones`
entry point group: the Qwen3.5 decoder of flide.apple.backbones.qwen35 read from the checkpoint's
`language_model.` tensors, and the release's Tiny audio encoder and adaptor (encoder.py's TinyEncoder and Adaptor) in
MLX, the same layers in the same order and the windows of a request grouped and padded as encoder.Audio.encode groups
them. `embed_media` gives the engine the rows of each branch's clips. Each norm rounds its normalized rows to the
activations' type before its scale, and the rotary table is computed in float32 and rounded, as transformers' Qwen3
layers do."""
from __future__ import annotations

import json
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from flide.apple.backbones import qwen35
from flide.apple.stream import settle
from flide.backbones.load import checkpoint_files

Config = qwen35.Config
DECODER = "language_model."
AUDIO = ("audio_encoder.", "audio_adaptor.")


def _rms(x, w, eps):
    return mx.fast.rms_norm(x, None, eps).astype(x.dtype) * w


class Norm(nn.Module):
    def __init__(self, dim: int, eps: float):
        super().__init__()
        self.weight = mx.ones((dim,))
        self.eps = eps

    def __call__(self, x):
        return _rms(x, self.weight, self.eps)


def _rotate(t, cos, sin):
    half = t.shape[-1] // 2
    return t * cos + mx.concatenate([-t[..., half:], t[..., :half]], axis=-1) * sin


class Attention(nn.Module):
    def __init__(self, c: dict):
        super().__init__()
        self.heads, self.kv, self.hd = c["attention_heads"], c["kv_heads"], c["head_dim"]
        size = c["encoder_dim"]
        self.q_proj = nn.Linear(size, self.heads * self.hd, bias=False)
        self.k_proj = nn.Linear(size, self.kv * self.hd, bias=False)
        self.v_proj = nn.Linear(size, self.kv * self.hd, bias=False)
        self.o_proj = nn.Linear(self.heads * self.hd, size, bias=False)
        self.q_norm = Norm(self.hd, c["rms_norm_eps"])
        self.k_norm = Norm(self.hd, c["rms_norm_eps"])

    def __call__(self, x, mask, cos, sin):
        B, T, _ = x.shape
        q = self.q_norm(self.q_proj(x).reshape(B, T, self.heads, self.hd)).transpose(0, 2, 1, 3)
        k = self.k_norm(self.k_proj(x).reshape(B, T, self.kv, self.hd)).transpose(0, 2, 1, 3)
        v = self.v_proj(x).reshape(B, T, self.kv, self.hd).transpose(0, 2, 1, 3)
        o = mx.fast.scaled_dot_product_attention(_rotate(q, cos, sin), _rotate(k, cos, sin), v,
                                                 scale=self.hd ** -0.5, mask=mask)
        return self.o_proj(o.transpose(0, 2, 1, 3).reshape(B, T, -1))


class MLP(nn.Module):
    def __init__(self, size: int, inter: int):
        super().__init__()
        self.gate_proj = nn.Linear(size, inter, bias=False)
        self.up_proj = nn.Linear(size, inter, bias=False)
        self.down_proj = nn.Linear(inter, size, bias=False)

    def __call__(self, x):
        return self.down_proj(nn.silu(self.gate_proj(x)) * self.up_proj(x))


class Layer(nn.Module):
    def __init__(self, c: dict):
        super().__init__()
        self.self_attn = Attention(c)
        self.mlp = MLP(c["encoder_dim"], c["intermediate_size"])
        self.input_layernorm = Norm(c["encoder_dim"], c["rms_norm_eps"])
        self.post_attention_layernorm = Norm(c["encoder_dim"], c["rms_norm_eps"])

    def __call__(self, x, mask, cos, sin):
        x = x + self.self_attn(self.input_layernorm(x), mask, cos, sin)
        return x + self.mlp(self.post_attention_layernorm(x))


class Encoder(nn.Module):
    """encoder.TinyEncoder: two stride-2 convolutions, then Qwen3 layers that read both ways inside blocks of
    `block_causal_size` frames and causally across blocks, then a norm; frames past a window's length come out zero."""

    def __init__(self, c: dict):
        super().__init__()
        self.c = c
        self.conv1 = nn.Conv1d(c["input_size"], c["conv_dim"], 3, stride=2, padding=1)
        self.conv2 = nn.Conv1d(c["conv_dim"], c["encoder_dim"], 3, stride=2, padding=1)
        self.layers = [Layer(c) for _ in range(c["num_blocks"])]
        self.norm = Norm(c["encoder_dim"], c["rms_norm_eps"])

    def __call__(self, speech, lengths):
        """speech [B, frames, mel bins], lengths [B] (mel frames): rows [B, T, encoder_dim] and their lengths."""
        x = nn.gelu(self.conv2(nn.gelu(self.conv1(speech))))
        lengths = ((lengths + 1) // 2 + 1) // 2
        T = x.shape[1]
        pos = mx.arange(T)
        valid = pos[None, :] < lengths[:, None]
        blocks = pos // self.c["block_causal_size"]
        mask = valid[:, None, None, :] & (blocks[None, :] <= blocks[:, None])[None, None]
        hd = self.c["head_dim"]
        inv = 1.0 / (self.c["rope_theta"] ** (mx.arange(0, hd, 2, dtype=mx.float32) / hd))
        angle = pos.astype(mx.float32)[:, None] * inv[None, :]
        angle = mx.concatenate([angle, angle], axis=-1)
        cos, sin = mx.cos(angle).astype(x.dtype), mx.sin(angle).astype(x.dtype)
        for layer in self.layers:
            x = layer(x, mask, cos, sin)
        return mx.where(valid[..., None], self.norm(x), mx.zeros((), dtype=x.dtype)), lengths


class Adaptor(nn.Module):
    """encoder.Adaptor without layers (Tiny has none): `k` frames joined into one decoder embedding by a two-layer MLP."""

    def __init__(self, c: dict, hidden: int):
        super().__init__()
        self.k = c["adaptor_downsample_rate"]
        self.linear1 = nn.Linear(c["encoder_dim"] * self.k, c["adaptor_ffn_dim"])
        self.linear2 = nn.Linear(c["adaptor_ffn_dim"], hidden)

    def __call__(self, x, lengths):
        B, T, size = x.shape
        chunks = (T + self.k - 1) // self.k
        x = mx.pad(x, [(0, 0), (0, chunks * self.k - T), (0, 0)]).reshape(B, chunks, size * self.k)
        return self.linear2(nn.relu(self.linear1(x))), (lengths + self.k - 1) // self.k


class Trunk(qwen35.Model):
    """The decoder with the checkpoint's audio encoder and adaptor."""

    def __init__(self, c: Config, audio: dict, hidden: int):
        super().__init__(c)
        if audio.get("adaptor_num_layers", 0):
            raise ValueError("qwen_audio_jev on a Mac: adaptor layers (the full-size checkpoint) are not run")
        self.audio_config = audio
        self.audio_encoder = Encoder(audio)
        self.audio_adaptor = Adaptor(audio, hidden)

    def encode(self, speech: list) -> mx.array:
        """Decoder rows [rows, hidden] of one request's clips ([frames, mel bins] each, torch on the CPU), clip after
        clip, the windows grouped by length and padded within a group as encoder.Audio.encode does."""
        c = self.audio_config
        window = c["window_size"]
        chunks = [(i, start, value[start:start + window].numpy()) for i, value in enumerate(speech)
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
        dt = self.audio_adaptor.linear1.weight.dtype
        outputs = {}
        for group in bins:
            top = max(len(item[2]) for item in group)
            feats = np.zeros((len(group), top, group[0][2].shape[1]), dtype=np.float32)
            for n, item in enumerate(group):
                feats[n, :len(item[2])] = item[2]
            lengths = mx.array([len(item[2]) for item in group])
            encoded, lengths = self.audio_encoder(mx.array(feats).astype(dt), lengths)
            adapted, lengths = self.audio_adaptor(encoded, lengths)
            for item, value, n in zip(group, adapted, lengths.tolist()):
                outputs[item[0], item[1]] = value[:n]
        return mx.concatenate([outputs[key] for key in sorted(outputs)])

    def embed_media(self, values: list) -> mx.array:
        """Each value's clips encoded once (the questions of one request share theirs), values one after another."""
        done = {}
        out = []
        for v in values:
            if id(v) not in done:
                done[id(v)] = self.encode(v["speech"])
            out.append(done[id(v)])
        return mx.concatenate(out)


def _decoder_key(key: str) -> str | None:
    return key[len(DECODER):] if key.startswith(DECODER) else None


def _audio(model_dir: str, dtype) -> dict:
    """The encoder's and adaptor's tensors as Trunk names them, convolutions [out, kernel, in] as MLX keeps them."""
    params = {}
    for f in checkpoint_files(model_dir):
        for key, w in mx.load(str(f)).items():
            if not key.startswith(AUDIO):
                continue
            if key.endswith((".conv1.conv.weight", ".conv2.conv.weight")):
                w = w.transpose(0, 2, 1)
            params[key.replace(".conv.", ".")] = w.astype(dtype)
    return params


def checkpoint_bytes(model_dir: str) -> int:
    return qwen35.checkpoint_bytes(model_dir, key=lambda k: k if k.startswith((DECODER, *AUDIO)) else None)


EIGHT_BIT = False   # Tiny's weights take about 2 GiB: no 8-bit reading


def load(model_dir: str, config, dtype=mx.bfloat16, bits: int | None = None) -> Trunk:
    raw = json.loads((Path(model_dir) / "config.json").read_text())
    if raw.get("variant") != "tiny":
        raise ValueError("qwen_audio_jev on a Mac: Qwen-Audio-3.1-Jev-Tiny only so far")
    if bits:
        raise ValueError("qwen_audio_jev on a Mac: no --quantize (Tiny's weights take about 2 GiB)")
    model = Trunk(Config.of(config), raw["audio_config"], raw["hidden_size"])
    params = qwen35.weights(model_dir, dtype, key=_decoder_key)
    params.update(_audio(model_dir, dtype))
    return settle(model, params, bits)

# SPDX-License-Identifier: Apache-2.0 AND MIT AND BSD-3-Clause
