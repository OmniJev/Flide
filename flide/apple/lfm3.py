"""LFM3 decoders in MLX (the language model of lfm3_vl: LiquidAI's d1-2B), for plans under attention "set": each
sequence, a state and the questions packed after it, runs whole in the masks its release reads it with.

As lfm2.py (a gated short convolution or attention, then a SwiGLU feed-forward, each behind an RMSNorm), with what
LFM3 adds, as backbones/lfm3/fused.py runs it on a GPU:

    attention:  q, k = per-head RMSNorm then rotary; o = attention(q, k, v) * sigmoid(gate_proj(x)) per head
    rotary:     per layer type: full attention rotates the first partial_rotary_factor of each head (the rest of the
                frequencies zero, so those dimensions pass), sliding attention the whole head, each with its own theta
    windows:    sliding layers see the last `sliding_window` keys
    norms:      with use_sandwich_norm an RMSNorm after each sublayer as well as before it

Under "set" (formats.base.Plan) the full-attention layers let a state's tokens see the whole sequence and a question's
tokens the state and their own question; the sliding layers and the convolutions read the sequence causally. Module
names are the checkpoint's; the output head is the tied embedding, read by the family's heads."""
from __future__ import annotations

import json
from dataclasses import dataclass

import mlx.core as mx
import mlx.nn as nn

from . import lfm2
from .stream import Norm, settle


@dataclass
class Config:
    hidden: int
    layers: int
    inter: int
    heads: int
    kv_heads: int
    head_dim: int
    eps: float
    vocab: int
    conv: int
    types: tuple[str, ...]
    rope: dict
    window: int
    sandwich: bool
    tied: bool = True

    @classmethod
    def of(cls, config) -> "Config":
        t = config.get_text_config() if hasattr(config, "get_text_config") else config
        return cls(hidden=t.hidden_size, layers=t.num_hidden_layers, inter=t.intermediate_size,
                   heads=t.num_attention_heads, kv_heads=t.num_key_value_heads,
                   head_dim=getattr(t, "head_dim", None) or t.hidden_size // t.num_attention_heads, eps=t.norm_eps,
                   vocab=t.vocab_size, conv=t.conv_L_cache, types=tuple(t.layer_types), rope=dict(t.rope_parameters),
                   window=int(getattr(t, "sliding_window", 0) or 0),
                   sandwich=bool(getattr(t, "use_sandwich_norm", False)))

    def inv_freq(self, layer_type: str):
        """Inverse frequencies over the whole head (rotate-half pairs): the first partial_rotary_factor * hd / 2
        follow the full head's progression, the rest are zero."""
        p = self.rope[layer_type]
        hd = self.head_dim
        angles = int(float(p.get("partial_rotary_factor", 1.0)) * hd) // 2
        f = 1.0 / (float(p["rope_theta"]) ** (mx.arange(0, 2 * angles, 2, dtype=mx.float32) / hd))
        return mx.concatenate([f, mx.zeros((hd // 2 - angles,), dtype=mx.float32)])


def _rotate(x, cos, sin):
    """The rotary embedding of x [1, L, heads, hd] in float32 (cos, sin [L, hd]), back in x's dtype."""
    h = x.shape[-1] // 2
    y = x.astype(mx.float32)
    turned = mx.concatenate([-y[..., h:], y[..., :h]], axis=-1)
    return (y * cos[None, :, None] + turned * sin[None, :, None]).astype(x.dtype)


class Attention(nn.Module):
    def __init__(self, c: Config):
        super().__init__()
        self.c = c
        self.q_proj = nn.Linear(c.hidden, c.heads * c.head_dim, bias=False)
        self.k_proj = nn.Linear(c.hidden, c.kv_heads * c.head_dim, bias=False)
        self.v_proj = nn.Linear(c.hidden, c.kv_heads * c.head_dim, bias=False)
        self.o_proj = nn.Linear(c.heads * c.head_dim, c.hidden, bias=False)
        self.gate_proj = nn.Linear(c.hidden, c.heads, bias=False)
        self.q_norm = Norm(c.head_dim, c.eps)
        self.k_norm = Norm(c.head_dim, c.eps)

    def __call__(self, x, cos, sin, mask):
        c = self.c
        L = x.shape[1]
        q = _rotate(self.q_norm(self.q_proj(x).reshape(1, L, c.heads, c.head_dim)), cos, sin)
        k = _rotate(self.k_norm(self.k_proj(x).reshape(1, L, c.kv_heads, c.head_dim)), cos, sin)
        v = self.v_proj(x).reshape(1, L, c.kv_heads, c.head_dim)
        o = mx.fast.scaled_dot_product_attention(q.transpose(0, 2, 1, 3), k.transpose(0, 2, 1, 3),
                                                 v.transpose(0, 2, 1, 3), scale=c.head_dim ** -0.5, mask=mask)
        gate = mx.sigmoid(self.gate_proj(x).astype(mx.float32)).astype(o.dtype)   # [1, L, heads]
        o = o.transpose(0, 2, 1, 3) * gate[..., None]
        return self.o_proj(o.reshape(1, L, -1))


class Layer(nn.Module):
    def __init__(self, c: Config, kind: str):
        super().__init__()
        self.kind = kind
        if kind == "conv":
            self.conv = lfm2.ShortConv(c)
        else:
            self.self_attn = Attention(c)
        self.feed_forward = lfm2.MLP(c)
        self.operator_norm = Norm(c.hidden, c.eps)
        self.ffn_norm = Norm(c.hidden, c.eps)
        if c.sandwich:
            self.post_operator_norm = Norm(c.hidden, c.eps)
            self.post_ffn_norm = Norm(c.hidden, c.eps)


class Model(nn.Module):
    def __init__(self, c: Config):
        super().__init__()
        self.c = c
        self.embed_tokens = nn.Embedding(c.vocab, c.hidden)
        self.layers = [Layer(c, k) for k in c.types]
        self.embedding_norm = Norm(c.hidden, c.eps)

    def masks(self, n: int, segments) -> dict:
        """The attention masks [1, 1, n, n] of one sequence by layer type: full attention under "set" (`segments`: the
        state's end, then each question's end), else causal; sliding attention causal within the window."""
        i = mx.arange(n)
        causal = i[:, None] >= i[None, :]
        out = {"sliding_attention": causal & ((i[:, None] - i[None, :]) < self.c.window) if self.c.window else causal}
        if segments:
            seg = mx.zeros((n,), dtype=mx.int32)
            for k, (a, e) in enumerate(zip(segments, segments[1:])):
                seg = mx.where((i >= a) & (i < e), k + 1, seg)
            state_q, state_k = (seg == 0)[:, None], (seg == 0)[None, :]
            out["full_attention"] = state_q | state_k | (seg[:, None] == seg[None, :])
        else:
            out["full_attention"] = causal
        return {k: v[None, None] for k, v in out.items()}

    def whole(self, tokens: list[int], segments, taps: dict) -> dict:
        """Hidden states of one sequence run whole: `taps` maps a layer (None: after the final norm, k: the residual
        after decoder layer k, 0 the embeddings) to positions; returns the rows [len(positions), hidden] for each."""
        c = self.c
        n = len(tokens)
        masks = self.masks(n, segments)
        pos = mx.arange(n, dtype=mx.float32)
        tables = {}
        for t in set(c.types) - {"conv"}:
            e = pos[:, None] * c.inv_freq(t)[None]
            e = mx.concatenate([e, e], axis=-1)
            tables[t] = (mx.cos(e), mx.sin(e))
        out = {}
        h = self.embed_tokens(mx.array([tokens]))
        if 0 in taps:
            out[0] = h[0, mx.array(taps[0])]
        last = max([k for k in taps if k is not None] + ([len(self.layers)] if None in taps else [0]))
        for i, layer in enumerate(self.layers[:last]):
            x = layer.operator_norm(h)
            if layer.kind == "conv":
                d = layer.conv.prefix(x, None)[0]
            else:
                d = layer.self_attn(x, *tables[layer.kind], masks[layer.kind])
            if c.sandwich:
                h = h + layer.post_operator_norm(d)
                h = h + layer.post_ffn_norm(layer.feed_forward(layer.ffn_norm(h)))
            else:
                h = h + d
                h = h + layer.feed_forward(layer.ffn_norm(h))
            mx.eval(h)
            if i + 1 in taps:
                out[i + 1] = h[0, mx.array(taps[i + 1])]
        if None in taps:
            out[None] = self.embedding_norm(h)[0, mx.array(taps[None])]
        return out


def _text_key(key: str) -> str | None:
    """A checkpoint tensor's name in this model, None for the tensors it does not hold (vision tower, projector, and
    an lfm3_omni checkpoint's audio encoder, projector and decoders)."""
    for p in ("model.language_model.", "model."):
        if key.startswith(p):
            rest = key[len(p):]
            if rest.startswith(("vision", "multi_modal_projector", "audio_", "codebook_embedding", "depth_decoder")):
                return None
            if rest.endswith(".conv.conv.weight"):
                return rest.replace(".conv.conv.weight", ".conv.conv_w")
            return rest
    return None


def checkpoint_bytes(model_dir: str) -> int:
    """Bytes of the text decoder's tensors in the checkpoint (its stored dtype)."""
    from ..backbones.load import checkpoint_files

    total = 0
    for f in checkpoint_files(model_dir):
        with open(f, "rb") as h:
            n = int.from_bytes(h.read(8), "little")
            head = json.loads(h.read(n))
        for k, v in head.items():
            if k != "__metadata__" and _text_key(k) is not None:
                total += v["data_offsets"][1] - v["data_offsets"][0]
    return total


def load(model_dir: str, config, dtype=mx.bfloat16, bits: int | None = None) -> Model:
    from ..backbones.load import checkpoint_files

    model = Model(Config.of(config))
    params = {}
    for f in checkpoint_files(model_dir):
        for key, w in mx.load(str(f)).items():
            name = _text_key(key)
            if name is None:
                continue
            if name.endswith(".conv_w"):   # [hidden, 1, K] -> one row per tap
                w = w.reshape(w.shape[0], -1).T.astype(mx.float32)
            elif name.endswith("norm.weight"):
                w = w.astype(mx.float32)
            else:
                w = w.astype(dtype)
            params[name] = w
    return settle(model, params, bits)

# SPDX-License-Identifier: Apache-2.0
