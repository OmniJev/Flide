"""LFM2 decoders in MLX (lfm2, and the language model of lfm2_vl: LFM2-VL, LiquidAI's d1-3B), run the way Flide runs
them: a request's state (the prefix) once, then every question end to end in one stream from the prefix's keys,
values and last convolution inputs.

A layer is a gated short convolution or full attention, then a SwiGLU feed-forward, each behind its own RMSNorm, as
backbones/lfm2/fused.py runs them on a GPU:

    conv:       B, C, x = in_proj(norm(h)); y = C * conv(B * x); h += out_proj(y)
    attention:  q, k = per-head RMSNorm then rotary; h += out_proj(attention(q, k, v))
    ffn:        h += w2(silu(w1(norm(h))) * w3(norm(h)))

The convolution is depthwise and causal, its sums in float32 and rounded once; a question's first tokens read the
prefix's last inputs. Neither kind of layer keeps a recurrent state. The final norm is `embedding_norm`, and the
output head is the tied embedding, read by the family's heads. The modules take stream.py's names
(input_layernorm, linear_attn for the convolution, mlp), so its Stack runs them; `load` maps the checkpoint's."""
from __future__ import annotations

import json
from dataclasses import dataclass

import mlx.core as mx
import mlx.nn as nn

from .stream import Block, Norm, Stack, settle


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
    full: tuple[bool, ...]
    rope_theta: float
    tied: bool = True

    @classmethod
    def of(cls, config) -> "Config":
        t = config.get_text_config() if hasattr(config, "get_text_config") else config
        types = getattr(t, "layer_types", None)
        if types:
            full = tuple(x == "full_attention" for x in types)
        else:
            idx = set(getattr(t, "full_attn_idxs", None) or ())
            full = tuple(i in idx for i in range(t.num_hidden_layers))
        inter = t.intermediate_size   # as transformers' Lfm2MLP sizes its feed-forward
        if getattr(t, "block_auto_adjust_ff_dim", False):
            inter = int(2 * inter / 3)
            if getattr(t, "block_ffn_dim_multiplier", None) is not None:
                inter = int(t.block_ffn_dim_multiplier * inter)
                m = t.block_multiple_of
                inter = m * ((inter + m - 1) // m)
        rp = dict(getattr(t, "rope_parameters", None) or {})
        return cls(hidden=t.hidden_size, layers=t.num_hidden_layers, inter=inter, heads=t.num_attention_heads,
                   kv_heads=t.num_key_value_heads,
                   head_dim=getattr(t, "head_dim", None) or t.hidden_size // t.num_attention_heads,
                   eps=t.norm_eps, vocab=t.vocab_size, conv=t.conv_L_cache, full=full,
                   rope_theta=float(rp.get("rope_theta") or getattr(t, "rope_theta", 1000000.0)))


class Attention(nn.Module):
    def __init__(self, c: Config):
        super().__init__()
        self.c = c
        self.q_proj = nn.Linear(c.hidden, c.heads * c.head_dim, bias=False)
        self.k_proj = nn.Linear(c.hidden, c.kv_heads * c.head_dim, bias=False)
        self.v_proj = nn.Linear(c.hidden, c.kv_heads * c.head_dim, bias=False)
        self.out_proj = nn.Linear(c.heads * c.head_dim, c.hidden, bias=False)
        self.q_layernorm = Norm(c.head_dim, c.eps)
        self.k_layernorm = Norm(c.head_dim, c.eps)

    def _qkv(self, x, positions):
        """Queries, keys, values [1, heads, L, D] at `positions` (an int offset, or one position per token)."""
        c = self.c
        L = x.shape[1]
        q = self.q_layernorm(self.q_proj(x).reshape(1, L, c.heads, c.head_dim))
        k = self.k_layernorm(self.k_proj(x).reshape(1, L, c.kv_heads, c.head_dim))
        v = self.v_proj(x).reshape(1, L, c.kv_heads, c.head_dim).transpose(0, 2, 1, 3)
        if isinstance(positions, int):
            rope = lambda t: mx.fast.rope(t.transpose(0, 2, 1, 3), c.head_dim, traditional=False,
                                          base=c.rope_theta, scale=1.0, offset=positions)
        else:   # one position per token: each token its own batch row, so the offsets differ token to token
            rope = lambda t: mx.fast.rope(t.transpose(1, 2, 0, 3), c.head_dim, traditional=False,
                                          base=c.rope_theta, scale=1.0, offset=positions).transpose(2, 1, 0, 3)
        return rope(q), rope(k), v

    def prefix(self, x, kv):
        """A chunk of the prefix after the keys and values `kv` already holds: (output, kv grown by the chunk)."""
        start = 0 if kv is None else kv[0].shape[2]
        q, k, v = self._qkv(x, start)
        if kv is not None:
            k, v = mx.concatenate([kv[0], k], axis=2), mx.concatenate([kv[1], v], axis=2)
        o = mx.fast.scaled_dot_product_attention(q, k, v, scale=self.c.head_dim ** -0.5, mask="causal")
        return self._out(o), (k, v)

    def stream(self, x, kv, positions, mask):
        """The question stream over the prefix's keys and values `kv` (None for no prefix)."""
        q, k, v = self._qkv(x, positions)
        if kv is not None:
            k, v = mx.concatenate([kv[0], k], axis=2), mx.concatenate([kv[1], v], axis=2)
        o = mx.fast.scaled_dot_product_attention(q, k, v, scale=self.c.head_dim ** -0.5, mask=mask)
        return self._out(o)

    def _out(self, o):
        L = o.shape[2]
        return self.out_proj(o.transpose(0, 2, 1, 3).reshape(1, L, -1))


class ShortConv(nn.Module):
    def __init__(self, c: Config):
        super().__init__()
        self.c = c
        self.in_proj = nn.Linear(c.hidden, 3 * c.hidden, bias=False)
        self.out_proj = nn.Linear(c.hidden, c.hidden, bias=False)
        self.conv_w = mx.zeros((c.conv, c.hidden), dtype=mx.float32)   # tap j in row j, the last reads the token itself

    def _gates(self, x):
        """B * x, the convolution's input, and C, its output gate, of a stretch of tokens [n, hidden]."""
        n = self.c.hidden
        bcx = self.in_proj(x)[0]
        return bcx[:, :n] * bcx[:, 2 * n:], bcx[:, n: 2 * n]

    def _conv(self, xin):
        """The causal depthwise convolution of xin (conv-1 inputs ahead of the first output), float32 sums rounded
        once to xin's dtype."""
        w = self.conv_w.T[:, :, None]   # [hidden, K, 1]
        return mx.conv1d(xin.astype(mx.float32)[None], w, groups=xin.shape[-1])[0].astype(xin.dtype)

    def _tail(self, st, like):
        return st[0] if st is not None else mx.zeros((self.c.conv - 1, self.c.hidden), dtype=like.dtype)

    def prefix(self, x, st):
        """A chunk of the prefix after `st` (a 1-tuple of its last conv-1 inputs [conv-1, hidden], or None)."""
        bx, gate = self._gates(x)
        xin = mx.concatenate([self._tail(st, bx), bx])
        y = gate * self._conv(xin)
        # a copy: a slice would keep the chunk's whole input alive in the prefix (MLX slices share their buffer)
        return self.out_proj(y[None]), (mx.contiguous(xin[-(self.c.conv - 1):]),)

    def stream(self, x, st, starts, lens):
        """The question stream: each question's convolution from the prefix's last inputs (st as `prefix` gives it,
        None for no prefix)."""
        bx, gate = self._gates(x)
        tail = self._tail(st, bx)
        parts, at, pos = [], [], 0
        for b, n in zip(starts, lens):
            parts += [tail, bx[b: b + n]]
            at.append(mx.arange(pos, pos + n))
            pos += n + self.c.conv - 1
        y = self._conv(mx.concatenate(parts))[mx.concatenate(at)]
        return self.out_proj((gate * y)[None])


class MLP(nn.Module):
    def __init__(self, c: Config):
        super().__init__()
        self.w1 = nn.Linear(c.hidden, c.inter, bias=False)
        self.w3 = nn.Linear(c.hidden, c.inter, bias=False)
        self.w2 = nn.Linear(c.inter, c.hidden, bias=False)

    def __call__(self, x):
        return self.w2(nn.silu(self.w1(x)) * self.w3(x))


class Layer(Block):
    def __init__(self, c: Config, full: bool):
        super().__init__()
        self.full = full
        if full:
            self.self_attn = Attention(c)
        else:
            self.linear_attn = ShortConv(c)
        self.input_layernorm = Norm(c.hidden, c.eps)
        self.post_attention_layernorm = Norm(c.hidden, c.eps)
        self.mlp = MLP(c)


class Model(Stack):
    def __init__(self, c: Config):
        super().__init__()
        self.c = c
        self.embed_tokens = nn.Embedding(c.vocab, c.hidden)
        self.layers = [Layer(c, f) for f in c.full]
        self.norm = Norm(c.hidden, c.eps)


NAMES = ((".operator_norm.", ".input_layernorm."), (".ffn_norm.", ".post_attention_layernorm."),
         (".feed_forward.", ".mlp."), (".conv.", ".linear_attn."))


def _text_key(key: str) -> str | None:
    """A checkpoint tensor's name in this model, None for the tensors it does not hold (vision tower, projector)."""
    for p in ("model.language_model.", "model."):
        if key.startswith(p):
            rest = key[len(p):]
            if rest.startswith(("vision", "multi_modal_projector")):
                return None
            if rest == "embedding_norm.weight":
                return "norm.weight"
            if rest.endswith(".conv.conv.weight"):
                return rest.replace(".conv.conv.weight", ".linear_attn.conv_w")
            for a, b in NAMES:
                rest = rest.replace(a, b)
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
