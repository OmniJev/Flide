"""Qwen3.5 dense text models in MLX, run the way Flide runs them: a request's state (the prefix) once, then every
question end to end in one stream from the prefix's keys, values and recurrent states.

Layers as in the checkpoint's reference: full attention every `full_attention_interval` layers (queries gated, partial
rotary positions, per-head norms), Gated DeltaNet in the others (a causal depthwise convolution over q, k, v, then the
gated delta recurrence, gdn.py), an MLP after each. Norm scales are kept in float32 (the checkpoint stores w and
scales by 1 + w), as are the recurrence's inputs and state.

In the question stream, attention lets each token see the whole prefix and the tokens of its own question before it,
at positions counted on from the prefix's end; the convolution of each question starts from the prefix's last inputs,
and its recurrence from the prefix's state. Weights load from the checkpoint's safetensors; `bits` 8 stores the
decoder's projections and the embedding in 8 bits (groups of 64), the output head is read in float32 by the family's
heads either way."""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn

from . import gdn

CHUNK = 4096   # tokens per prefix chunk and per question stream: bounds the work memory of one forward
CONV = "model"   # DeltaNet's convolution, SiLU, q/k norm and recurrence inputs in the model's dtype (state float32), as
# mlx-lm and the CUDA kernels; "float32": all in float32, nearer a float32 referee and a fifth slower a layer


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
    k_heads: int
    v_heads: int
    k_dim: int
    v_dim: int
    conv: int
    full: tuple[bool, ...]
    rope_dims: int
    rope_theta: float
    tied: bool

    @classmethod
    def of(cls, config) -> "Config":
        t = config.get_text_config() if hasattr(config, "get_text_config") else config
        rp = dict(getattr(t, "rope_parameters", None) or {})
        head_dim = getattr(t, "head_dim", None) or t.hidden_size // t.num_attention_heads
        types = getattr(t, "layer_types", None)
        if types:
            full = tuple(x == "full_attention" for x in types)
        else:
            every = getattr(t, "full_attention_interval", 4)
            full = tuple((i + 1) % every == 0 for i in range(t.num_hidden_layers))
        tied = getattr(config, "tie_word_embeddings", None)
        if tied is None:
            tied = getattr(t, "tie_word_embeddings", False)
        return cls(hidden=t.hidden_size, layers=t.num_hidden_layers, inter=t.intermediate_size,
                   heads=t.num_attention_heads, kv_heads=t.num_key_value_heads, head_dim=head_dim, eps=t.rms_norm_eps,
                   vocab=t.vocab_size, k_heads=t.linear_num_key_heads, v_heads=t.linear_num_value_heads,
                   k_dim=t.linear_key_head_dim, v_dim=t.linear_value_head_dim, conv=t.linear_conv_kernel_dim,
                   full=full, rope_dims=int(head_dim * rp.get("partial_rotary_factor", 1.0)),
                   rope_theta=float(rp.get("rope_theta", getattr(t, "rope_theta", 10000.0))), tied=bool(tied))


def _norm(x, w, eps):
    """RMS norm with a float32 scale (1 + the checkpoint's w), back in x's dtype."""
    return mx.fast.rms_norm(x, w, eps).astype(x.dtype)


class Norm(nn.Module):
    def __init__(self, dim: int, eps: float):
        super().__init__()
        self.weight = mx.ones((dim,), dtype=mx.float32)
        self.eps = eps

    def __call__(self, x):
        return _norm(x, self.weight, self.eps)


class Attention(nn.Module):
    def __init__(self, c: Config):
        super().__init__()
        self.c = c
        self.q_proj = nn.Linear(c.hidden, c.heads * c.head_dim * 2, bias=False)
        self.k_proj = nn.Linear(c.hidden, c.kv_heads * c.head_dim, bias=False)
        self.v_proj = nn.Linear(c.hidden, c.kv_heads * c.head_dim, bias=False)
        self.o_proj = nn.Linear(c.heads * c.head_dim, c.hidden, bias=False)
        self.q_norm = Norm(c.head_dim, c.eps)
        self.k_norm = Norm(c.head_dim, c.eps)

    def _qkv(self, x, positions):
        """Queries, keys, values [1, heads, L, D] at `positions` (an int offset, or one position per token)."""
        c = self.c
        L = x.shape[1]
        q, gate = mx.split(self.q_proj(x).reshape(1, L, c.heads, 2 * c.head_dim), 2, axis=-1)
        q = self.q_norm(q)
        k = self.k_norm(self.k_proj(x).reshape(1, L, c.kv_heads, c.head_dim))
        v = self.v_proj(x).reshape(1, L, c.kv_heads, c.head_dim).transpose(0, 2, 1, 3)
        if isinstance(positions, int):
            rope = lambda t: mx.fast.rope(t.transpose(0, 2, 1, 3), c.rope_dims, traditional=False,
                                          base=c.rope_theta, scale=1.0, offset=positions)
        else:   # one position per token: each token its own batch row, so the offsets differ token to token
            rope = lambda t: mx.fast.rope(t.transpose(1, 2, 0, 3), c.rope_dims, traditional=False,
                                          base=c.rope_theta, scale=1.0, offset=positions).transpose(2, 1, 0, 3)
        return rope(q), rope(k), v, gate.reshape(1, L, -1)

    def prefix(self, x, kv):
        """A chunk of the prefix after the keys and values `kv` already holds: (output, kv grown by the chunk)."""
        start = 0 if kv is None else kv[0].shape[2]
        q, k, v, gate = self._qkv(x, start)
        if kv is not None:
            k, v = mx.concatenate([kv[0], k], axis=2), mx.concatenate([kv[1], v], axis=2)
        o = mx.fast.scaled_dot_product_attention(q, k, v, scale=self.c.head_dim ** -0.5, mask="causal")
        return self._out(o, gate), (k, v)

    def stream(self, x, kv, positions, mask):
        """The question stream over the prefix's keys and values `kv` (None for no prefix)."""
        q, k, v, gate = self._qkv(x, positions)
        if kv is not None:
            k, v = mx.concatenate([kv[0], k], axis=2), mx.concatenate([kv[1], v], axis=2)
        o = mx.fast.scaled_dot_product_attention(q, k, v, scale=self.c.head_dim ** -0.5, mask=mask)
        return self._out(o, gate)

    def _out(self, o, gate):
        L = o.shape[2]
        o = o.transpose(0, 2, 1, 3).reshape(1, L, -1)
        return self.o_proj(o * mx.sigmoid(gate))


def _silu32(y):
    return (y * mx.sigmoid(y)).astype(mx.float32)


def _gate(h, w, z):
    return (h * w).astype(mx.float32) * nn.silu(z.astype(mx.float32))


_silu32_c = mx.compile(_silu32, shapeless=True)
_gate_c = mx.compile(_gate, shapeless=True)


class DeltaNet(nn.Module):
    def __init__(self, c: Config):
        super().__init__()
        self.c = c
        self.kd, self.vd = c.k_heads * c.k_dim, c.v_heads * c.v_dim
        self.width = 2 * self.kd + self.vd
        self.in_proj_qkv = nn.Linear(c.hidden, self.width, bias=False)
        self.in_proj_z = nn.Linear(c.hidden, self.vd, bias=False)
        self.in_proj_b = nn.Linear(c.hidden, c.v_heads, bias=False)
        self.in_proj_a = nn.Linear(c.hidden, c.v_heads, bias=False)
        self.conv_w = mx.zeros((c.conv, self.width), dtype=mx.float32)   # tap j of the causal kernel in row j
        self.A_log = mx.zeros((c.v_heads,), dtype=mx.float32)
        self.dt_bias = mx.zeros((c.v_heads,), dtype=mx.float32)
        self.norm_w = mx.ones((c.v_dim,))
        self.out_proj = nn.Linear(self.vd, c.hidden, bias=False)

    def _conv(self, xin, n):
        """The causal depthwise convolution with SiLU in xin's dtype (CONV, float32 out with "float32"): `xin`
        holds conv-1 inputs before the first of n. One conv1d (groups = channels), where shifted sums wrote the whole
        stream K times (26.5 against 3.8 ms a layer at 4096 tokens on an M3)."""
        w = self.conv_w.T[:, :, None].astype(xin.dtype)   # [width, K, 1]
        y = mx.conv1d(xin[None], w, groups=xin.shape[-1])[0]
        if CONV != "float32":
            return nn.silu(y)
        return (_silu32_c if gdn.COMPILE else _silu32)(y)

    def _inputs(self, x):
        """The projection's convolution inputs [n, width] in the convolution's dtype (CONV)."""
        qkv = self.in_proj_qkv(x)[0]
        return qkv.astype(mx.float32) if CONV == "float32" else qkv

    def _heads(self, y, x):
        """q, k (normalized), v, g, beta of a stretch of tokens from their convolved inputs y [n, width]."""
        c = self.c
        n = y.shape[0]
        q = y[:, : self.kd].reshape(n, c.k_heads, c.k_dim)
        k = y[:, self.kd: 2 * self.kd].reshape(n, c.k_heads, c.k_dim)
        v = y[:, 2 * self.kd:].reshape(n, c.v_heads, c.v_dim)
        q, k = gdn.normalize(q, k)
        g = gdn.decay(self.A_log, self.in_proj_a(x)[0], self.dt_bias)
        beta = mx.sigmoid(self.in_proj_b(x)[0].astype(mx.float32))
        return q, k, v, g, beta

    def _out(self, o, x):
        """The gated norm of the recurrence's output o [n, v_heads, v_dim] (float32) with z, then the projection."""
        c = self.c
        n = o.shape[0]
        z = self.in_proj_z(x)[0].reshape(n, c.v_heads, c.v_dim)
        h = mx.fast.rms_norm(o, None, c.eps).astype(x.dtype)
        h = (_gate_c if gdn.COMPILE else _gate)(h, self.norm_w, z)
        return self.out_proj(h.astype(x.dtype).reshape(1, n, -1))

    def prefix(self, x, st):
        """A chunk of the prefix after `st` (conv tail [conv-1, width], state [v_heads, v_dim, k_dim], or None)."""
        c = self.c
        n = x.shape[1]
        qkv = self._inputs(x)
        tail, state = st if st is not None else (mx.zeros((c.conv - 1, self.width), dtype=qkv.dtype),
                                                mx.zeros((c.v_heads, c.v_dim, c.k_dim), dtype=mx.float32))
        xin = mx.concatenate([tail.astype(qkv.dtype), qkv])
        q, k, v, g, beta = self._heads(self._conv(xin, n), x)
        o, final = gdn.recur(q, k, v, g, beta, state, [0], [n], save=True)
        # a copy: a slice would keep the chunk's whole input alive in the prefix (MLX slices share their buffer)
        return self._out(o, x), (mx.contiguous(xin[-(c.conv - 1):]), final[0])

    def stream(self, x, st, starts, lens):
        """The question stream: each question's convolution from the prefix's last inputs and its recurrence from the
        prefix's state (st as `prefix` gives it, None for no prefix)."""
        c = self.c
        qkv = self._inputs(x)
        tail, state = st if st is not None else (mx.zeros((c.conv - 1, self.width), dtype=qkv.dtype),
                                                mx.zeros((c.v_heads, c.v_dim, c.k_dim), dtype=mx.float32))
        tail = tail.astype(qkv.dtype)
        # the prefix's last inputs ahead of every question: one convolution over the stream, read at the questions
        parts, at = [], []
        pos = 0
        for b, n in zip(starts, lens):
            parts += [tail, qkv[b: b + n]]
            at.append(mx.arange(pos, pos + n))
            pos += n + c.conv - 1
        xin = mx.concatenate(parts)
        y = self._conv(xin, xin.shape[0] - (c.conv - 1))[mx.concatenate(at)]
        q, k, v, g, beta = self._heads(y, x)
        o, _ = gdn.recur(q, k, v, g, beta, state, starts, lens)
        return self._out(o, x)


class MLP(nn.Module):
    def __init__(self, c: Config):
        super().__init__()
        self.gate_proj = nn.Linear(c.hidden, c.inter, bias=False)
        self.up_proj = nn.Linear(c.hidden, c.inter, bias=False)
        self.down_proj = nn.Linear(c.inter, c.hidden, bias=False)

    def __call__(self, x):
        return self.down_proj(nn.silu(self.gate_proj(x)) * self.up_proj(x))


class Layer(nn.Module):
    def __init__(self, c: Config, full: bool):
        super().__init__()
        self.full = full
        if full:
            self.self_attn = Attention(c)
        else:
            self.linear_attn = DeltaNet(c)
        self.input_layernorm = Norm(c.hidden, c.eps)
        self.post_attention_layernorm = Norm(c.hidden, c.eps)
        self.mlp = MLP(c)

    def mixer(self):
        return self.self_attn if self.full else self.linear_attn

    def finish(self, h, r):
        h = h + r
        return h + self.mlp(self.post_attention_layernorm(h))


@dataclass
class Prefix:
    """What the questions of a request read from its prefix: per layer, keys and values (attention) or the conv
    tail and state (DeltaNet); None in every layer for an empty prefix."""
    length: int
    layers: list = field(default_factory=list)
    rows: dict = field(default_factory=dict)   # the hidden rows `prefix` was asked for: {layer: [len(positions), hidden]}


class Model(nn.Module):
    def __init__(self, c: Config):
        super().__init__()
        self.c = c
        self.embed_tokens = nn.Embedding(c.vocab, c.hidden)
        self.layers = [Layer(c, f) for f in c.full]
        self.norm = Norm(c.hidden, c.eps)

    def prefix(self, tokens: list[int], taps: dict | None = None) -> Prefix:
        """The prefix in chunks of CHUNK tokens, evaluated layer by layer (a whole chunk's graph at once holds several
        layers' work: 4.1 against 2.6 GiB at 6.7k tokens on 0.8B, the same time). `taps` maps a layer as `stream`'s
        does to prefix positions in rising order; their rows land in the Prefix's `rows`."""
        p = Prefix(len(tokens), [None] * len(self.layers))
        taps = taps or {}
        got: dict = {k: [] for k in taps}

        def keep(k, h, s, n):
            at = [q - s for q in taps.get(k, ()) if s <= q < s + n]
            if at:
                got[k].append(h[0, mx.array(at)])

        for s in range(0, len(tokens), CHUNK):
            n = min(CHUNK, len(tokens) - s)
            h = self.embed_tokens(mx.array([tokens[s: s + n]]))
            keep(0, h, s, n)
            for i, layer in enumerate(self.layers):
                r, p.layers[i] = layer.mixer().prefix(layer.input_layernorm(h), p.layers[i])
                h = layer.finish(h, r)
                keep(i + 1, h, s, n)
                mx.eval(h, list(p.layers[i]), [x for v in got.values() for x in v])
            if None in taps:
                keep(None, self.norm(h), s, n)
                mx.eval(got[None])   # the rows, so the chunk's states are not held for them
        p.rows = {k: mx.concatenate(v) for k, v in got.items() if v}
        return p

    def stream(self, p: Prefix, suffixes: list[list[int]], taps: dict) -> dict:
        """Hidden states of the questions `suffixes`, all in one stream after the prefix: `taps` maps a layer (None:
        after the final norm, k: the residual after decoder layer k, 0 the embeddings) to stream positions; returns
        the rows [len(positions), hidden] for each."""
        lens = [len(s) for s in suffixes]
        starts = [sum(lens[:i]) for i in range(len(lens))]
        N = sum(lens)
        seg = mx.concatenate([mx.full((n,), i, dtype=mx.int32) for i, n in enumerate(lens)])
        own = mx.concatenate([mx.arange(n, dtype=mx.int32) for n in lens])
        mask = (seg[:, None] == seg[None, :]) & (own[:, None] >= own[None, :])
        if p.length:
            mask = mx.concatenate([mx.ones((N, p.length), dtype=mx.bool_), mask], axis=1)
        mask = mask[None, None]
        positions = own + p.length
        out = {}
        h = self.embed_tokens(mx.array([[t for s in suffixes for t in s]]))
        if 0 in taps:
            out[0] = h[0, mx.array(taps[0])]
        last = max([k for k in taps if k is not None] + ([len(self.layers)] if None in taps else [0]))
        for i, layer in enumerate(self.layers[:last]):
            x = layer.input_layernorm(h)
            if layer.full:
                r = layer.self_attn.stream(x, p.layers[i], positions, mask)
            else:
                r = layer.linear_attn.stream(x, p.layers[i], starts, lens)
            h = layer.finish(h, r)
            if i + 1 in taps:
                out[i + 1] = h[0, mx.array(taps[i + 1])]
        if None in taps:
            out[None] = self.norm(h)[0, mx.array(taps[None])]
        return out


def _text_key(key: str) -> str | None:
    """A checkpoint tensor's name in this model, None for the tensors it does not hold (vision, MTP, output head)."""
    for p in ("model.language_model.", "language_model.model.", "model."):
        if key.startswith(p):
            rest = key[len(p):]
            if rest.startswith(("visual.", "vision")):
                return None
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

    c = Config.of(config)
    model = Model(c)
    params = {}
    for f in checkpoint_files(model_dir):
        for key, w in mx.load(str(f)).items():
            name = _text_key(key)
            if name is None:
                continue
            if name.endswith(".conv1d.weight"):   # [width, 1, conv] -> one row per tap
                name, w = name.replace(".conv1d.weight", ".conv_w"), w.reshape(w.shape[0], -1).T.astype(mx.float32)
            elif name.endswith(("layernorm.weight", "q_norm.weight", "k_norm.weight")) or name == "norm.weight":
                w = w.astype(mx.float32) + 1.0
            elif name.endswith(("A_log", "dt_bias")):
                w = w.astype(mx.float32)
            elif name.endswith("linear_attn.norm.weight"):
                name, w = name.replace(".norm.weight", ".norm_w"), w.astype(dtype)
            else:
                w = w.astype(dtype)
            params[name] = w
    model.load_weights(list(params.items()), strict=True)
    if bits:
        nn.quantize(model, group_size=64, bits=bits,
                    class_predicate=lambda path, m: isinstance(m, (nn.Linear, nn.Embedding))
                    and m.weight.shape[-1] % 64 == 0)
    mx.eval(model.parameters())
    return model


def head_rows(model_dir: str, tied: bool):
    """The output head's weight from the checkpoint as a torch CPU tensor, for the family's heads (formats)."""
    from safetensors import safe_open

    from ..backbones.load import checkpoint_files

    want = ("model.language_model.embed_tokens.weight", "model.embed_tokens.weight") if tied else ("lm_head.weight",)
    for f in checkpoint_files(model_dir):
        with safe_open(str(f), framework="pt") as h:
            for k in want:
                if k in h.keys():
                    return h.get_tensor(k)
    raise ValueError(f"{model_dir}: no output head ({' or '.join(want)})")


def size_gib(nbytes: int) -> float:
    return math.ceil(nbytes / 2 ** 30 * 10) / 10

# SPDX-License-Identifier: Apache-2.0
