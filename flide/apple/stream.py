"""What every MLX decoder of this package shares (qwen35.py, lfm2.py): a request's state (the prefix) once, in
chunks, then its questions end to end in one stream after it, from what each layer kept of the prefix.

A model built on `Stack` holds `embed_tokens`, `layers` and a final `norm`; each layer is a `Block` with
`input_layernorm`, its mixer (`self_attn` when `full`, else `linear_attn`) and the feed-forward `mlp` behind
`post_attention_layernorm`. A mixer's `prefix(x, kept)` runs a chunk of the prefix after what it kept and returns
(output, what it keeps now); its `stream` runs the questions from what the prefix kept: attention as
`stream(x, kept, positions, mask)`, the other kind as `stream(x, kept, starts, lens)`."""
from __future__ import annotations

from dataclasses import dataclass, field

import mlx.core as mx
import mlx.nn as nn

CHUNK = 4096   # tokens per prefix chunk and per question stream: bounds the work memory of one forward


def _norm(x, w, eps):
    """RMS norm with a float32 scale, back in x's dtype (a Qwen3.5 checkpoint's w loads as 1 + w)."""
    return mx.fast.rms_norm(x, w, eps).astype(x.dtype)


class Norm(nn.Module):
    def __init__(self, dim: int, eps: float):
        super().__init__()
        self.weight = mx.ones((dim,), dtype=mx.float32)
        self.eps = eps

    def __call__(self, x):
        return _norm(x, self.weight, self.eps)


class Block(nn.Module):
    def mixer(self):
        return self.self_attn if self.full else self.linear_attn

    def finish(self, h, r):
        h = h + r
        return h + self.mlp(self.post_attention_layernorm(h))


@dataclass
class Prefix:
    """What the questions of a request read from its prefix: per layer, keys and values (attention) or what the
    other kind keeps (DeltaNet's conv tail and state, LFM2's conv tail); None in every layer for an empty prefix."""
    length: int
    layers: list = field(default_factory=list)
    rows: dict = field(default_factory=dict)   # the hidden rows `prefix` was asked for: {layer: [len(positions), hidden]}


class Stack(nn.Module):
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


def settle(model, params: dict, bits: int | None):
    """The checkpoint's tensors `params` (lazy, as mx.load gives them) into `model`, with `bits` 8 the decoder's
    projections and the embedding in 8 bits (groups of 64), then evaluated one layer at a time with `params` let go:
    a whole model evaluated at once holds every weight in full precision until the last is quantized (d1-3B in 8 bits:
    7.7 GiB at its peak for the 2.7 GiB it keeps, 2.8 GiB one layer at a time). Each layer's freed buffers go
    back to the system at once, where MLX's cache would hold up to a quarter of the Mac's GPU memory."""
    model.load_weights(list(params.items()), strict=True)
    params.clear()
    if bits:
        nn.quantize(model, group_size=64, bits=bits,
                    class_predicate=lambda path, m: isinstance(m, (nn.Linear, nn.Embedding))
                    and m.weight.shape[-1] % 64 == 0)
    for part in [model.embed_tokens, *model.layers]:
        mx.eval(part.parameters())
        mx.clear_cache()   # the layer's full-precision buffers back to the system, not kept in MLX's cache
    mx.eval(model.parameters())
    return model

# SPDX-License-Identifier: Apache-2.0
