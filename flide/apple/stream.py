"""What every MLX decoder of this package shares (backbones/qwen35.py, lfm2.py): a request's state (the prefix)
once, in chunks, then its questions end to end in one stream after it, from what each layer kept of the prefix.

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


@dataclass
class Midloop:
    passes: int
    blocks: list[tuple[int, int]]

    @classmethod
    def parse(cls, cfg, layers: int) -> Midloop | None:
        c = dict(cfg or {})
        if c.get("strategy", "euler") != "euler" or c.get("conv", "A") != "A":
            raise ValueError(f"midloop {c}: only the damped Euler form (strategy euler, conv A)")
        if int(c.get("n_gate") or 0) or int(c.get("n_lora") or 0):
            raise ValueError("midloop: only the parameter-free form (n_gate = n_lora = 0)")
        if float(c.get("gamma", 1.0)) != 1.0:
            raise ValueError(f"midloop gamma {c['gamma']}: only 1")
        blocks = sorted(((int(a), int(b)) for a, b in (c.get("blocks") or [[c["a"], c["b"]]])), key=lambda w: w[1])
        passes = int(c.get("passes") or 1)
        if passes < 1 or any(not 0 <= a <= b < layers for a, b in blocks) or \
                any(a <= prev for (_, prev), (a, _) in zip(blocks, blocks[1:])):
            raise ValueError(f"midloop {c}: blocks apart and inside the {layers} layers, passes >= 1")
        return cls(passes, blocks) if passes > 1 else None


def _layer_order(layers: int, taps: dict, midloop: Midloop | None):
    """(layer, pass starts, pass ends) through the deepest tap. Tap j + 1 reads after zero-based layer j."""
    indices = range(layers)[:layers if None in taps else max(taps, default=0)]
    out, i = [], 0
    if midloop is not None:
        for a, b in midloop.blocks:
            if a >= len(indices):
                break
            if any(k is not None and a < k <= b for k in taps):
                raise ValueError(f"midloop: a read inside the block of layers {a} to {b}")
            out += [(j, False, False) for j in range(i, a)]
            out += [(j, j == a, j == b) for _ in range(midloop.passes) for j in range(a, b + 1)]
            i = b + 1
    return out + [(j, False, False) for j in indices[i:]]


class Stack(nn.Module):
    midloop = None

    def prefix(self, tokens: list[int], taps: dict | None = None) -> Prefix:
        """The prefix in chunks of CHUNK tokens, evaluated layer by layer (a whole chunk's graph at once holds several
        layers' work: 4.1 against 2.6 GiB at 6.7k tokens on 0.8B, the same time). `taps` maps a layer as `stream`'s
        does to prefix positions in rising order; their rows land in the Prefix's `rows`."""
        if self.midloop is not None:
            raise ValueError("midloop on a Mac requires an empty prefix")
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

    def stream(self, p: Prefix, suffixes: list[list[int]], taps: dict, *, bidirectional: bool = False,
               media=None) -> dict:
        """Hidden states of the questions `suffixes`, all in one stream after the prefix: `taps` maps a layer (None:
        after the final norm, k: the residual after decoder layer k, 0 the embeddings) to stream positions; returns
        the rows [len(positions), hidden] for each. `media` (stream positions, rows [n, hidden]): embeddings written
        over those positions' tokens (a plan's media inside branches)."""
        if self.midloop is not None and p.length:
            raise ValueError("midloop on a Mac requires an empty prefix")
        order = _layer_order(len(self.layers), taps, self.midloop)
        lens = [len(s) for s in suffixes]
        starts = [sum(lens[:i]) for i in range(len(lens))]
        N = sum(lens)
        seg = mx.concatenate([mx.full((n,), i, dtype=mx.int32) for i, n in enumerate(lens)])
        own = mx.concatenate([mx.arange(n, dtype=mx.int32) for n in lens])
        mask = seg[:, None] == seg[None, :]
        if not bidirectional:
            mask = mask & (own[:, None] >= own[None, :])
        if p.length:
            mask = mx.concatenate([mx.ones((N, p.length), dtype=mx.bool_), mask], axis=1)
        mask = mask[None, None]
        positions = own + p.length
        out = {}
        h = self.embed_tokens(mx.array([[t for s in suffixes for t in s]]))
        if media is not None:
            h[0, media[0]] = media[1].astype(h.dtype)
        if 0 in taps:
            out[0] = h[0, mx.array(taps[0])]
        for i, first, end in order:
            layer = self.layers[i]
            if first:
                start = h
            x = layer.input_layernorm(h)
            if layer.full:
                r = layer.self_attn.stream(x, p.layers[i], positions, mask)
            else:
                r = layer.linear_attn.stream(x, p.layers[i], starts, lens)
            h = layer.finish(h, r)
            if end:
                xf = start.astype(mx.float32)
                h = (xf + (1.0 / self.midloop.passes) * (h.astype(mx.float32) - xf)).astype(h.dtype)
                del start, xf
            if i + 1 in taps:
                out[i + 1] = h[0, mx.array(taps[i + 1])]
            mx.eval(h, list(out.values()))   # layer by layer, as the prefix: one graph of every layer holds them all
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
