"""The Gemma 4 decoder on fewer, larger kernels.

The weights stay the checkpoint's transformers modules. Projections that read the same input are one matrix product
(q, k and v; gate and up), the modules' weights become views into the merged matrix, so the modules still run and no
memory is added. Between the products run the kernels of kernels/pointwise.py: per-head RMSNorm with the rotary
embedding over the whole head (q, k) and the value norm, then after the attention and after the MLP (and the per-layer
input) one pass for the post-norm, the residual add, the layer scalar and the next pre-norm, and GELU-tanh times the
up projection. Each kernel computes in float32 and rounds once at its output; the rotary tables are float32. With
`float32_residual` the residual stream stays in float32 between the layers (the input of each product and the final
norm's output rounded once from it), a dense decoder without per-layer inputs only.
Keys-shared layers read the keys and values of the layer they share with, as transformers does. A mixture-of-experts
layer (26B-A4B) runs its dense MLP and its experts side by side as transformers does: the router reads the layer's
input normed and scaled, its top k weights renormalized and scaled per expert, the experts (kernels/moe.py) read
the second pre-norm, and the two branches are normed, added and normed again. A LoRA adapter's projections run unmerged
beside their weights (lora.attached).
"""
from __future__ import annotations

import torch

from ... import lora, settings
from ...kernels import attention as attn_kernel
from ...kernels import moe as moe_kernel
from ...kernels import pointwise as pw
from ...kernels.fp8 import mm
from ..base import norm_eps


def _geglu(a, b):
    return pw.geglu(a, b)


def _all_reduce(x: torch.Tensor) -> None:
    """The ranks' partial sums of a product added in place (tensor parallelism)."""
    import torch.distributed as dist

    dist.all_reduce(x)


def rmm(x, w):
    """The products of the last layer at the read rows: the batch-invariant kernel, whose sums do not depend on the
    number of rows (a replay holds as many read rows as its length allows, so the count changes with the round).
    A quantized weight (float8, int8) runs its own product, as does int8 calibration's wrapper of a 16-bit weight."""
    from ...kernels.fp8 import mm as fp8_mm
    from ...kernels.invariant import mm as imm

    base = getattr(w, "base", w)
    if not isinstance(base, torch.Tensor):
        return fp8_mm(x, w)
    return imm(x, w) if isinstance(w, torch.Tensor) else w(x, imm)


def _merge(linears):
    """One weight for several bias-free nn.Linear that read the same input; each module's weight becomes a row slice
    of it."""
    if len(linears) == 1:
        return linears[0].weight
    for m in linears:
        if m.bias is not None:
            raise ValueError("fused projections assume bias-free linear layers")
    w = torch.cat([m.weight.data for m in linears], 0)
    at = 0
    for m in linears:
        n = m.weight.shape[0]
        m.weight.data = w[at: at + n]
        at += n
    return w


DENSE_KEYS = ("qkv", "o", "gate_up", "down")


def quantize_dense(weights: list[dict]) -> int:
    """Each layer's dense projections to float8 weights in place (backbones/quant.py), returning how many were
    converted. The per-layer input gate and projection stay in the model's dtype (the keys picked here), as do the
    embedding and the head."""
    from ..quant import Slot, fp8

    return fp8([Slot((i, k), lambda w=w, k=k: w[k], lambda v, w=w, k=k: w.__setitem__(k, v))
                for i, w in enumerate(weights) for k in DENSE_KEYS])


class FusedDecoder:
    def __init__(self, lm, store=None, float32_residual: bool = False, reduce: bool = False):
        """`store`: (float8 copies by parameter name, module names) for projections the loader read as float8 (their
        modules' weights stay on the meta device); their merged weights are built from those copies. `reduce`: the
        weights are this rank's part under tensor parallelism (tp.py), so the output and down projections' partial sums
        are added across the ranks."""
        from ...kernels.fp8 import Fp8Weight

        self.lm = lm
        self.cfg = lm.config
        self.ple = bool(self.cfg.hidden_size_per_layer_input)
        self.dtype = lm.layers[0].mlp.gate_proj.weight.dtype   # merged at this dtype; a cast needs a new decoder
        self.float32_residual = bool(float32_residual)
        self.reduce = bool(reduce)
        if self.float32_residual and (self.ple or getattr(self.cfg, "enable_moe_block", False)):
            raise ValueError("gemma4: a float32 residual stream runs on a dense decoder without per-layer inputs")
        self.w = []

        def fused(mods):
            if store is not None and mods[0].weight.is_meta:
                # each copy leaves the store as it is joined, so the float8 weights are never held twice
                qs, ss = zip(*(store[0].pop(store[1][id(m)] + ".weight") for m in mods))
                return Fp8Weight(torch.cat(qs), torch.cat(ss), None, self.dtype)
            return _merge(mods)

        for layer in lm.layers:
            a, mlp = layer.self_attn, layer.mlp
            mods = ([a.q_proj] if a.is_kv_shared_layer else
                    [a.q_proj, a.k_proj] + ([a.v_proj] if a.v_proj is not None else []))
            gu = [mlp.gate_proj, mlp.up_proj]
            w = {"qkv": lora.attached(fused(mods), mods), "o": lora.attached(fused([a.o_proj]), [a.o_proj]),
                 "gate_up": lora.attached(fused(gu), gu), "down": lora.attached(fused([mlp.down_proj]), [mlp.down_proj]),
                 "inter": mlp.gate_proj.weight.shape[0], "hd": a.head_dim,
                 "nh": a.q_proj.weight.shape[0] // a.head_dim,
                 "nkv": 0 if a.is_kv_shared_layer else a.k_proj.weight.shape[0] // a.head_dim,
                 "window": int(a.sliding_window or 0)}
            if self.ple:
                w["ple_gate"] = lora.attached(layer.per_layer_input_gate.weight, [layer.per_layer_input_gate])
                w["ple_proj"] = lora.attached(layer.per_layer_projection.weight, [layer.per_layer_projection])
            if getattr(layer, "enable_moe_block", False):
                r, ex = layer.router, layer.experts
                # the router's norm has no weight of its own; its scale and 1 / sqrt(hidden) are one float32 weight
                w["moe"] = {"router": r.proj.weight, "router_norm": (r.scale.float() * r.scalar_root_size).contiguous(),
                            "expert_scale": r.per_expert_scale, "experts": ex.gate_up_proj,
                            "experts_down": ex.down_proj, "inter": ex.intermediate_dim, "topk": self.cfg.top_k_experts}
            self.w.append(w)

    def tables(self, pos: torch.Tensor) -> dict:
        """Float32 rotary tables [T, hd] per layer type."""
        x = torch.empty(0, device=pos.device, dtype=torch.float32)
        return {t: tuple(c[0] for c in self.lm.rotary_emb(x, pos[None], t)) for t in self.lm.unique_layer_types}

    def per_layer_inputs(self, llm: torch.Tensor, emb: torch.Tensor):
        if not self.ple:
            return None
        lm = self.lm
        ids = lm.get_per_layer_inputs(llm[None], None)[0]
        if not settings.batch_invariant:
            return lm.project_per_layer_inputs(emb[None], ids[None])[0]
        # transformers' projection and norm, with the batch-invariant product and a norm of one program per row (the
        # Linear and the torch reduction pick their kernels by the number of rows)
        T, n = ids.shape[0], ids.shape[-1]
        norm = lm.per_layer_projection_norm
        p = mm(emb, lm.per_layer_model_projection.weight) * lm.per_layer_model_projection_scale
        p = pw.rms_norm(p.view(-1, n), norm.weight, norm_eps(norm), offset=False).view(T, -1, n)
        return (p + ids) * lm.per_layer_input_scale

    def __call__(self, emb, llm, pos, masks, top: int | None = None, reads: dict | None = None, rows=None):
        """Hidden states after `top` layers (all by default) of the stream emb [T, hidden] (raw ids llm, positions
        pos, the packed metadata per layer type in `masks`), before the final norm; `reads` {layer: rows} collects
        the residual stream after those layers (0: the embeddings). With `rows` (no sessions or reads), the last layer runs its queries, attention, output projection and MLP at those
        rows only and the result holds those rows."""
        lm, cfg = self.lm, self.cfg
        layers = lm.layers
        top = len(layers) if top is None else top
        T = emb.shape[0]
        tabs = self.tables(pos)
        pli = self.per_layer_inputs(llm, emb)
        eps = cfg.rms_norm_eps
        out = {}
        h = emb.float() if self.float32_residual else emb
        dt = self.dtype if self.float32_residual else None   # the products' inputs, rounded once from the stream
        if reads and 0 in reads:
            out[0] = emb[reads[0]]
        x = pw.rms_norm(h, layers[0].input_layernorm.weight, norm_eps(layers[0].input_layernorm), offset=False, dtype=dt)
        shared: dict[str, tuple] = {}
        for i in range(top):
            layer, w = layers[i], self.w[i]
            a = layer.self_attn
            meta = masks[a.layer_type]
            nh, nkv, hd = w["nh"], w["nkv"], w["hd"]
            cos, sin = tabs[a.layer_type]
            last = rows is not None and i == len(layers) - 1
            if last:   # queries only at the read rows; keys and values of every row
                Tq = rows.shape[0]
                q = pw.gemma_norm_rope(rmm(x.index_select(0, rows), w["qkv"][: nh * hd]).view(Tq, nh, hd),
                                       cos.index_select(0, rows), sin.index_select(0, rows), a.q_norm.weight,
                                       norm_eps(a.q_norm))
                kv, c0 = None if a.is_kv_shared_layer else mm(x, w["qkv"][nh * hd:]), 0
            else:
                Tq = T
                kv, c0 = mm(x, w["qkv"]), nh * hd
                q = pw.gemma_norm_rope(kv[:, : nh * hd].view(T, nh, hd), cos, sin, a.q_norm.weight, norm_eps(a.q_norm))
            if a.is_kv_shared_layer:
                k, v = shared[a.layer_type]
            else:
                kr = kv[:, c0: c0 + nkv * hd].view(T, nkv, hd)
                vr = kv[:, c0 + nkv * hd:].view(T, nkv, hd) if a.v_proj is not None else kr
                k = pw.gemma_norm_rope(kr, cos, sin, a.k_norm.weight, norm_eps(a.k_norm))
                v = pw.gemma_norm_rope(vr, None, None, None, norm_eps(a.v_norm))
                if a.store_full_length_kv:
                    shared[a.layer_type] = (k, v)
            k1, v1 = (k, v) if meta.ctx is None else meta.ctx.keys(a, k, v)
            ac = attn_kernel.config(q.device, q.dtype, hd)
            if last:
                rr = meta.ranges.index_select(0, rows)
                R = attn_kernel.block_ranges(rr[:, 0], rr[:, 1], rr[:, 2], rr[:, 3], ac["BLOCK_M"], ac["BLOCK_N"],
                                             exact=True, groups=Tq)
                o = attn_kernel.attention(q, k1, v1, k, v, tuple(t.index_select(0, rows) for t in meta.tok), meta.k1,
                                          meta.tok, R, 1.0, w["window"], ac, qranges=rr.T)
                h = h.index_select(0, rows)
                pli = pli.index_select(0, rows) if pli is not None else None
            else:
                o = attn_kernel.attention(q, k1, v1, k, v, meta.tok, meta.k1, meta.tok, meta.R(ac), 1.0, w["window"],
                                          ac)
            m_ = rmm if last else mm   # the read rows of the last layer: products whose sums ignore the row count
            d = m_(o.reshape(Tq, nh * hd), w["o"])
            if self.reduce:
                _all_reduce(d)
            # the attention's tensors go before the MLP and its input once read (shared keys stay in `shared`): the
            # peak of a long packed batch is the MLP alone, and the session store sized after it keeps the rest
            q = k = v = k1 = v1 = o = kv = kr = vr = None
            h, x = pw.sandwich(d, h, layer.post_attention_layernorm.weight, eps,
                               w2=layer.pre_feedforward_layernorm.weight, dtype=dt)
            d = None
            n = w["inter"]
            gu = m_(x, w["gate_up"])
            x = None
            g = _geglu(gu[:, :n], gu[:, n:])
            gu = None
            d = m_(g, w["down"])
            g = None
            if self.reduce:
                _all_reduce(d)
            if "moe" in w:
                d = self._moe(layer, w["moe"], h, d, eps)
            nxt = layers[i + 1].input_layernorm.weight if i + 1 < top else None
            if self.ple:
                h, _ = pw.sandwich(d, h, layer.post_feedforward_layernorm.weight, eps)
                g = pw.geglu(m_(h, w["ple_gate"]), pli[:, i])
                h, x = pw.sandwich(m_(g, w["ple_proj"]), h, layer.post_per_layer_input_norm.weight, eps,
                                   scale=layer.layer_scalar, w2=nxt)
            else:
                h, x = pw.sandwich(d, h, layer.post_feedforward_layernorm.weight, eps, scale=layer.layer_scalar,
                                   w2=nxt, dtype=dt)
            if reads and i + 1 in reads:
                out[i + 1] = h[reads[i + 1]].to(self.dtype)
        return h, out

    @staticmethod
    def _moe(layer, w: dict, h: torch.Tensor, dense: torch.Tensor, eps: float) -> torch.Tensor:
        """The feed-forward of a mixture-of-experts layer from its input h (the residual stream after attention) and
        its dense MLP's output: the two branches normed and added (moe.combine_norm)."""
        r = pw.rms_norm(h, w["router_norm"], eps, offset=False)
        logits, _ = moe_kernel.router(r, w["router"])
        top, ids = moe_kernel.route(logits, w["topk"], w["expert_scale"])
        x2 = pw.rms_norm(h, layer.pre_feedforward_layernorm_2.weight, eps, offset=False)
        y = moe_kernel.experts(x2, w, top, ids, lambda gu, n: _geglu(gu[:, :n], gu[:, n:]))
        return moe_kernel.combine_norm(y, dense, layer.post_feedforward_layernorm_1.weight,
                                       layer.post_feedforward_layernorm_2.weight, w["topk"], eps)

    def final(self, h: torch.Tensor) -> torch.Tensor:
        norm = self.lm.norm
        return pw.rms_norm(h, norm.weight, norm_eps(norm), offset=False, dtype=self.dtype)

# SPDX-License-Identifier: Apache-2.0
