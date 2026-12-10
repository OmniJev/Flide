"""Qwen4's own per-token steps, shared by the packed forward (decoder.py) and the flat CUDA graphs (graphs.py): the
gated residuals of the four streams, the injection of a block's output, and the n-gram features (PLE) with the rows
they look back to along each token's own sequence."""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from ...kernels.fp8 import mm
from ..base import norm_eps
from ..pack import PackedBatch


def _norm_steps(H: torch.Tensor, norm, n: int) -> torch.Tensor:
    """Each of the n streams of H RMS-normed, weight 1 + w, as torch's steps."""
    T = H.shape[0]
    Hf = H.float().view(T, n, -1)
    Hn = (Hf * torch.rsqrt(Hf.pow(2).mean(-1, keepdim=True) + norm_eps(norm))).view(T, -1)
    return (Hn * (1.0 + norm.weight.float())).to(H.dtype)


def gated_residual(mod, H: torch.Tensor, fused: bool | None = None, Hn: torch.Tensor | None = None):
    """transformers' Qwen4TextGatedResidual on the stream H [T, streams * hidden]: the block input [T, hidden], and
    with the injection (a layer's two) also H and the injection projection's output [T, streams], which `inject`
    turns into the weights. On the GPU (`fused`, by default there) the norm and the mix run as one kernel each (hc.py),
    elsewhere as torch's steps. `Hn`: H's norm when the injection that made H computed it (`inject` with `norm`)."""
    n = mod.hc_count
    norm = mod.hc_norm
    fused = H.is_cuda if fused is None else fused
    if fused:
        from .hc import hc_mix, hc_norm, hc_silu

        if Hn is None:
            Hn = hc_norm(H.contiguous(), norm.weight, n, norm_eps(norm))
    elif Hn is None:
        Hn = _norm_steps(H, norm, n)
    T, hid = H.shape[0], mod.hidden_size
    both = getattr(mod, "flide_stacked", None) if fused else None
    if both is not None:   # the down and injection projections in one product (stack_projections)
        r = mod.input_mix_weight_down.weight.shape[0]
        y = mm(Hn, both)
        a, g = hc_silu(y, r, n), y[:, r:r + n]
    else:
        a = F.silu(mm(Hn, mod.input_mix_weight_down.weight) / n)
        g = None
    u = mm(a, mod.input_mix_weight_up.weight)
    if fused:
        x = hc_mix(u, Hn, n)
    else:
        x = (torch.sigmoid(u).view(T, n, hid) * Hn.view(T, n, hid)).mean(dim=-2)
    if mod.block_inject_weight is None:
        return x
    return x, H, g if g is not None else mm(Hn, mod.block_inject_weight.weight)


def stack_projections(mods) -> None:
    """Each gated residual's input-mix down projection [r, streams * hidden] and injection projection [streams, ...] as
    the rows of one weight padded with zero rows to a multiple of 16 (`flide_stacked`; the two weights become views of
    it, so no memory is added): `gated_residual` then reads the normed streams once. On its own the injection's 4-row
    product ran on a misaligned sm80 kernel; together they cost what the down projection alone does (3600 tokens on an
    H200: 81.5 to 40.3 us), and the down projection's columns keep their bits (diag_qwen4_hc_gemm.py)."""
    for mod in mods:
        if mod is None or getattr(mod, "block_inject_weight", None) is None:
            continue
        wd, wi = mod.input_mix_weight_down.weight, mod.block_inject_weight.weight
        if not (isinstance(wd, torch.Tensor) and isinstance(wi, torch.Tensor)) \
                or wd.device.type != "cuda" or wd.dtype != wi.dtype:
            continue
        r, n = wd.shape[0], wi.shape[0]
        rows = -(-(r + n) // 16) * 16
        both = torch.zeros(rows, wd.shape[1], device=wd.device, dtype=wd.dtype)
        both[:r].copy_(wd.data)
        both[r:r + n].copy_(wi.data)
        wd.data, wi.data = both[:r], both[r:r + n]
        mod.flide_stacked = both


def inject(H: torch.Tensor, d: torch.Tensor, g: torch.Tensor, fused: bool | None = None, norm=None):
    """A block's output d [T, hidden] added into every stream of H with that stream's weight 2 sigmoid(g / streams)
    (g [T, streams] from gated_residual); one kernel on the GPU (`fused`, by default there). With `norm` (the next
    gated residual's hc_norm) also the new streams' norm, which that one then takes as `Hn`: (H, Hn), in the same
    kernel on the GPU."""
    if H.is_cuda if fused is None else fused:
        from .hc import hc_inject, hc_inject_norm

        g = g if g.stride(1) == 1 else g.contiguous()
        if norm is not None:
            return hc_inject_norm(H.contiguous(), d.contiguous(), g, norm.weight, norm_eps(norm))
        return hc_inject(H.contiguous(), d.contiguous(), g)
    weights = 2 * torch.sigmoid(g / g.shape[1])
    H = H + (d.unsqueeze(-2) * weights.unsqueeze(-1)).flatten(-2)
    return H if norm is None else (H, _norm_steps(H, norm, g.shape[1]))


def _rms(x: torch.Tensor, norm) -> torch.Tensor:
    """transformers' Qwen4TextRMSNorm over the last dimension: float32, weight 1 + w, rounded back."""
    xf = x.float()
    y = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + norm_eps(norm))
    return (y * (1.0 + norm.weight.float())).to(x.dtype)


def _rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """transformers' apply_rotary_pos_emb on x [n, ..., D] with cos, sin [n, R]: the first R channels rotate."""
    R = cos.shape[-1]
    shape = (cos.shape[0],) + (1,) * (x.dim() - 2) + (R,)
    c, s = cos.view(shape), sin.view(shape)
    xr, xp = x[..., :R], x[..., R:]
    rot = torch.cat((-xr[..., R // 2:], xr[..., : R // 2]), dim=-1)
    return torch.cat((xr * c + rot * s, xp), dim=-1)


def last_seen(lo1: torch.Tensor, hi1: torch.Tensor, lo2: torch.Tensor, hi2: torch.Tensor) -> torch.Tensor:
    """The last position of its sequence each query sees, from its key ranges (its prefix part [lo1, hi1), its branch
    part [lo2, hi2)), int32: its own position when it reads one way; under block attention a prefix query's is the
    prefix's end and a branch query's its branch's end, as the same row run alone with that block sees."""
    return ((hi1 - lo1) + (hi2 - lo2) - 1).int()


def prev_rows(b: PackedBatch, shifts) -> torch.Tensor:
    """The stream row of the token `s` positions back along each token's own sequence (its prefix, then its branch)
    for every shift s: [T, len(shifts)] long, -1 before the sequence starts."""
    T = b.n_tokens
    dev = b.positions.device
    pos, job, br = b.positions.long(), b.job.long(), b.branch.long()
    L = int(pos.max()) + 1
    J = b.n_jobs
    owner = torch.where(br < 0, job, J + br)
    table = torch.full(((J + b.n_branches) * L,), -1, dtype=torch.long, device=dev)
    table[owner * L + pos] = torch.arange(T, device=dev)
    P = (b.key_ranges[:, 1] - b.key_ranges[:, 0]).long()   # a branch token's prefix length
    out = []
    for s in shifts:
        q = pos - s
        own = (br >= 0) & (q >= P)
        at = torch.where(own, owner * L + q, job * L + q).clamp(min=0)
        out.append(torch.where(q >= 0, table[at], -1))
    out = torch.stack(out, dim=1)
    if bool(((out < 0) & (pos[:, None] >= torch.tensor(list(shifts), device=dev))).any()):
        raise ValueError("qwen4: a token's predecessors must be in the stream (no context buffer, no resumed states)")
    return out


def ngram_ids(mod, ids: torch.Tensor, prev: torch.Tensor) -> torch.Tensor:
    """transformers' Qwen4MoeTextNGramEmbedding ids [T, heads]: the token and its predecessors (prev [T, ngram_size-1],
    rows of shifts 1, 2, ...), each predecessor replaced by end-of-text once an end-of-text lies between it and the
    token (or it is before the sequence), mixed per n-gram by multiply and xor, then taken modulo each head's prime."""
    eos = mod.eos_token_id
    mult = mod.layer_multipliers
    shifted = [ids]
    cut = torch.zeros_like(ids, dtype=torch.bool)
    for k in range(mod.ngram_size - 1):
        t = torch.where(prev[:, k] >= 0, ids[prev[:, k].clamp(min=0)], eos)
        cut = cut | (t == eos)
        shifted.append(torch.where(cut, eos, t))
    blocks = []
    for n in range(2, mod.ngram_size + 1):
        a = (n - 2) * mod.heads_per_ngram
        e = a + mod.heads_per_ngram
        mixed = shifted[0] * mult[0]
        for k in range(1, n):
            mixed = torch.bitwise_xor(mixed, shifted[k] * mult[k])
        blocks.append(torch.remainder(mixed[:, None], mod.ngram_heads_vocab_sizes[a:e][None])
                      + mod.ngram_heads_offsets[a:e][None])
    return torch.cat(blocks, dim=-1)


def _grouped_rms(x: torch.Tensor, norm) -> torch.Tensor:
    """transformers' Qwen4MoeTextRMSNorm with a group size: each group of channels normed on its own, weight 1 + w."""
    g = norm.group_size or x.shape[-1]
    xf = x.float()
    xf = xf.view(*xf.shape[:-1], -1, g)
    y = (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + norm_eps(norm))).flatten(-2)
    return (y * (1.0 + norm.weight.float())).to(x.dtype)


def ple(mod, H: torch.Tensor, emb: torch.Tensor, conv_rows: torch.Tensor) -> torch.Tensor:
    """transformers' Qwen4MoeTextPLELayer for the stream H [T, streams * hidden] with the n-gram embeddings emb
    [T, ple_embed_dim]; conv_rows [T, kernel] are the rows the dilated convolution reads, oldest first (-1 none)."""
    T = H.shape[0]
    n, hid = mod.hc_count, mod.hidden_size
    key = _grouped_rms(mm(emb, mod.key_proj.weight), mod.norm_key).view(T, n, hid)
    value = mm(emb, mod.value_proj.weight)
    query = _grouped_rms(H, mod.norm_query).view(T, n, hid)
    g = (key * query).sum(dim=-1, keepdim=True) / math.sqrt(hid)
    g = g.abs().clamp_min(1e-6).sqrt() * g.sign()
    gv = torch.sigmoid(g) * value.unsqueeze(-2)
    gvn = _grouped_rms(gv.flatten(-2), mod.norm_conv)
    gv = gv.flatten(-2)
    w = mod.conv1d.weight.squeeze(1).float()   # [channels, kernel]
    if gvn.is_cuda:
        from .hc import ple_conv

        return ple_conv(gvn, gv, w, conv_rows)
    acc = torch.zeros(gvn.shape, dtype=torch.float32, device=gvn.device)
    for k in range(w.shape[1]):
        r = conv_rows[:, k]
        acc += torch.where((r >= 0)[:, None], gvn.index_select(0, r.clamp(min=0)).float(), 0.0) * w[:, k]
    return gv + F.silu(acc.to(gv.dtype))

# SPDX-License-Identifier: Apache-2.0
