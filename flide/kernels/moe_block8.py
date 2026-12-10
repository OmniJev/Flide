"""Mixture-of-experts products with block-scaled float8 experts, as the official FP8 checkpoints of Qwen3.5 MoE and
Qwen4 MoE store them: e4m3 weights with one scale for every 128 x 128 block (`weight_scale_inv`, w = q * scale).

A row going into a product is scaled to float8 per 128 columns on the fly (scale = amax / 448, at least 1e-10 / 448),
and each 128-wide step of the product, float8 by float8 into float32, is multiplied by the row's scale and the block's
before it joins the sum: the w8a8 block products the checkpoints are served with elsewhere (DeepSeek-V3's recipe).
Shapes and grouping are kernels/moe.py's, so the products replay inside CUDA graphs and a token's rows depend on its own
rows only.
"""
from __future__ import annotations

import torch
import triton
import triton.language as tl

from .fp8 import FP8

GROUP = 128   # the checkpoints' block: 128 output rows by 128 input columns


@triton.jit
def _quant_kernel(X, Q, S, K, sx, sq, ss, G: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    g = tl.program_id(1)
    cols = g * G + tl.arange(0, G)
    m = cols < K
    x = tl.load(X + row * sx + cols, mask=m, other=0.0).to(tl.float32)
    s = tl.math.div_rn(tl.maximum(tl.max(tl.abs(x), 0), 1e-10), 448.0)
    q = tl.clamp(tl.math.div_rn(x, s), -448.0, 448.0)
    tl.store(Q + row * sq + cols, q.to(Q.dtype.element_ty), mask=m)
    tl.store(S + row * ss + g, s)


@triton.jit(do_not_specialize=["n_pairs", "NBM"])   # pairs and row blocks follow the round
def _grouped_kernel(A, SA, B, SB, C, WT, ROWS, BLK_E, USED, n_pairs, N, KD, topk, sa, ssa, sbe, sbn, sse, ssn, sc,
                    NBM, BY_TOKEN: tl.constexpr, MUL_W: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr,
                    BK: tl.constexpr, GM: tl.constexpr):
    if GM:   # GM row blocks (of one expert, mostly) through every column tile before the next ones
        pid = tl.program_id(0)
        width = GM * tl.cdiv(N, BN)
        first = pid // width * GM
        size = tl.minimum(NBM - first, GM)
        pm = first + pid % width % size
        pn = pid % width // size
    else:
        pm = tl.program_id(0)
        pn = tl.program_id(1)
    if pm * BM >= tl.load(USED):
        return
    e = tl.load(BLK_E + pm).to(tl.int64)
    pairs = tl.load(ROWS + pm * BM + tl.arange(0, BM))
    valid = pairs < n_pairs
    arow = (pairs // topk if BY_TOKEN else pairs).to(tl.int64)
    cols = pn * BN + tl.arange(0, BN)
    mc = cols < N
    ks = tl.arange(0, BK)
    a_ptr = A + arow[:, None] * sa + ks[None, :]
    b_ptr = B + e * sbe + cols[None, :].to(tl.int64) * sbn + ks[:, None]
    sa_ptr = SA + arow * ssa
    sb_ptr = SB + e * sse + (cols // BK).to(tl.int64) * ssn
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k0 in range(0, KD, BK):   # one step a block of the checkpoint's (BK is its 128)
        mk = ks < KD - k0
        a = tl.load(a_ptr, mask=valid[:, None] & mk[None, :], other=0.0)
        b = tl.load(b_ptr, mask=mk[:, None] & mc[None, :], other=0.0)
        s_a = tl.load(sa_ptr, mask=valid, other=0.0)
        s_b = tl.load(sb_ptr, mask=mc, other=0.0)
        acc += tl.dot(a, b) * s_a[:, None] * s_b[None, :]
        a_ptr += BK
        b_ptr += BK
        sa_ptr += 1
        sb_ptr += 1
    if MUL_W:
        acc = acc * tl.load(WT + pairs, mask=valid, other=0.0)[:, None]
    c_ptr = C + pairs[:, None].to(tl.int64) * sc + cols[None, :]
    tl.store(c_ptr, acc.to(C.dtype.element_ty), mask=valid[:, None] & mc[None, :])


from . import gpu   # noqa: E402  (below the kernels: Triton keys a compiled kernel by the line it starts on)


def quantize_groups(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Rows x [T, K] -> float8 [T, K] and float32 scales [T, ceil(K / 128)], one per 128 columns of a row."""
    T, K = x.shape
    ng = triton.cdiv(K, GROUP)
    q = torch.empty(T, K, device=x.device, dtype=FP8)
    s = torch.empty(T, ng, device=x.device, dtype=torch.float32)
    if T:
        _quant_kernel[(T, ng)](x, q, s, K, x.stride(0), q.stride(0), s.stride(0), G=GROUP, num_warps=1)
    return q, s


def grouped(a, w: torch.Tensor, w_scale: torch.Tensor, out: torch.Tensor, rows, blocks, used, topk: int,
            by_token: bool, weights: torch.Tensor | None = None, tile: tuple = (64, 128, 4, 4, 0)) -> torch.Tensor:
    """kernels/moe.grouped with block-scaled float8 experts w [E, N, K] (scales [E, ceil(N / 128), ceil(K / 128)]),
    the rows `a` scaled to float8 per 128 columns here, or given so as (rows, scales)."""
    aq, sa = a if isinstance(a, tuple) else quantize_groups(a if a.stride(-1) == 1 else a.contiguous())
    bm, bn, warps, stages, gm = tile
    stages = gpu.fit_stages(stages, aq.device)
    if GROUP % bn:
        raise ValueError(f"block float8 experts: {bn} columns a tile do not divide the {GROUP}-row blocks")
    n_pairs = out.shape[0]
    N, KD = w.shape[1], w.shape[2]
    nbm = blocks.shape[0]
    grid = (nbm * triton.cdiv(N, bn),) if gm else (nbm, triton.cdiv(N, bn))
    _grouped_kernel[grid](aq, sa, w, w_scale, out, weights if weights is not None else out, rows, blocks, used,
                          n_pairs, N, KD, topk, aq.stride(0), sa.stride(0), w.stride(0), w.stride(1),
                          w_scale.stride(0), w_scale.stride(1), out.stride(0), nbm, BY_TOKEN=by_token,
                          MUL_W=weights is not None, BM=bm, BN=bn, BK=GROUP, GM=gm, num_warps=warps,
                          num_stages=stages)
    return out

# SPDX-License-Identifier: Apache-2.0
