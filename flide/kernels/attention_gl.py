"""The exact-range attention of kernels/attention.py in Gluon, for the NVIDIA parts with mma.sync and about 100 KB of
shared memory a block (gpu.mma_sync_small: sm_86, sm_89, sm_120, sm_121). The Triton kernel's tile, products and online
softmax (on an H100 its bits; an A40 rounds 128- and 256-dim heads a little differently, the compilers ordering the
products their own way), with the operands placed by hand: a 256-dim query tile stays in shared memory and is read 64
head dims at a time, the key and value blocks come in by asynchronous copies one block ahead of their products, and the
operands are read as the products take them (two elements per 32 bits). A40 at 4k to 16k tokens, d 256 / 128 / 64:
92 / 103 / 95 TF/s against 53 / 62 / 82 for the Triton kernel at the same tile (bench/attn_gl_check.py).

Only what the decoders call with exact ranges (attention(..., qranges=...)): no window, no image blocks, one part of the
value dims, a head dim of 64, 128 or 256, 16-bit inputs.
"""
from __future__ import annotations

import torch
import triton
from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.experimental.gluon.language.nvidia.ampere import async_copy as cp
from triton.experimental.gluon.language.nvidia.ampere import mma_v2


@gluon.jit
def _pv(acc, pa, v_smem, alpha, c: gl.constexpr, DV: gl.constexpr, RHS: gl.constexpr):
    """Head dims [c * DV, (c + 1) * DV) of the output: the same sums over the key block as the whole product."""
    return mma_v2(pa, v_smem.slice(c * DV, DV, dim=1).load(RHS), acc * alpha[:, None])


@gluon.jit
def _pv_all(acc, pa, v_smem, alpha, NCH: gl.constexpr, DV: gl.constexpr, RHS: gl.constexpr):
    if NCH == 1:
        return (_pv(acc[0], pa, v_smem, alpha, 0, DV, RHS),)
    elif NCH == 2:
        return (_pv(acc[0], pa, v_smem, alpha, 0, DV, RHS), _pv(acc[1], pa, v_smem, alpha, 1, DV, RHS))
    else:
        return (_pv(acc[0], pa, v_smem, alpha, 0, DV, RHS), _pv(acc[1], pa, v_smem, alpha, 1, DV, RHS),
                _pv(acc[2], pa, v_smem, alpha, 2, DV, RHS), _pv(acc[3], pa, v_smem, alpha, 3, DV, RHS))


@gluon.jit
def _block(acc, m_i, l_i, q_smem, q_reg, k_smem, v_smem, qlo, qhi, start, hi, scale_log2,
           MMA: gl.constexpr, LHS: gl.constexpr, RHS: gl.constexpr, BLOCK_M: gl.constexpr, BLOCK_N: gl.constexpr,
           D: gl.constexpr, DK: gl.constexpr, Q_SMEM: gl.constexpr, MASKED: gl.constexpr, NCH: gl.constexpr):
    """One key block already in shared memory: scores, online softmax, output (the Triton kernel's arithmetic). `acc`:
    the output as NCH pieces of D // NCH head dims, each its own product with its slice of the value block, so the
    whole value block is never held in registers."""
    s = gl.zeros([BLOCK_M, BLOCK_N], gl.float32, MMA)
    if Q_SMEM:   # the query tile read DK head dims at a time: the same products, accumulated in the same order
        for d0 in gl.static_range(0, D, DK):
            qa = q_smem.slice(d0, DK, dim=1).load(LHS)
            kb = k_smem.slice(d0, DK, dim=1).permute([1, 0]).load(RHS)
            s = mma_v2(qa, kb, s)
    else:
        s = mma_v2(q_reg, k_smem.permute([1, 0]).load(RHS), s)
    s = s * scale_log2
    if MASKED:
        offs_n = start + gl.arange(0, BLOCK_N, layout=gl.SliceLayout(0, MMA))
        vis = (offs_n[None, :] >= qlo[:, None]) & (offs_n[None, :] < qhi[:, None])
        m_new = gl.maximum(m_i, gl.max(gl.where(vis, s, float("-inf")), 1))
        m_safe = gl.where(m_new == float("-inf"), 0.0, m_new)
        p = gl.where(vis, gl.exp2(s - m_safe[:, None]), 0.0)
        alpha = gl.exp2(m_i - m_safe)
    else:
        m_new = gl.maximum(m_i, gl.max(s, 1))
        p = gl.exp2(s - m_new[:, None])
        alpha = gl.exp2(m_i - m_new)
    l_i = l_i * alpha + gl.sum(p, 1)
    pa = gl.convert_layout(p.to(v_smem.dtype), LHS)
    acc = _pv_all(acc, pa, v_smem, alpha, NCH, D // NCH, RHS)
    return acc, m_new, l_i


@gluon.jit
def _source(acc, m_i, l_i, q_smem, q_reg, k_bufs, v_bufs, K, V, lo, hi, hk, sk_t, sk_h, sv_t, sv_h, qlo, qhi,
            scale_log2, MMA: gl.constexpr, LHS: gl.constexpr, RHS: gl.constexpr, LOAD: gl.constexpr,
            BLOCK_M: gl.constexpr, BLOCK_N: gl.constexpr, D: gl.constexpr, DK: gl.constexpr, Q_SMEM: gl.constexpr,
            MASKED: gl.constexpr, NCH: gl.constexpr):
    """Key blocks [lo, hi) of one source, each copied into shared memory one block ahead of its products."""
    rows = gl.arange(0, BLOCK_N, layout=gl.SliceLayout(1, LOAD))
    cols = gl.arange(0, D, layout=gl.SliceLayout(0, LOAD))
    n = (hi - lo + BLOCK_N - 1) // BLOCK_N
    if n > 0:
        offs = lo + rows
        m = (offs < hi)[:, None]
        cp.async_copy_global_to_shared(k_bufs.index(0), K + offs[:, None] * sk_t + hk * sk_h + cols[None, :], mask=m)
        cp.async_copy_global_to_shared(v_bufs.index(0), V + offs[:, None] * sv_t + hk * sv_h + cols[None, :], mask=m)
        cp.commit_group()
    for i in range(n):
        start = lo + i * BLOCK_N
        if i + 1 < n:   # the next block on its way while this one is used
            offs = start + BLOCK_N + rows
            m = (offs < hi)[:, None]
            nxt = (i + 1) % 2
            cp.async_copy_global_to_shared(k_bufs.index(nxt), K + offs[:, None] * sk_t + hk * sk_h + cols[None, :],
                                           mask=m)
            cp.async_copy_global_to_shared(v_bufs.index(nxt), V + offs[:, None] * sv_t + hk * sv_h + cols[None, :],
                                           mask=m)
            cp.commit_group()
            cp.wait_group(1)
        else:
            cp.wait_group(0)
        acc, m_i, l_i = _block(acc, m_i, l_i, q_smem, q_reg, k_bufs.index(i % 2), v_bufs.index(i % 2), qlo, qhi,
                               start, hi, scale_log2, MMA, LHS, RHS, BLOCK_M, BLOCK_N, D, DK, Q_SMEM, MASKED, NCH)
        gl.barrier()   # both buffers read before the next copy overwrites one
    return acc, m_i, l_i


@gluon.jit(do_not_specialize=["sqr_c"])   # qranges' row stride follows the round, as _attention_fwd's
def _attention_gl(Q, K1, V1, K2, V2, O, R, QR, sqr_t, sqr_c, scale_log2,
                  sq_t, sq_h, sk1_t, sk1_h, sv1_t, sv1_h, sk2_t, sk2_h, sv2_t, sv2_h, so_t, so_h,
                  G: gl.constexpr, D: gl.constexpr, BLOCK_M: gl.constexpr, BLOCK_N: gl.constexpr, DK: gl.constexpr,
                  Q_SMEM: gl.constexpr, KW: gl.constexpr, NCH: gl.constexpr, NUM_WARPS: gl.constexpr):
    MMA: gl.constexpr = gl.NVMMADistributedLayout(version=[2, 0], warps_per_cta=[NUM_WARPS, 1], instr_shape=[16, 8])
    LHS: gl.constexpr = gl.DotOperandLayout(operand_index=0, parent=MMA, k_width=KW)
    RHS: gl.constexpr = gl.DotOperandLayout(operand_index=1, parent=MMA, k_width=KW)
    TPC: gl.constexpr = D // 8 if D // 8 < 32 else 32   # threads along the head dim, 8 elements (16 bytes) each
    LOAD: gl.constexpr = gl.BlockedLayout([1, 8], [32 // TPC, TPC], [NUM_WARPS, 1], [1, 0])
    SMEM: gl.constexpr = gl.SwizzledSharedLayout(vec=8, per_phase=1, max_phase=8, order=[1, 0])
    ROW: gl.constexpr = gl.SliceLayout(1, MMA)

    h = gl.program_id(0)
    pid = gl.num_programs(1) - 1 - gl.program_id(1)
    hk = h // G
    row_lo = gl.load(R + pid * 10)
    row_hi = gl.load(R + pid * 10 + 1)
    if row_hi > row_lo:
        rows_l = row_lo + gl.arange(0, BLOCK_M, layout=gl.SliceLayout(1, LOAD))
        cols_l = gl.arange(0, D, layout=gl.SliceLayout(0, LOAD))
        q_blk = gl.load(Q + rows_l[:, None] * sq_t + h * sq_h + cols_l[None, :], mask=(rows_l < row_hi)[:, None],
                        other=0.0)
        q_smem = gl.allocate_shared_memory(Q.dtype.element_ty, [BLOCK_M, D], SMEM, q_blk)
        if Q_SMEM:
            q_reg = gl.zeros([BLOCK_M, D], Q.dtype.element_ty, LHS)   # unused: the products read q_smem
        else:
            q_reg = q_smem.load(LHS)
        k_bufs = gl.allocate_shared_memory(K1.dtype.element_ty, [2, BLOCK_N, D], SMEM)
        v_bufs = gl.allocate_shared_memory(V1.dtype.element_ty, [2, BLOCK_N, D], SMEM)
        offs_m = row_lo + gl.arange(0, BLOCK_M, layout=ROW)
        mq = offs_m < row_hi
        qlo1 = gl.load(QR + offs_m * sqr_t, mask=mq, other=0)
        qhi1 = gl.load(QR + offs_m * sqr_t + sqr_c, mask=mq, other=0)
        qlo2 = gl.load(QR + offs_m * sqr_t + 2 * sqr_c, mask=mq, other=0)
        qhi2 = gl.load(QR + offs_m * sqr_t + 3 * sqr_c, mask=mq, other=0)
        m_i = gl.full([BLOCK_M], float("-inf"), gl.float32, ROW)
        l_i = gl.zeros([BLOCK_M], gl.float32, ROW)
        if NCH == 1:
            acc = (gl.zeros([BLOCK_M, D], gl.float32, MMA),)
        elif NCH == 2:
            acc = (gl.zeros([BLOCK_M, D // 2], gl.float32, MMA), gl.zeros([BLOCK_M, D // 2], gl.float32, MMA))
        else:
            acc = (gl.zeros([BLOCK_M, D // 4], gl.float32, MMA), gl.zeros([BLOCK_M, D // 4], gl.float32, MMA),
                   gl.zeros([BLOCK_M, D // 4], gl.float32, MMA), gl.zeros([BLOCK_M, D // 4], gl.float32, MMA))
        lo1 = gl.load(R + pid * 10 + 2)
        f01 = gl.load(R + pid * 10 + 3)
        f11 = gl.load(R + pid * 10 + 4)
        hi1 = gl.load(R + pid * 10 + 5)
        lo2 = gl.load(R + pid * 10 + 6)
        f02 = gl.load(R + pid * 10 + 7)
        f12 = gl.load(R + pid * 10 + 8)
        hi2 = gl.load(R + pid * 10 + 9)
        acc, m_i, l_i = _source(acc, m_i, l_i, q_smem, q_reg, k_bufs, v_bufs, K1, V1, lo1, f01, hk, sk1_t,
                                sk1_h, sv1_t, sv1_h, qlo1, qhi1, scale_log2, MMA, LHS, RHS, LOAD, BLOCK_M,
                                BLOCK_N, D, DK, Q_SMEM, True, NCH)
        acc, m_i, l_i = _source(acc, m_i, l_i, q_smem, q_reg, k_bufs, v_bufs, K1, V1, f01, f11, hk, sk1_t,
                                sk1_h, sv1_t, sv1_h, qlo1, qhi1, scale_log2, MMA, LHS, RHS, LOAD, BLOCK_M,
                                BLOCK_N, D, DK, Q_SMEM, False, NCH)
        acc, m_i, l_i = _source(acc, m_i, l_i, q_smem, q_reg, k_bufs, v_bufs, K1, V1, f11, hi1, hk, sk1_t,
                                sk1_h, sv1_t, sv1_h, qlo1, qhi1, scale_log2, MMA, LHS, RHS, LOAD, BLOCK_M,
                                BLOCK_N, D, DK, Q_SMEM, True, NCH)
        acc, m_i, l_i = _source(acc, m_i, l_i, q_smem, q_reg, k_bufs, v_bufs, K2, V2, lo2, f02, hk, sk2_t,
                                sk2_h, sv2_t, sv2_h, qlo2, qhi2, scale_log2, MMA, LHS, RHS, LOAD, BLOCK_M,
                                BLOCK_N, D, DK, Q_SMEM, True, NCH)
        acc, m_i, l_i = _source(acc, m_i, l_i, q_smem, q_reg, k_bufs, v_bufs, K2, V2, f02, f12, hk, sk2_t,
                                sk2_h, sv2_t, sv2_h, qlo2, qhi2, scale_log2, MMA, LHS, RHS, LOAD, BLOCK_M,
                                BLOCK_N, D, DK, Q_SMEM, False, NCH)
        acc, m_i, l_i = _source(acc, m_i, l_i, q_smem, q_reg, k_bufs, v_bufs, K2, V2, f12, hi2, hk, sk2_t,
                                sk2_h, sv2_t, sv2_h, qlo2, qhi2, scale_log2, MMA, LHS, RHS, LOAD, BLOCK_M,
                                BLOCK_N, D, DK, Q_SMEM, True, NCH)
        inv = gl.where(l_i > 0, l_i, 1.0)
        cols_o = gl.arange(0, D // NCH, layout=gl.SliceLayout(0, MMA))
        for c in gl.static_range(NCH):
            out = acc[c] / inv[:, None]
            gl.store(O + offs_m[:, None] * so_t + h * so_h + c * (D // NCH) + cols_o[None, :],
                     out.to(O.dtype.element_ty), mask=mq[:, None])


def attention(q, k1, v1, k2, v2, ranges, qranges, scale: float, cfg: dict, out=None):
    """kernels/attention.attention for exact ranges (qranges int32 [4, Tq]) and the tile rows of cfg (BLOCK_M, 64); its
    own key block GL_BLOCK_N (32, dividing the tile's) and warps GL_WARPS (4), and optionally Q_SMEM (the query tile in
    shared memory), DK (the head dims read at a time from it), KW (the operands' elements per 32 bits) and NCH (the
    pieces the output is accumulated in). Returns (the compiled kernel, out)."""
    Tq, H, D = q.shape
    if out is None:
        out = torch.empty(Tq, H, D, device=q.device, dtype=q.dtype)
    nw = cfg.get("GL_WARPS", 4)   # four warps of 16 rows: the tile's 64 rows
    return _attention_gl[(H, ranges.shape[0])](
        q, k1, v1, k2, v2, out, ranges, qranges, qranges.stride(1), qranges.stride(0), scale * 1.4426950408889634,
        q.stride(0), q.stride(1), k1.stride(0), k1.stride(1), v1.stride(0), v1.stride(1),
        k2.stride(0), k2.stride(1), v2.stride(0), v2.stride(1), out.stride(0), out.stride(1),
        G=H // k2.shape[1], D=D, BLOCK_M=cfg["BLOCK_M"], BLOCK_N=cfg.get("GL_BLOCK_N", 32), DK=cfg.get("DK", 64),
        Q_SMEM=cfg.get("Q_SMEM", D > 128), KW=cfg.get("KW", 2), NCH=cfg.get("NCH", 1), NUM_WARPS=nw,
        num_warps=nw), out


from .gluon_names import with_old_names   # here at the end, so the kernels above keep their lines
cp = with_old_names(cp)

# SPDX-License-Identifier: Apache-2.0
