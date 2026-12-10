"""kernels/attention_gl.py for SM120 / SM121 with fewer registers at head dim 256: a block's copies take one scalar base pointer
per source (advanced block by block) plus int32 offsets inside the block, the same offsets for keys and values when
their strides agree, where attention_gl builds a full pointer per element from each tensor's base; and the value block
is read into registers right after the scores (V_EARLY). The arithmetic is attention_gl's in its order, so the outputs
are its bits. A value tensor that is a view of the projection's output (its rows strided unlike the keys') is copied
contiguous first, which costs far less than the second address set. RTX PRO 6000, 16 heads / 2 KV, d256: 16k causal
280 -> 323 TF/s; KnowLine-35B-A3B end to end at ~34k tokens x 140 questions 1.73 -> 1.66 s. DGX Spark, Qwen3.5-4B,
three ~30k-token requests x 140 questions: 19.63 -> 19.23 s.
"""
from __future__ import annotations

import torch
from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.experimental.gluon.language.nvidia.ampere import async_copy as cp

from triton.experimental.gluon.language.nvidia.ampere import mma_v2

from .attention_gl import _block, _pv_all


@gluon.jit
def _block_v_early(acc, m_i, l_i, q_smem, q_reg, k_smem, v_smem, qlo, qhi, start, hi, scale_log2,
                   MMA: gl.constexpr, LHS: gl.constexpr, RHS: gl.constexpr, BLOCK_M: gl.constexpr,
                   BLOCK_N: gl.constexpr, D: gl.constexpr, DK: gl.constexpr, Q_SMEM: gl.constexpr,
                   MASKED: gl.constexpr):
    """attention_gl._block (one output piece) with the value block read into registers right after the scores'
    products, so its shared-memory latency falls under the softmax; the same arithmetic in the same order."""
    s = gl.zeros([BLOCK_M, BLOCK_N], gl.float32, MMA)
    if Q_SMEM:
        for d0 in gl.static_range(0, D, DK):
            qa = q_smem.slice(d0, DK, dim=1).load(LHS)
            kb = k_smem.slice(d0, DK, dim=1).permute([1, 0]).load(RHS)
            s = mma_v2(qa, kb, s)
    else:
        s = mma_v2(q_reg, k_smem.permute([1, 0]).load(RHS), s)
    vb = v_smem.load(RHS)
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
    return (mma_v2(pa, vb, acc[0] * alpha[:, None]),), m_new, l_i


@gluon.jit
def _step(acc, m_i, l_i, q_smem, q_reg, k_smem, v_smem, qlo, qhi, start, hi, scale_log2, MMA: gl.constexpr,
          LHS: gl.constexpr, RHS: gl.constexpr, BLOCK_M: gl.constexpr, BLOCK_N: gl.constexpr, D: gl.constexpr,
          DK: gl.constexpr, Q_SMEM: gl.constexpr, MASKED: gl.constexpr, NCH: gl.constexpr, V_EARLY: gl.constexpr):
    if V_EARLY and NCH == 1:
        return _block_v_early(acc, m_i, l_i, q_smem, q_reg, k_smem, v_smem, qlo, qhi, start, hi, scale_log2, MMA,
                              LHS, RHS, BLOCK_M, BLOCK_N, D, DK, Q_SMEM, MASKED)
    else:
        return _block(acc, m_i, l_i, q_smem, q_reg, k_smem, v_smem, qlo, qhi, start, hi, scale_log2, MMA, LHS, RHS,
                      BLOCK_M, BLOCK_N, D, DK, Q_SMEM, MASKED, NCH)


@gluon.jit
def _source(acc, m_i, l_i, q_smem, q_reg, k_bufs, v_bufs, K, V, lo, hi, hk, sk_t, sk_h, sv_t, sv_h, qlo, qhi,
            scale_log2, MMA: gl.constexpr, LHS: gl.constexpr, RHS: gl.constexpr, LOAD: gl.constexpr,
            BLOCK_M: gl.constexpr, BLOCK_N: gl.constexpr, D: gl.constexpr, DK: gl.constexpr, Q_SMEM: gl.constexpr,
            MASKED: gl.constexpr, NCH: gl.constexpr, SAME_KV: gl.constexpr,
            V_EARLY: gl.constexpr):
    """Key blocks [lo, hi) of one source, each copied into shared memory one block ahead of its products."""
    rows = gl.arange(0, BLOCK_N, layout=gl.SliceLayout(1, LOAD))
    cols = gl.arange(0, D, layout=gl.SliceLayout(0, LOAD))
    ko = rows[:, None] * sk_t + cols[None, :]   # inside one block: small int32
    if SAME_KV:
        vo = ko
    else:
        vo = rows[:, None] * sv_t + cols[None, :]
    kb = K + hk.to(gl.int64) * sk_h + lo.to(gl.int64) * sk_t   # the block's first key, one scalar per source
    vb = V + hk.to(gl.int64) * sv_h + lo.to(gl.int64) * sv_t
    n = (hi - lo + BLOCK_N - 1) // BLOCK_N
    if n > 0:
        m = (lo + rows < hi)[:, None]
        cp.async_copy_global_to_shared(k_bufs.index(0), kb + ko, mask=m)
        cp.async_copy_global_to_shared(v_bufs.index(0), vb + vo, mask=m)
        cp.commit_group()
    for i in range(n):
        start = lo + i * BLOCK_N
        if i + 1 < n:   # the next block on its way while this one is used
            kb += BLOCK_N * sk_t
            vb += BLOCK_N * sv_t
            m = (start + BLOCK_N + rows < hi)[:, None]
            nxt = (i + 1) % 2
            cp.async_copy_global_to_shared(k_bufs.index(nxt), kb + ko, mask=m)
            cp.async_copy_global_to_shared(v_bufs.index(nxt), vb + vo, mask=m)
            cp.commit_group()
            cp.wait_group(1)
        else:
            cp.wait_group(0)
        acc, m_i, l_i = _step(acc, m_i, l_i, q_smem, q_reg, k_bufs.index(i % 2), v_bufs.index(i % 2), qlo, qhi,
                               start, hi, scale_log2, MMA, LHS, RHS, BLOCK_M, BLOCK_N, D, DK, Q_SMEM,
                               MASKED, NCH, V_EARLY)
        gl.barrier()   # both buffers read before the next copy overwrites one
    return acc, m_i, l_i


@gluon.jit(do_not_specialize=["sqr_c"])   # qranges' row stride follows the round, as _attention_fwd's
def _attention_gl120(Q, K1, V1, K2, V2, O, R, QR, sqr_t, sqr_c, scale_log2,
                     sq_t, sq_h, sk1_t, sk1_h, sv1_t, sv1_h, sk2_t, sk2_h, sv2_t, sv2_h, so_t, so_h,
                     G: gl.constexpr, D: gl.constexpr, BLOCK_M: gl.constexpr, BLOCK_N: gl.constexpr,
                     DK: gl.constexpr, Q_SMEM: gl.constexpr, KW: gl.constexpr, NCH: gl.constexpr,
                     NUM_WARPS: gl.constexpr, SAME1: gl.constexpr, SAME2: gl.constexpr,
                     V_EARLY: gl.constexpr, WN: gl.constexpr):
    # WN warps side by side over the columns (WN 2 at d256: each half of the output 64 registers a thread)
    MMA: gl.constexpr = gl.NVMMADistributedLayout(version=[2, 0], warps_per_cta=[NUM_WARPS // WN, WN],
                                                  instr_shape=[16, 8])
    LHS: gl.constexpr = gl.DotOperandLayout(operand_index=0, parent=MMA, k_width=KW)
    RHS: gl.constexpr = gl.DotOperandLayout(operand_index=1, parent=MMA, k_width=KW)
    TPC: gl.constexpr = D // 8 if D // 8 < 32 else 32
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
            q_reg = gl.zeros([BLOCK_M, D], Q.dtype.element_ty, LHS)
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
        acc, m_i, l_i = _source(acc, m_i, l_i, q_smem, q_reg, k_bufs, v_bufs, K1, V1, lo1, f01, hk, sk1_t, sk1_h,
                                sv1_t, sv1_h, qlo1, qhi1, scale_log2, MMA, LHS, RHS, LOAD, BLOCK_M, BLOCK_N, D, DK,
                                Q_SMEM, True, NCH, SAME1, V_EARLY)
        acc, m_i, l_i = _source(acc, m_i, l_i, q_smem, q_reg, k_bufs, v_bufs, K1, V1, f01, f11, hk, sk1_t, sk1_h,
                                sv1_t, sv1_h, qlo1, qhi1, scale_log2, MMA, LHS, RHS, LOAD, BLOCK_M, BLOCK_N, D, DK,
                                Q_SMEM, False, NCH, SAME1, V_EARLY)
        acc, m_i, l_i = _source(acc, m_i, l_i, q_smem, q_reg, k_bufs, v_bufs, K1, V1, f11, hi1, hk, sk1_t, sk1_h,
                                sv1_t, sv1_h, qlo1, qhi1, scale_log2, MMA, LHS, RHS, LOAD, BLOCK_M, BLOCK_N, D, DK,
                                Q_SMEM, True, NCH, SAME1, V_EARLY)
        acc, m_i, l_i = _source(acc, m_i, l_i, q_smem, q_reg, k_bufs, v_bufs, K2, V2, lo2, f02, hk, sk2_t, sk2_h,
                                sv2_t, sv2_h, qlo2, qhi2, scale_log2, MMA, LHS, RHS, LOAD, BLOCK_M, BLOCK_N, D, DK,
                                Q_SMEM, True, NCH, SAME2, V_EARLY)
        acc, m_i, l_i = _source(acc, m_i, l_i, q_smem, q_reg, k_bufs, v_bufs, K2, V2, f02, f12, hk, sk2_t, sk2_h,
                                sv2_t, sv2_h, qlo2, qhi2, scale_log2, MMA, LHS, RHS, LOAD, BLOCK_M, BLOCK_N, D, DK,
                                Q_SMEM, False, NCH, SAME2, V_EARLY)
        acc, m_i, l_i = _source(acc, m_i, l_i, q_smem, q_reg, k_bufs, v_bufs, K2, V2, f12, hi2, hk, sk2_t, sk2_h,
                                sv2_t, sv2_h, qlo2, qhi2, scale_log2, MMA, LHS, RHS, LOAD, BLOCK_M, BLOCK_N, D, DK,
                                Q_SMEM, True, NCH, SAME2, V_EARLY)
        inv = gl.where(l_i > 0, l_i, 1.0)
        cols_o = gl.arange(0, D // NCH, layout=gl.SliceLayout(0, MMA))
        for c in gl.static_range(NCH):
            out = acc[c] / inv[:, None]
            gl.store(O + offs_m[:, None] * so_t + h * so_h + c * (D // NCH) + cols_o[None, :],
                     out.to(O.dtype.element_ty), mask=mq[:, None])


def attention(q, k1, v1, k2, v2, ranges, qranges, scale: float, cfg: dict, out=None):
    """attention_gl.attention, the same arguments and config keys; returns (the compiled kernel, out)."""
    Tq, H, D = q.shape
    if out is None:
        out = torch.empty(Tq, H, D, device=q.device, dtype=q.dtype)
    nw = cfg.get("GL_WARPS", 4)
    if k1.stride(0) != v1.stride(0):   # V a view of the projection's output: a contiguous copy keeps one address set
        one = v2.data_ptr() == v1.data_ptr() and v2.stride() == v1.stride() and v2.shape == v1.shape
        v1 = v1.contiguous()
        if one:
            v2 = v1
    if k2.stride(0) != v2.stride(0):
        v2 = v2.contiguous()
    same1 = k1.stride(0) == v1.stride(0)
    same2 = k2.stride(0) == v2.stride(0)
    return _attention_gl120[(H, ranges.shape[0])](
        q, k1, v1, k2, v2, out, ranges, qranges, qranges.stride(1), qranges.stride(0), scale * 1.4426950408889634,
        q.stride(0), q.stride(1), k1.stride(0), k1.stride(1), v1.stride(0), v1.stride(1),
        k2.stride(0), k2.stride(1), v2.stride(0), v2.stride(1), out.stride(0), out.stride(1),
        G=H // k2.shape[1], D=D, BLOCK_M=cfg["BLOCK_M"], BLOCK_N=cfg.get("GL_BLOCK_N", 32), DK=cfg.get("DK", 64),
        Q_SMEM=cfg.get("Q_SMEM", D > 128), KW=cfg.get("KW", 2), NCH=cfg.get("NCH", 1), NUM_WARPS=nw,
        SAME1=same1, SAME2=same2, V_EARLY=cfg.get("V_EARLY", True), WN=cfg.get("WN", 1),
        num_warps=nw), out


from .gluon_names import with_old_names   # here at the end, so the kernels above keep their lines
cp = with_old_names(cp)

# SPDX-License-Identifier: Apache-2.0
