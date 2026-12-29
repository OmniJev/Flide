"""Gated DeltaNet over a flat token stream with a fixed launch grid, for CUDA graphs that take any mix of requests.

The stream holds sequences in slots: prefix slots first, then branch slots (each branch starts from the final state
of its request's prefix). Lengths, chunk lists and state indices are device tensors filled before each replay; slots
past the real ones have length zero. The per-chunk kernels run over a fixed-length chunk list whose entries past the
real chunks point at an empty slot; a graph sizes the list for its worst round (many short sequences), so a long
sequence fills under half of it and those entries must cost nothing. fla's fused kkt + solve kernel returns on them.
The recurrence over chunks and the outputs run here in one kernel, once per level of prefix slots and once for the
branch slots (reading their initial state through an index); it skips empty slots and takes the initial state by
index. It is derived from flash-linear-attention's chunk_gated_delta_rule_fwd_kernel_h_blockdim64 and
chunk_fwd_kernel_o, MIT licence, Songlin Yang, Yu Zhang, Zhiyuan Li. On Hopper one or two slots of LONG_SLOT tokens or
more run in kernels/gdn_sm90.py (Gluon, warp-specialized) instead, with the same bits.

The short causal convolution reads each token's three predecessors through an index (the last prefix tokens for the
first tokens of a branch, nothing before a sequence's start), so no convolution state is kept either.

Prefixes can run in levels (sessions: up to a save point, then the rest): slots of level 1 start from zero or from a
saved state (by index), slots of each later level and the branches from a final state of an earlier level (by index);
every level's final states stay available for saving.
"""
from __future__ import annotations

import torch
import triton
import triton.language as tl

RCP_LN2 = 1.4426950408889634


def _blackwell() -> bool:
    return gpu.blackwell()


def solve(k, g, beta, cu, chunks, HV: int, chunk_size: int = 64):
    """(I + A)^-1 of every chunk in the list, A the strictly lower, gated and beta-weighted part of K K^T, as
    [1, T, HV, 64] in k's dtype (fla's fused kkt + solve kernel, which returns on padding entries)."""
    from .fla.ops.gated_delta_rule.chunk_fwd import chunk_gated_delta_rule_fwd_kkt_solve_kernel

    if chunk_size != 64:
        raise ValueError(f"chunk size {chunk_size}: the fused solve takes 64")
    _, T, H, K = k.shape
    A = torch.zeros(1, T, HV, chunk_size, device=k.device, dtype=k.dtype)
    chunk_gated_delta_rule_fwd_kkt_solve_kernel[(chunks.shape[0], HV)](
        k=k, g=g, beta=beta, A=A, cu_seqlens=cu, chunk_indices=chunks, T=T, H=H, HV=HV, K=K, BT=chunk_size, BC=16)
    return A


def _config_o(HV: int) -> dict:
    """The fused recurrence's launch configuration, fixed (an autotuner sees one round, usually a single sequence at
    capture, while the choice matters most for rounds of several: up to 2x on H100). Swept over single long sequences
    and rounds of 4 long or 16 short requests: 64-wide value blocks, 4 warps, 2 stages are
    within 4% of the best everywhere at 32 and 48 value heads; at 16 the 32-wide block costs single sequences less.
    Blackwell runs 2 warps (`_configs`), where a 64-wide block spills."""
    from .fla.utils import check_shared_mem

    if _blackwell():
        return dict(BV=32, num_warps=2, num_stages=2)
    wide = HV >= 32 and check_shared_mem("ada")
    return dict(BV=64 if wide else 32, num_warps=4, num_stages=2 if check_shared_mem("ampere") else 1)


@triton.jit
def _slot_x(q, k, v, A, beta, g, o, h0, h0_idx, ht, cu, i_n, i_h, i_v, scale, H: tl.constexpr, HV: tl.constexpr,
            K: tl.constexpr, V: tl.constexpr, BT: tl.constexpr, BV: tl.constexpr, USE_H0: tl.constexpr,
            STORE_HT: tl.constexpr, H0_SK: tl.constexpr, H0_SV: tl.constexpr, TAKEN, HS, VN, COFF,
            SPLIT: tl.constexpr):
    """The recurrence over one slot's chunks and its outputs, with the corrected values made from the chunk's solved
    matrix: v_new = (I + A)^-1 diag(beta) (v - exp(g) (k S)), so no w, u kernel and none of its two [T, HV, 128]
    outputs. k S is formed in float32 and decayed after the product; beta (v - exp(g) k S) is formed in float32 and
    goes into the product with the solved matrix (as stored, 16 bits) as two 16-bit halves, high and low, so neither
    the difference nor the matrix times beta is rounded first: nearer float32 than fla's w, u path, with the same two
    products per chunk. H0_SK, H0_SV: the strides of a key and a value in a row of h0. Slots marked in TAKEN (when
    given) are left alone: kernels/gdn_sm90.py ran them. SPLIT: no outputs here; the state at the start of each chunk
    goes to HS (row COFF[slot] + chunk) and the corrected values to VN, for `_chunk_o`."""
    bos, eos = tl.load(cu + i_n).to(tl.int32), tl.load(cu + i_n + 1).to(tl.int32)
    T = eos - bos
    if TAKEN is not None:
        T = tl.where(tl.load(TAKEN + i_n) != 0, 0, T)
    if T > 0:
        NT = tl.cdiv(T, BT)
        b_h1 = tl.zeros([64, BV], dtype=tl.float32)
        if K > 64:
            b_h2 = tl.zeros([64, BV], dtype=tl.float32)
        pv = v + (bos * HV + i_h).to(tl.int64) * V
        pk = k + (bos * H + i_h // (HV // H)).to(tl.int64) * K
        pq = q + (bos * H + i_h // (HV // H)).to(tl.int64) * K
        pa = A + (bos * HV + i_h).to(tl.int64) * BT
        pb = beta + (bos * HV + i_h).to(tl.int64)
        po = o + (bos * HV + i_h).to(tl.int64) * V

        o_v = i_v * BV + tl.arange(0, BV)
        m_v = o_v < V
        o_k1 = tl.arange(0, 64)
        m_k1 = o_k1 < K
        o_k2 = 64 + o_k1
        m_k2 = o_k2 < K
        o_c = tl.arange(0, BT)
        if USE_H0:
            src = tl.load(h0_idx + i_n).to(tl.int64)
            p0 = h0 + (src * HV + i_h) * K * V
            b_h1 += tl.load(p0 + o_k1[:, None] * H0_SK + o_v[None, :] * H0_SV, mask=m_k1[:, None] & m_v[None, :],
                            other=0.0).to(tl.float32)
            if K > 64:
                b_h2 += tl.load(p0 + o_k2[:, None] * H0_SK + o_v[None, :] * H0_SV, mask=m_k2[:, None] & m_v[None, :],
                                other=0.0).to(tl.float32)

        for i_t in range(NT):
            o_t = i_t * BT + o_c
            r_t = o_t.to(tl.int64)   # row offsets within a segment past 2**31 elements
            m_t = o_t < T
            last_idx = min((i_t + 1) * BT, T) - 1
            b_g_last = tl.load(g + (bos * HV + last_idx * HV + i_h).to(tl.int64)).to(tl.float32)
            b_g = tl.load(g + (bos * HV + i_h).to(tl.int64) + o_t * HV, mask=m_t, other=0.0).to(tl.float32)
            e_g = tl.math.exp2(b_g)

            s_h1 = b_h1.to(pq.dtype.element_ty)
            b_k1 = tl.load(pk + r_t[:, None] * (H * K) + o_k1[None, :], mask=m_t[:, None] & m_k1[None, :], other=0.0)
            b_s = tl.dot(b_k1, s_h1)
            if SPLIT:
                ph = HS + ((tl.load(COFF + i_n).to(tl.int64) + i_t) * HV + i_h) * K * V
                tl.store(ph + o_k1[:, None] * V + o_v[None, :], s_h1, mask=m_k1[:, None] & m_v[None, :])
            else:
                b_q = tl.load(pq + r_t[:, None] * (H * K) + o_k1[None, :], mask=m_t[:, None] & m_k1[None, :], other=0.0)
                b_o = tl.dot(b_q, s_h1)
                b_A = tl.dot(b_q, tl.trans(b_k1))
            if K > 64:
                s_h2 = b_h2.to(pq.dtype.element_ty)
                b_k2 = tl.load(pk + r_t[:, None] * (H * K) + o_k2[None, :], mask=m_t[:, None] & m_k2[None, :],
                               other=0.0)
                b_s += tl.dot(b_k2, s_h2)
                if SPLIT:
                    tl.store(ph + o_k2[:, None] * V + o_v[None, :], s_h2, mask=m_k2[:, None] & m_v[None, :])
                else:
                    b_q = tl.load(pq + r_t[:, None] * (H * K) + o_k2[None, :], mask=m_t[:, None] & m_k2[None, :],
                                  other=0.0)
                    b_o += tl.dot(b_q, s_h2)
                    b_A += tl.dot(b_q, tl.trans(b_k2))
            b_s = b_s * e_g[:, None]
            b_x = tl.load(pv + r_t[:, None] * (HV * V) + o_v[None, :], mask=m_t[:, None] & m_v[None, :], other=0.0)
            b_b = tl.load(pb + o_t * HV, mask=m_t, other=0.0).to(tl.float32)
            b_T = tl.load(pa + r_t[:, None] * (HV * BT) + o_c[None, :], mask=m_t[:, None], other=0.0)
            b_d = (b_x.to(tl.float32) - b_s) * b_b[:, None]
            d_hi = b_d.to(pq.dtype.element_ty)
            d_lo = (b_d - d_hi.to(tl.float32)).to(pq.dtype.element_ty)
            b_v = tl.dot(b_T, d_hi) + tl.dot(b_T, d_lo)

            b_vs = b_v.to(pq.dtype.element_ty)
            if SPLIT:
                tl.store(VN + (bos * HV + i_h).to(tl.int64) * V + r_t[:, None] * (HV * V) + o_v[None, :], b_vs,
                         mask=m_t[:, None] & m_v[None, :])
            else:
                b_o = b_o * e_g[:, None]
                b_A = b_A * tl.math.exp2(b_g[:, None] - b_g[None, :])
                b_A = tl.where((o_t[:, None] >= o_t[None, :]) & (m_t[:, None] & m_t), b_A, 0)
                b_o = b_o * scale + tl.dot(b_A.to(b_vs.dtype), b_vs) * scale
                tl.store(po + r_t[:, None] * (HV * V) + o_v[None, :], b_o.to(po.dtype.element_ty),
                         mask=m_t[:, None] & m_v[None, :])

            b_v = b_v * tl.where(m_t, tl.math.exp2(b_g_last - b_g), 0)[:, None]
            b_g_last = tl.math.exp2(b_g_last)
            b_h1 *= b_g_last
            if K > 64:
                b_h2 *= b_g_last
            b_v = b_v.to(pk.dtype.element_ty)
            b_h1 += tl.dot(tl.trans(b_k1), b_v)
            if K > 64:
                b_h2 += tl.dot(tl.trans(b_k2), b_v)

        if STORE_HT:
            pt = ht + (i_n.to(tl.int64) * HV + i_h) * K * V
            tl.store(pt + o_k1[:, None] * V + o_v[None, :], b_h1.to(ht.dtype.element_ty),
                     mask=m_k1[:, None] & m_v[None, :])
            if K > 64:
                tl.store(pt + o_k2[:, None] * V + o_v[None, :], b_h2.to(ht.dtype.element_ty),
                         mask=m_k2[:, None] & m_v[None, :])


@triton.jit(do_not_specialize=["T", "h0_idx", "cu", "COFF"])   # a level starts at any slot (`flat`), so these follow it
def _fwd_xo(q, k, v, A, beta, g, o, h0, h0_idx, ht, cu, scale, T, H: tl.constexpr, HV: tl.constexpr,
            K: tl.constexpr, V: tl.constexpr, BT: tl.constexpr, BV: tl.constexpr, USE_H0: tl.constexpr,
            STORE_HT: tl.constexpr, H0_SK: tl.constexpr, H0_SV: tl.constexpr, TAKEN, HS, VN, COFF,
            SPLIT: tl.constexpr):
    i_v, i_nh = tl.program_id(0), tl.program_id(1)
    _slot_x(q, k, v, A, beta, g, o, h0, h0_idx, ht, cu, i_nh // HV, i_nh % HV, i_v, scale, H, HV, K, V, BT, BV,
            USE_H0, STORE_HT, H0_SK, H0_SV, TAKEN, HS, VN, COFF, SPLIT)


@triton.jit(do_not_specialize=["cu", "chunks", "COFF"])   # the chunk list sits after the round's slot fields
def _chunk_o(q, k, g, o, HS, VN, cu, chunks, COFF, scale, H: tl.constexpr, HV: tl.constexpr, K: tl.constexpr,
             V: tl.constexpr, BT: tl.constexpr, BV: tl.constexpr):
    """The outputs of one chunk of the list from the state at its start (HS) and its corrected values (VN), which
    `_slot_x` left under SPLIT: the same products in the same order as its fused outputs, run over every chunk at
    once instead of one slot's chunks in turn."""
    i_v, i_c, i_h = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    i_n = tl.load(chunks + i_c * 2).to(tl.int32)
    i_t = tl.load(chunks + i_c * 2 + 1).to(tl.int32)
    bos, eos = tl.load(cu + i_n).to(tl.int32), tl.load(cu + i_n + 1).to(tl.int32)
    T = eos - bos
    if i_t * BT < T:
        pk = k + (bos * H + i_h // (HV // H)).to(tl.int64) * K
        pq = q + (bos * H + i_h // (HV // H)).to(tl.int64) * K
        po = o + (bos * HV + i_h).to(tl.int64) * V
        pvn = VN + (bos * HV + i_h).to(tl.int64) * V
        ph = HS + ((tl.load(COFF + i_n).to(tl.int64) + i_t) * HV + i_h) * K * V
        o_v = i_v * BV + tl.arange(0, BV)
        m_v = o_v < V
        o_k1 = tl.arange(0, 64)
        m_k1 = o_k1 < K
        o_k2 = 64 + o_k1
        m_k2 = o_k2 < K
        o_t = i_t * BT + tl.arange(0, BT)
        r_t = o_t.to(tl.int64)
        m_t = o_t < T
        b_g = tl.load(g + (bos * HV + i_h).to(tl.int64) + o_t * HV, mask=m_t, other=0.0).to(tl.float32)
        e_g = tl.math.exp2(b_g)
        s_h1 = tl.load(ph + o_k1[:, None] * V + o_v[None, :], mask=m_k1[:, None] & m_v[None, :], other=0.0)
        b_k1 = tl.load(pk + r_t[:, None] * (H * K) + o_k1[None, :], mask=m_t[:, None] & m_k1[None, :], other=0.0)
        b_q = tl.load(pq + r_t[:, None] * (H * K) + o_k1[None, :], mask=m_t[:, None] & m_k1[None, :], other=0.0)
        b_o = tl.dot(b_q, s_h1)
        b_A = tl.dot(b_q, tl.trans(b_k1))
        if K > 64:
            s_h2 = tl.load(ph + o_k2[:, None] * V + o_v[None, :], mask=m_k2[:, None] & m_v[None, :], other=0.0)
            b_k2 = tl.load(pk + r_t[:, None] * (H * K) + o_k2[None, :], mask=m_t[:, None] & m_k2[None, :], other=0.0)
            b_q = tl.load(pq + r_t[:, None] * (H * K) + o_k2[None, :], mask=m_t[:, None] & m_k2[None, :], other=0.0)
            b_o += tl.dot(b_q, s_h2)
            b_A += tl.dot(b_q, tl.trans(b_k2))
        b_vs = tl.load(pvn + r_t[:, None] * (HV * V) + o_v[None, :], mask=m_t[:, None] & m_v[None, :], other=0.0)
        b_o = b_o * e_g[:, None]
        b_A = b_A * tl.math.exp2(b_g[:, None] - b_g[None, :])
        b_A = tl.where((o_t[:, None] >= o_t[None, :]) & (m_t[:, None] & m_t), b_A, 0)
        b_o = b_o * scale + tl.dot(b_A.to(b_vs.dtype), b_vs) * scale
        tl.store(po + r_t[:, None] * (HV * V) + o_v[None, :], b_o.to(po.dtype.element_ty),
                 mask=m_t[:, None] & m_v[None, :])


def fwd_xo(q, k, v, A, beta, g, o, cu, scale: float, h0=None, h0_idx=None, ht=None, chunk_size: int = 64,
           taken=None, split=None, cfg=None) -> None:
    """Outputs o and final states ht of the slots cu[:-1] (but those marked in `taken`, when given) from the solved
    matrices of `solve` and the values themselves (`_slot_x`); a slot starts from h0[h0_idx[slot]] when h0 is given,
    else from zero. `split` (HS, VN, COFF of these slots): the final states only, with what `chunk_o` needs for the
    outputs."""
    _, T, H, K = k.shape
    HV, V = v.shape[2], v.shape[3]
    if K > 128:
        raise ValueError(f"key head dim {K} > 128")
    N = cu.shape[0] - 1
    cfg = cfg or _config_o(HV)
    hs, vn, coff = split or (None, None, None)
    _fwd_xo[(triton.cdiv(V, cfg["BV"]), N * HV)](
        q, k, v, A, beta, g, o, h0, h0_idx, ht, cu, scale, T, H=H, HV=HV, K=K, V=V, BT=chunk_size, TAKEN=taken,
        USE_H0=h0 is not None, STORE_HT=ht is not None, H0_SK=V, H0_SV=1, HS=hs, VN=vn, COFF=coff,
        SPLIT=split is not None, **cfg, **gpu.SAME_BITS)


@triton.jit
def _conv(X, X2, W, SRC, Q, Kt, Vt, T, sx, eps, KD: tl.constexpr, VD: tl.constexpr, BLOCK_T: tl.constexpr,
          BLOCK_C: tl.constexpr, SAVED: tl.constexpr, NORM: tl.constexpr):
    pid_t, pid_c = tl.program_id(0), tl.program_id(1)
    t = pid_t * BLOCK_T + tl.arange(0, BLOCK_T)
    c0 = pid_c * BLOCK_C
    c = c0 + tl.arange(0, BLOCK_C)
    mt = t < T
    t64 = t.to(tl.int64)   # row offsets past 2**31 elements on long streams
    C: tl.constexpr = 2 * KD + VD
    mc = c < C
    m = mt[:, None] & mc[None, :]
    acc = tl.load(X + t64[:, None] * sx + c[None, :], mask=m, other=0.0).to(tl.float32) * \
        tl.load(W + c * 4 + 3, mask=mc, other=0.0).to(tl.float32)[None, :]
    for j in tl.static_range(3):
        s = tl.load(SRC + j * T + t, mask=mt, other=-1)
        ok = (s >= 0) & (s < T) & mt
        xs = tl.load(X + s[:, None].to(tl.int64) * sx + c[None, :], mask=ok[:, None] & mc[None, :], other=0.0)
        if SAVED:   # predecessors before a resumed segment: rows of the saved convolution windows
            far = (s >= T) & mt
            xs += tl.load(X2 + (s - T)[:, None].to(tl.int64) * C + c[None, :], mask=far[:, None] & mc[None, :],
                          other=0.0)
        acc += xs.to(tl.float32) * tl.load(W + c * 4 + (2 - j), mask=mc, other=0.0).to(tl.float32)[None, :]
    y = acc * tl.sigmoid(acc)
    if NORM:   # queries and keys L2-normalized per head (one head per block of channels), as fla's l2norm_fwd does it
        if c0 < 2 * KD:
            yb = y.to(Q.dtype.element_ty).to(tl.float32)
            y = yb * (1 / tl.sqrt(tl.sum(yb * yb, 1) + eps))[:, None]
    if c0 < KD:
        tl.store(Q + t64[:, None] * KD + c[None, :], y.to(Q.dtype.element_ty), mask=m)
    elif c0 < 2 * KD:
        tl.store(Kt + t64[:, None] * KD + (c[None, :] - KD), y.to(Kt.dtype.element_ty), mask=m)
    else:
        tl.store(Vt + t64[:, None] * VD + (c[None, :] - 2 * KD), y.to(Vt.dtype.element_ty), mask=m)


def conv(x, weight, src, kd: int, vd: int, saved=None, l2norm_heads: int = 0):
    """Causal depthwise convolution (width 4) and SiLU over a flat stream. x [T, >= 2*kd + vd] (row stride free),
    weight [2*kd + vd, 4], src [3, T] int32: stream index of each token's predecessor 1, 2 and 3 back (-1: none;
    T + r: row r of `saved` [rows, 2*kd + vd], contiguous). Returns q [T, kd], k [T, kd], v [T, vd], each contiguous;
    with `l2norm_heads` (the key head size, which must be the 128-channel block), q and k L2-normalized per head."""
    T = x.shape[0]
    q = torch.empty(T, kd, device=x.device, dtype=x.dtype)
    k = torch.empty(T, kd, device=x.device, dtype=x.dtype)
    v = torch.empty(T, vd, device=x.device, dtype=x.dtype)
    BLOCK_C = (kd | vd | 128) & -(kd | vd | 128)   # a block's channels, inside one of q, k, v: 128, fewer if narrow
    if BLOCK_C < 16:
        raise ValueError(f"key / value widths {kd} / {vd} must be multiples of 16")
    BLOCK_T = 32
    grid = (triton.cdiv(T, BLOCK_T), (2 * kd + vd) // BLOCK_C)
    if l2norm_heads and l2norm_heads != BLOCK_C:
        raise ValueError(f"fused L2 norm needs key heads of {BLOCK_C} channels, not {l2norm_heads}")
    _conv[grid](x, x if saved is None else saved, weight, src, q, k, v, T, x.stride(0), 1e-6, KD=kd, VD=vd,
                BLOCK_T=BLOCK_T, BLOCK_C=BLOCK_C, SAVED=saved is not None, NORM=bool(l2norm_heads), num_warps=4)
    return q, k, v


@triton.jit
def _gates(P, BETA, A, T, sp, NV: tl.constexpr, BLOCK_H: tl.constexpr, BLOCK_T: tl.constexpr):
    t = tl.program_id(0) * BLOCK_T + tl.arange(0, BLOCK_T)
    h = tl.arange(0, BLOCK_H)
    m = (t < T)[:, None] & (h < NV)[None, :]
    b = tl.load(P + t[:, None].to(tl.int64) * sp + h[None, :], mask=m, other=0.0).to(tl.float32)
    tl.store(BETA + t[:, None] * NV + h[None, :], 1.0 * tl.sigmoid(b), mask=m)
    a = tl.load(P + t[:, None].to(tl.int64) * sp + NV + h[None, :], mask=m, other=0.0)
    tl.store(A + t[:, None] * NV + h[None, :], a, mask=m)


import functools  # noqa: E402
import os  # noqa: E402

from . import gpu   # below the kernels: Triton keys a compiled kernel by the line it starts on

LONG_SLOT = 1024   # tokens: on Hopper, slots this long run in kernels/gdn_sm90.py (the same bits)
GRID_Y = 65535   # CUDA's limit on a launch grid's second dimension
# Where the fused recurrence, whose programs each walk a slot's chunks in turn, leaves part of the card idle, a round
# takes the split path (the states first, then every chunk's outputs at once, the same bits), each card by its own
# timings of rounds laid out as a flat graph lays them out (slots and chunk list padded to the graph's fixed sizes, the
# rest of the stream one padding slot), so by the stream's length T, all a graph knows of the rounds it will replay:
# Turing (Tesla T4) from TURING_SPLIT_T tokens, with eight warps a block (TURING_O); sm_86 from SM86_SPLIT_T tokens at
# its own launch configuration, by value heads (the first entry whose heads are at most the round's); both while the
# chunk states it keeps take a SPLIT_SHARE-th of the card's memory at most (they come from the graphs' memory pool,
# which the session cache is sized after).
TURING_SPLIT_T = 512
TURING_O = dict(BV=32, num_warps=8, num_stages=1)
SM86_SPLIT_T = ((32, 128), (16, 256))
SPLIT_SHARE = 32


@functools.lru_cache(maxsize=None)
def _gluon():
    """kernels/gdn_sm90.py, or None where Triton has no Gluon for Hopper or FLIDE_GDN=triton."""
    if os.environ.get("FLIDE_GDN", "") == "triton":
        return None
    try:
        from . import gdn_sm90
    except ImportError:
        return None
    return gdn_sm90


def gates(p, nv: int):
    """The beta logits and gate inputs of a Gated DeltaNet projection (the last 2 * nv columns of p) -> sigmoid(beta)
    float32 [1, T, nv] (as fla's fused_beta_sigmoid) and the gate input [1, T, nv] contiguous."""
    T = p.shape[0]
    tail = p[:, p.shape[1] - 2 * nv:]
    beta = torch.empty(1, T, nv, device=p.device, dtype=torch.float32)
    a = torch.empty(1, T, nv, device=p.device, dtype=p.dtype)
    if T:
        _gates[(triton.cdiv(T, 64),)](tail, beta, a, T, p.stride(0), NV=nv, BLOCK_H=triton.next_power_of_2(nv),
                                      BLOCK_T=64, num_warps=4)
    return a, beta


def split_rule(device, T: int, n: int, HV: int, K: int, V: int, size: int) -> tuple[bool, dict | None]:
    """Whether a round of a T-token stream with a chunk list of n entries takes the split path by this card's rule,
    and the launch configuration the split path runs at here (None: the card's own). `size`: bytes a value of the
    chunk states."""
    fits = n * HV * K * V * size <= gpu.memory(device) // SPLIT_SHARE
    if gpu.sm75(device):
        return fits and T >= TURING_SPLIT_T, TURING_O
    if gpu.sm86(device):
        return fits and T >= next((t for heads, t in SM86_SPLIT_T if HV >= heads), SM86_SPLIT_T[-1][1]), None
    return False, None


def flat(q, k, v, a, beta, A_log, dt_bias, cu, chunks, levels, h0_idx, resume=None, resume_idx=None,
         chunk_size: int = 64, split: bool = False):
    """Gated DeltaNet over a flat stream: (output [1, T, HV, V], final states [sum(levels), HV, K, V] float32 of the
    prefix slots, level by level). q, k [1, T, H, K] L2-normalized per head; v [1, T, HV, V]; a [1, T, HV] the raw gate
    input, beta [1, T, HV] through its sigmoid (`conv(..., l2norm_heads=...)`, `gates`); cu [S + 1] over all slots
    (the prefix levels' slots in order, then the branch slots); chunks [NT, 2] the stream's chunk list (slot, chunk),
    padded with chunks of an empty slot; h0_idx [S - levels[0]]: for every slot after level 1, the final state (row of
    the returned states) it starts from; level 1 starts from resume[resume_idx[i]] when given, else from zero.
    `split`: each slot's recurrence keeps the state at the start of every chunk, and the outputs of all chunks run
    after it in parallel (`chunk_o`, the same bits); quicker when a round is one or a few long sequences, whose
    recurrences alone would leave most of the GPU idle."""
    from .fla.ops.gated_delta_rule.gate import gdn_gate_chunk_cumsum   # (fla's utilities ask the GPU on import)

    _, T, HV, V = v.shape
    K = k.shape[-1]
    g = gdn_gate_chunk_cumsum(a, A_log, chunk_size, scale=RCP_LN2, dt_bias=dt_bias, cu_seqlens=cu, chunk_indices=chunks)
    A = solve(k, g, beta, cu, chunks, HV, chunk_size)
    o = torch.empty_like(v)
    ht = torch.empty(sum(levels), HV, K, V, device=k.device, dtype=torch.float32)
    P0 = levels[0]
    by_rule, cfg = split_rule(k.device, T, chunks.shape[0], HV, K, V, k.element_size()) if k.is_cuda else (False, None)
    split = split or by_rule
    cfg = cfg if split else None
    sm90 = None if split else _gluon()   # (a stream shorter than LONG_SLOT has no slot it would take)
    sm90 = sm90 if sm90 is not None and T >= LONG_SLOT and sm90.usable(q, k, v, A, chunk_size) else None
    if split:   # per slot, the row of its first chunk among the chunk states
        nc = (cu[1:] - cu[:-1] + chunk_size - 1) // chunk_size
        coff = (torch.cumsum(nc, 0) - nc).to(torch.int32)
        hs = torch.empty(chunks.shape[0], HV, K, V, device=k.device, dtype=k.dtype)
        vn = torch.empty_like(v)

    def xo(c, h0, idx, last, at):   # long slots through the Gluon kernel on Hopper when it takes them, the rest _fwd_xo
        taken = None
        if sm90 is not None and c.shape[0] - 1 <= sm90.MAX_SLOTS:
            taken = torch.empty(c.shape[0] - 1, dtype=torch.int8, device=c.device)
            sm90.fwd_xo(q, k, v, A, beta, g, o, c, K ** -0.5, h0=h0, h0_idx=idx, ht=last, long=LONG_SLOT, taken=taken)
        # _fwd_xo has a program row per slot and head, so a round of more slots runs in parts; parts of a multiple of 16
        # slots keep every pointer as aligned as the whole, which Triton specializes on
        step = GRID_Y // HV // 16 * 16
        for s in range(0, max(c.shape[0] - 1, 1), step):
            part = [None if x is None else x[s: s + step] for x in (idx, last, taken)]
            fwd_xo(q, k, v, A, beta, g, o, c[s: s + step + 1], K ** -0.5, h0=h0, h0_idx=part[0], ht=part[1],
                   chunk_size=chunk_size, taken=part[2], split=(hs, vn, coff[at + s:]) if split else None, cfg=cfg)

    xo(cu[: P0 + 1], resume, resume_idx, ht[:P0], 0)
    at = P0
    for n in levels[1:]:
        xo(cu[at: at + n + 1], ht, h0_idx[at - P0: at - P0 + n], ht[at: at + n], at)
        at += n
    xo(cu[at:], ht, h0_idx[at - P0:], None, at)
    if split:
        chunk_o(q, k, g, o, hs, vn, cu, chunks, coff, K ** -0.5, chunk_size, cfg)
    return o, ht


def chunk_o(q, k, g, o, hs, vn, cu, chunks, coff, scale: float, chunk_size: int = 64, cfg=None) -> None:
    """Outputs o of every chunk in the list from the chunk states hs and corrected values vn of a split recurrence
    (`fwd_xo(..., split=...)`); chunks of empty slots are skipped."""
    _, _, H, K = k.shape
    HV, V = o.shape[2], o.shape[3]
    cfg = cfg or _config_o(HV)
    _chunk_o[(triton.cdiv(V, cfg["BV"]), chunks.shape[0], HV)](q, k, g, o, hs, vn, cu, chunks, coff, scale, H=H, HV=HV,
                                                              K=K, V=V, BT=chunk_size, **cfg, **gpu.SAME_BITS)

# SPDX-License-Identifier: Apache-2.0 AND MIT
