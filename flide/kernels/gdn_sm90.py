"""kernels/gdn.py's recurrence over chunks and its outputs (`_fwd_xo`) in Gluon for Hopper (sm_90), with the same bits:
the same wgmma products (shapes, operands, k order, accumulators) and the same float32 steps between them, so only
the schedule changes.

Each block runs three partitions. Four loader warps copy every chunk's keys, queries, values, solved matrix, gates and
betas into a ring (zeros past the slot's end, as the Triton kernel loads them). One warpgroup runs the state's chain
(k S, the corrected values, the decayed state plus k^T v) and hands each chunk's starting state and corrected values to
a second warpgroup, which forms the chunk's outputs (q S, the masked q k^T times the values) while the chain moves on.
The blocks are persistent and walk the (slot, head, value block) items of the slots of at least `long` tokens, taken
only when those items fit in one wave of blocks (one long sequence, or two): the empty slots a CUDA graph carries cost
nothing, and the short slots, and rounds of many long ones, stay with the Triton kernel, whose two blocks per
multiprocessor then hide more latency (on an H200: 1.6x on one 3000-token slot, 0.67x on four).
"""
from __future__ import annotations

import torch
import triton
from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.experimental.gluon.language.nvidia.ampere import async_copy
from triton.experimental.gluon.language.nvidia.hopper import fence_async_shared, mbarrier, warpgroup_mma, \
    warpgroup_mma_wait

from . import gpu

CHUNK = 64
BT = gl.constexpr(CHUNK)
KH = gl.constexpr(64)   # the state's two 64-key halves, as the Triton kernel holds them


@gluon.jit
def _add(a, b):
    return a + b


@gluon.jit
def _slots(cu, N, LONG, NP: gl.constexpr, HV: gl.constexpr, NVB: gl.constexpr):
    """The slots this kernel takes, over NP lanes: (lane, taken, rank among the taken, start, length, count). It takes
    the slots of at least LONG tokens when their items fit in one wave of blocks, else none."""
    vec: gl.constexpr = gl.BlockedLayout([1], [32], [gl.num_warps()], [0])
    j = gl.arange(0, NP, layout=vec)
    lo = gl.load(cu + j, mask=j < N, other=0).to(gl.int32)
    L = gl.load(cu + j + 1, mask=j < N, other=0).to(gl.int32) - lo
    big = L >= LONG
    big = big & (gl.sum(big.to(gl.int32), axis=0) * (HV * NVB) <= gl.num_programs(0))
    rank = gl.associative_scan(big.to(gl.int32), 0, _add) - 1
    return j, big, rank, lo, L, gl.sum(big.to(gl.int32), axis=0)


@gluon.jit
def _item(item, j, big, rank, lo, L, HV: gl.constexpr, NVB: gl.constexpr):
    """Item -> (slot, head, value block, start, length): the item's rank-th taken slot."""
    sel = big & (rank == item // (HV * NVB))
    r = item % (HV * NVB)
    return (gl.sum(gl.where(sel, j, 0), axis=0), r // NVB, r % NVB, gl.sum(gl.where(sel, lo, 0), axis=0),
            gl.sum(gl.where(sel, L, 0), axis=0))


@gluon.jit
def _loader(q, k, v, A, beta, g, cu, N, LONG, k_s, q_s, x_s, t_s, g_s, b_s, ready, empty, H: gl.constexpr,
            HV: gl.constexpr, K: gl.constexpr, V: gl.constexpr, BV: gl.constexpr, NP: gl.constexpr,
            STAGES: gl.constexpr):
    blk: gl.constexpr = gl.BlockedLayout([1, 8], [4, 8], [gl.num_warps(), 1], [1, 0])
    vec: gl.constexpr = gl.BlockedLayout([1], [32], [gl.num_warps()], [0])
    rr = gl.arange(0, BT, layout=gl.SliceLayout(1, blk))
    ck = gl.arange(0, KH, layout=gl.SliceLayout(0, blk))
    cv = gl.arange(0, BV, layout=gl.SliceLayout(0, blk))
    r1 = gl.arange(0, BT, layout=vec)
    it = 0
    j, big, rank, lo, L, taken = _slots(cu, N, LONG, NP, HV, V // BV)
    for item in range(gl.program_id(0), taken * (HV * (V // BV)), gl.num_programs(0)):
        n, i_h, i_v, bos, T = _item(item, j, big, rank, lo, L, HV, V // BV)
        pk = k + (bos * H + i_h // (HV // H)).to(gl.int64) * K
        pq = q + (bos * H + i_h // (HV // H)).to(gl.int64) * K
        pv = v + (bos * HV + i_h).to(gl.int64) * V + i_v * BV
        pa = A + (bos * HV + i_h).to(gl.int64) * BT
        pg = g + (bos * HV + i_h).to(gl.int64)
        pb = beta + (bos * HV + i_h).to(gl.int64)
        for i in range(gl.cdiv(T, BT)):
            s = it % STAGES
            mbarrier.wait(empty.index(s), ((it // STAGES) & 1) ^ 1)
            o_t = i * BT + rr
            r_t = gl.expand_dims(o_t.to(gl.int64), 1)
            m = gl.expand_dims(o_t < T, 1)
            pr = r_t * (H * K) + gl.expand_dims(ck, 0)
            async_copy.async_copy_global_to_shared(k_s.index(2 * s), pk + pr, mask=m)
            async_copy.async_copy_global_to_shared(k_s.index(2 * s + 1), pk + pr + KH, mask=m)
            async_copy.async_copy_global_to_shared(q_s.index(2 * s), pq + pr, mask=m)
            async_copy.async_copy_global_to_shared(q_s.index(2 * s + 1), pq + pr + KH, mask=m)
            async_copy.async_copy_global_to_shared(x_s.index(s), pv + r_t * (HV * V) + gl.expand_dims(cv, 0), mask=m)
            async_copy.async_copy_global_to_shared(t_s.index(s), pa + r_t * (HV * BT) + gl.expand_dims(ck, 0), mask=m)
            o1 = i * BT + r1
            async_copy.async_copy_global_to_shared(g_s.index(s), pg + o1 * HV, mask=o1 < T)
            async_copy.async_copy_global_to_shared(b_s.index(s), pb + o1 * HV, mask=o1 < T)
            async_copy.mbarrier_arrive(ready.index(s), increment_count=False)
            it += 1


@gluon.jit
def _chain(h0, h0_idx, ht, cu, N, LONG, k_s, x_s, t_s, g_s, b_s, sh_s, d_s, vs_s, vb_s, ready, empty, sh_ready, sh_free,
           vs_ready, vs_free, HV: gl.constexpr, K: gl.constexpr, V: gl.constexpr, BV: gl.constexpr,
           USE_H0: gl.constexpr, STORE_HT: gl.constexpr, H0_SK: gl.constexpr, H0_SV: gl.constexpr,
           NP: gl.constexpr, STAGES: gl.constexpr):
    mma: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[gl.num_warps(), 1],
                                                  instr_shape=[16, BV, 16])
    rows: gl.constexpr = gl.SliceLayout(1, mma)
    o_c = gl.arange(0, BT, layout=rows)
    o_k = gl.arange(0, KH, layout=rows)
    zero = gl.zeros([BT, BV], gl.float32, mma)
    it = 0
    j, big, rank, lo, L, taken = _slots(cu, N, LONG, NP, HV, V // BV)
    for item in range(gl.program_id(0), taken * (HV * (V // BV)), gl.num_programs(0)):
        n, i_h, i_v, bos, T = _item(item, j, big, rank, lo, L, HV, V // BV)
        if T > 0:
            o_v = i_v * BV + gl.arange(0, BV, layout=gl.SliceLayout(0, mma))
            b_h1 = gl.zeros([KH, BV], gl.float32, mma)
            b_h2 = gl.zeros([KH, BV], gl.float32, mma)
            if USE_H0:
                p0 = h0 + (gl.load(h0_idx + n).to(gl.int64) * HV + i_h) * K * V
                b_h1 += gl.load(p0 + gl.expand_dims(o_k, 1) * H0_SK + gl.expand_dims(o_v, 0) * H0_SV).to(gl.float32)
                b_h2 += gl.load(p0 + gl.expand_dims(KH + o_k, 1) * H0_SK +
                                gl.expand_dims(o_v, 0) * H0_SV).to(gl.float32)
            for i in range(gl.cdiv(T, BT)):
                s = it % STAGES
                b = it % 2
                mbarrier.wait(ready.index(s), (it // STAGES) & 1)
                fence_async_shared()
                o_t = i * BT + o_c
                m_t = o_t < T
                b_g = g_s.index(s).load(rows)
                b_g_last = gl.sum(gl.where(o_c == gl.minimum((i + 1) * BT, T) - 1 - i * BT, b_g, 0.0), axis=0)
                e_g = gl.exp2(b_g)
                mbarrier.wait(sh_free.index(b), ((it // 2) & 1) ^ 1)
                sh_s.index(2 * b).store(b_h1.to(gl.bfloat16))
                sh_s.index(2 * b + 1).store(b_h2.to(gl.bfloat16))
                fence_async_shared()
                gl.barrier()
                mbarrier.arrive(sh_ready.index(b), count=1)
                k1 = k_s.index(2 * s)
                k2 = k_s.index(2 * s + 1)
                b_s1 = warpgroup_mma(k1, sh_s.index(2 * b), zero, is_async=True)
                b_s1 = warpgroup_mma_wait(num_outstanding=0, deps=(b_s1,))
                b_s1 = warpgroup_mma(k2, sh_s.index(2 * b + 1), b_s1, is_async=True)
                b_s1 = warpgroup_mma_wait(num_outstanding=0, deps=(b_s1,))
                b_s1 = b_s1 * gl.expand_dims(e_g, 1)
                b_x = x_s.index(s).load(mma)
                b_b = b_s.index(s).load(rows)
                b_d = (b_x.to(gl.float32) - b_s1) * gl.expand_dims(b_b, 1)
                d_hi = b_d.to(gl.bfloat16)
                d_lo = (b_d - d_hi.to(gl.float32)).to(gl.bfloat16)
                d_s.index(0).store(d_hi)
                d_s.index(1).store(d_lo)
                fence_async_shared()
                b_v = warpgroup_mma(t_s.index(s), d_s.index(0), zero, is_async=True)
                b_v = warpgroup_mma_wait(num_outstanding=0, deps=(b_v,))
                b_v = warpgroup_mma(t_s.index(s), d_s.index(1), b_v, is_async=True)
                b_v = warpgroup_mma_wait(num_outstanding=0, deps=(b_v,))
                mbarrier.wait(vs_free.index(b), ((it // 2) & 1) ^ 1)
                vs_s.index(b).store(b_v.to(gl.bfloat16))
                fence_async_shared()
                gl.barrier()
                mbarrier.arrive(vs_ready.index(b), count=1)
                b_v = b_v * gl.expand_dims(gl.where(m_t, gl.exp2(b_g_last - b_g), 0.0), 1)
                b_g_last = gl.exp2(b_g_last)
                b_h1 *= b_g_last
                b_h2 *= b_g_last
                vb_s.store(b_v.to(gl.bfloat16))
                fence_async_shared()
                b_h1 = warpgroup_mma(k1.permute((1, 0)), vb_s, b_h1, is_async=True)
                b_h1 = warpgroup_mma_wait(num_outstanding=0, deps=(b_h1,))
                b_h2 = warpgroup_mma(k2.permute((1, 0)), vb_s, b_h2, is_async=True)
                b_h2 = warpgroup_mma_wait(num_outstanding=0, deps=(b_h2,))
                mbarrier.arrive(empty.index(s), count=1)
                it += 1
            if STORE_HT:
                pt = ht + (n.to(gl.int64) * HV + i_h) * K * V + gl.expand_dims(o_v, 0)
                gl.store(pt + gl.expand_dims(o_k, 1) * V, b_h1.to(ht.dtype.element_ty))
                gl.store(pt + gl.expand_dims(KH + o_k, 1) * V, b_h2.to(ht.dtype.element_ty))


@gluon.jit
def _outputs(o, cu, N, LONG, scale, k_s, q_s, g_s, sh_s, vs_s, ready, empty, sh_ready, sh_free, vs_ready, vs_free,
             HV: gl.constexpr, V: gl.constexpr, BV: gl.constexpr, NP: gl.constexpr, STAGES: gl.constexpr):
    mma: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[gl.num_warps(), 1],
                                                  instr_shape=[16, BV, 16])
    mma_a: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[gl.num_warps(), 1],
                                                    instr_shape=[16, BT, 16])
    rows: gl.constexpr = gl.SliceLayout(1, mma)
    a_r: gl.constexpr = gl.SliceLayout(1, mma_a)
    a_c: gl.constexpr = gl.SliceLayout(0, mma_a)
    zero = gl.zeros([BT, BV], gl.float32, mma)
    zero_a = gl.zeros([BT, BT], gl.float32, mma_a)
    o_c = gl.arange(0, BT, layout=rows)
    o_r = gl.arange(0, BT, layout=a_r)
    o_q = gl.arange(0, BT, layout=a_c)
    cols = gl.arange(0, BV, layout=gl.SliceLayout(0, mma))
    it = 0
    j, big, rank, lo, L, taken = _slots(cu, N, LONG, NP, HV, V // BV)
    for item in range(gl.program_id(0), taken * (HV * (V // BV)), gl.num_programs(0)):
        n, i_h, i_v, bos, T = _item(item, j, big, rank, lo, L, HV, V // BV)
        po = o + (bos * HV + i_h).to(gl.int64) * V + i_v * BV + gl.expand_dims(cols, 0)
        for i in range(gl.cdiv(T, BT)):
            s = it % STAGES
            b = it % 2
            mbarrier.wait(ready.index(s), (it // STAGES) & 1)
            fence_async_shared()
            mbarrier.wait(sh_ready.index(b), (it // 2) & 1)
            q1 = q_s.index(2 * s)
            q2 = q_s.index(2 * s + 1)
            b_o = warpgroup_mma(q1, sh_s.index(2 * b), zero, is_async=True)
            b_A = warpgroup_mma(q1, k_s.index(2 * s).permute((1, 0)), zero_a, is_async=True)
            b_o = warpgroup_mma(q2, sh_s.index(2 * b + 1), b_o, is_async=True)
            b_A = warpgroup_mma(q2, k_s.index(2 * s + 1).permute((1, 0)), b_A, is_async=True)
            b_o, b_A = warpgroup_mma_wait(num_outstanding=0, deps=(b_o, b_A))
            mbarrier.arrive(sh_free.index(b), count=1)
            b_g = g_s.index(s).load(rows)
            g_r = g_s.index(s).load(a_r)
            g_q = g_s.index(s).load(a_c)
            mbarrier.arrive(empty.index(s), count=1)
            b_o = b_o * gl.expand_dims(gl.exp2(b_g), 1)
            b_A = b_A * gl.exp2(gl.expand_dims(g_r, 1) - gl.expand_dims(g_q, 0))
            t_r = i * BT + o_r
            t_q = i * BT + o_q
            keep = (gl.expand_dims(t_r, 1) >= gl.expand_dims(t_q, 0)) & \
                (gl.expand_dims(t_r < T, 1) & gl.expand_dims(t_q < T, 0))
            b_A = gl.where(keep, b_A, 0.0)
            a_op = gl.convert_layout(b_A.to(gl.bfloat16), gl.DotOperandLayout(operand_index=0, parent=mma, k_width=2))
            mbarrier.wait(vs_ready.index(b), (it // 2) & 1)
            fence_async_shared()
            b_u = warpgroup_mma(a_op, vs_s.index(b), zero, is_async=True)
            b_u = warpgroup_mma_wait(num_outstanding=0, deps=(b_u,))
            mbarrier.arrive(vs_free.index(b), count=1)
            b_o = b_o * scale + b_u * scale
            o_t = i * BT + o_c
            gl.store(po + gl.expand_dims(o_t.to(gl.int64) * (HV * V), 1), b_o.to(o.dtype.element_ty),
                     mask=gl.expand_dims(o_t < T, 1))
            it += 1


@gluon.jit(do_not_specialize=["N", "h0_idx", "cu"])   # the slots follow the round, and a level starts at any slot
def _fwd_xo_kernel(q, k, v, A, beta, g, o, h0, h0_idx, ht, cu, scale, N, LONG, TAKEN, H: gl.constexpr,
                   HV: gl.constexpr, K: gl.constexpr, V: gl.constexpr, BV: gl.constexpr, NP: gl.constexpr,
                   USE_H0: gl.constexpr, STORE_HT: gl.constexpr, H0_SK: gl.constexpr, H0_SV: gl.constexpr,
                   STAGES: gl.constexpr, LOADER_WARPS: gl.constexpr, MARK: gl.constexpr, REGS: gl.constexpr = 216):
    if MARK:   # which slots this launch takes, for the Triton kernel that runs the rest
        j, big, rank, lo, L, taken = _slots(cu, N, LONG, NP, HV, V // BV)
        if gl.program_id(0) == 0:
            gl.store(TAKEN + j, big.to(gl.int8), mask=j < N)
    dt: gl.constexpr = gl.bfloat16
    lay_k: gl.constexpr = gl.NVMMASharedLayout.get_default_for([BT, KH], dt)
    lay_v: gl.constexpr = gl.NVMMASharedLayout.get_default_for([BT, BV], dt)
    lay_g: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, order=[0])
    k_s = gl.allocate_shared_memory(dt, [2 * STAGES, BT, KH], lay_k)
    q_s = gl.allocate_shared_memory(dt, [2 * STAGES, BT, KH], lay_k)
    x_s = gl.allocate_shared_memory(dt, [STAGES, BT, BV], lay_v)
    t_s = gl.allocate_shared_memory(dt, [STAGES, BT, BT], lay_k)
    g_s = gl.allocate_shared_memory(gl.float32, [STAGES, BT], lay_g)
    b_s = gl.allocate_shared_memory(gl.float32, [STAGES, BT], lay_g)
    sh_s = gl.allocate_shared_memory(dt, [4, KH, BV], lay_v)
    d_s = gl.allocate_shared_memory(dt, [2, BT, BV], lay_v)
    vs_s = gl.allocate_shared_memory(dt, [2, BT, BV], lay_v)
    vb_s = gl.allocate_shared_memory(dt, [BT, BV], lay_v)
    ready = gl.allocate_shared_memory(gl.int64, [STAGES, 1], mbarrier.MBarrierLayout())
    empty = gl.allocate_shared_memory(gl.int64, [STAGES, 1], mbarrier.MBarrierLayout())
    sh_ready = gl.allocate_shared_memory(gl.int64, [2, 1], mbarrier.MBarrierLayout())
    sh_free = gl.allocate_shared_memory(gl.int64, [2, 1], mbarrier.MBarrierLayout())
    vs_ready = gl.allocate_shared_memory(gl.int64, [2, 1], mbarrier.MBarrierLayout())
    vs_free = gl.allocate_shared_memory(gl.int64, [2, 1], mbarrier.MBarrierLayout())
    for i in gl.static_range(STAGES):
        mbarrier.init(ready.index(i), count=32 * LOADER_WARPS)   # every copying thread, once its copies land
        mbarrier.init(empty.index(i), count=2)                   # both warpgroups
    for i in gl.static_range(2):
        mbarrier.init(sh_ready.index(i), count=1)
        mbarrier.init(sh_free.index(i), count=1)
        mbarrier.init(vs_ready.index(i), count=1)
        mbarrier.init(vs_free.index(i), count=1)
    gl.warp_specialize([
        (_chain, (h0, h0_idx, ht, cu, N, LONG, k_s, x_s, t_s, g_s, b_s, sh_s, d_s, vs_s, vb_s, ready, empty,
                  sh_ready, sh_free, vs_ready, vs_free, HV, K, V, BV, USE_H0, STORE_HT, H0_SK, H0_SV, NP, STAGES)),
        (_outputs, (o, cu, N, LONG, scale, k_s, q_s, g_s, sh_s, vs_s, ready, empty, sh_ready, sh_free, vs_ready,
                    vs_free, HV, V, BV, NP, STAGES)),
        (_loader, (q, k, v, A, beta, g, cu, N, LONG, k_s, q_s, x_s, t_s, g_s, b_s, ready, empty, H, HV, K, V, BV, NP,
                   STAGES)),
    ], [4, LOADER_WARPS], worker_num_regs=[REGS, 40])
    for i in gl.static_range(STAGES):
        mbarrier.invalidate(ready.index(i))
        mbarrier.invalidate(empty.index(i))
    for i in gl.static_range(2):
        mbarrier.invalidate(sh_ready.index(i))
        mbarrier.invalidate(sh_free.index(i))
        mbarrier.invalidate(vs_ready.index(i))
        mbarrier.invalidate(vs_free.index(i))


def usable(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, A: torch.Tensor, chunk_size: int) -> bool:
    """Hopper, 16-bit bfloat16 heads of 128 keys, values in whole 64-wide blocks, contiguous [1, T, heads, dim], and
    one slot's items (value heads x 32-wide value blocks) within the card's SMs: `_slots` takes none otherwise."""
    return (q.is_cuda and gpu.sm90(q.device) and chunk_size == CHUNK and k.shape[-1] == 128
            and v.shape[-1] % 64 == 0 and v.shape[2] * (v.shape[3] // 32) <= gpu.sms(q.device)
            and all(t.dtype == torch.bfloat16 and t.is_contiguous() for t in (q, k, v, A)))


def fwd_xo(q, k, v, A, beta, g, o, cu, scale: float, h0=None, h0_idx=None, ht=None, long: int = 1, taken=None,
           bv: int = 32, stages: int = 2, loader_warps: int = 4) -> None:
    """kernels/gdn.py's `fwd_xo` over the slots of at least `long` tokens when they fit in one wave (`_slots`), the
    same outputs and final states bit for bit; `taken` [slots] int8, when given, marks the slots it ran."""
    _, T, H, K = k.shape
    HV, V = v.shape[2], v.shape[3]
    N = cu.shape[0] - 1
    _fwd_xo_kernel[(min(gpu.sms(q.device), N * HV * (V // bv)),)](
        q, k, v, A, beta, g, o, h0, h0_idx, ht, cu, scale, N, max(long, 1), taken, H=H, HV=HV, K=K, V=V, BV=bv,
        NP=lanes(N), USE_H0=h0 is not None, STORE_HT=ht is not None, H0_SK=V, H0_SV=1,
        STAGES=stages, LOADER_WARPS=loader_warps, MARK=taken is not None, num_warps=4)


def lanes(n: int) -> int:
    """The lanes `_slots` reads n slots over, a constant of the compiled kernel (a power of two from 32), so each
    power of two of a round's slots is a compiled form; the kernel bundle's warm-up runs them up to MAX_SLOTS
    (kcache.warm_counts), and kernels/gdn.py gives calls of more slots to `_fwd_xo` alone (the same bits)."""
    return max(triton.next_power_of_2(n), 32)


MAX_SLOTS = 4096


from .gluon_names import with_old_names   # here at the end, so the kernels above keep their lines
async_copy = with_old_names(async_copy)

# SPDX-License-Identifier: Apache-2.0
