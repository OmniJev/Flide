"""kernels/moe.py's two grouped products in Gluon for Hopper (sm_90: wgmma, TMA, warp specialization), with the same
bits: every row's sums run over the same 64-wide k steps in the same order, so only the schedule changes.

The gate/up product gathers each block's token rows itself (asynchronous copies by four loader warps) while TMA brings
the expert's gate and up tiles, multiplies on one consumer of two warpgroups (one for 64-row blocks) into two
accumulators, and writes the SwiGLU of kernels/pointwise.py straight from them, in the sorted (expert) order: no
gathered copy of the rows and no gate/up output in memory. The down product reads those rows and the expert's tiles
through TMA, two pipelines per block (a loader warp and a consumer warpgroup each), so one pipeline's epilogue (the
float32 rows scattered back to pair order, times the pair's weight) runs under the other's products. Both kernels are
persistent (a block per multiprocessor) and read the rows in use from the device, so they replay inside CUDA graphs.

On an H200 (Qwen4-35B-A3B's experts, 256 of 2048 x 512, top 8) the layer runs 1.09x at 3600 tokens and 1.10x at 8000
against the Triton products, bit for bit (build/ship/checks/diag_moe_gluon.py).
"""
from __future__ import annotations

import torch
import triton
from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.experimental.gluon.language.nvidia.ampere import async_copy
from triton.experimental.gluon.language.nvidia.hopper import (fence_async_shared, mbarrier, tma, warpgroup_mma,
                                                              warpgroup_mma_wait)
from triton.experimental.gluon.nvidia.hopper import TensorDescriptor

from . import gpu

K_STEP = 64   # the k step of kernels/moe.py's products
BK = gl.constexpr(K_STEP)


@gluon.jit
def _act_loader(X, sx, ROWS, n_pairs, topk, w_desc, a_bufs, g_bufs, u_bufs, ready, empty, BLK_E, USED, NT, NW, I, KD,
                STAGES: gl.constexpr):
    """Each tile's token rows by asynchronous copies (zeros for padding) and the expert's gate and up tiles by TMA,
    into a ring of stages."""
    BM: gl.constexpr = a_bufs.type.shape[1]
    BN: gl.constexpr = w_desc.block_type.shape[0]
    blk: gl.constexpr = gl.BlockedLayout([1, 8], [4, 8], [gl.num_warps(), 1], [1, 0])
    total = gl.load(USED) // BM * NT
    it = 0
    for t in range(gl.program_id(0), total, gl.num_programs(0)):
        pm = t // NT
        pn = t % NT
        e = gl.load(BLK_E + pm)
        pairs = gl.load(ROWS + pm * BM + gl.arange(0, BM, layout=gl.SliceLayout(1, blk)))
        src = X + gl.expand_dims((pairs // topk).to(gl.int64) * sx, 1) + \
            gl.expand_dims(gl.arange(0, BK, layout=gl.SliceLayout(0, blk)), 0)
        keep = gl.expand_dims(pairs < n_pairs, 1)
        for k0 in range(0, KD, BK):
            s = it % STAGES
            mbarrier.wait(empty.index(s), ((it // STAGES) & 1) ^ 1)
            mbarrier.expect(ready.index(s), 2 * w_desc.block_type.nbytes)
            tma.async_copy_global_to_shared(w_desc, [e * NW + pn * BN, k0], ready.index(s), g_bufs.index(s))
            tma.async_copy_global_to_shared(w_desc, [e * NW + I + pn * BN, k0], ready.index(s), u_bufs.index(s))
            async_copy.async_copy_global_to_shared(a_bufs.index(s), src + k0, mask=keep)
            async_copy.mbarrier_arrive(ready.index(s), increment_count=False)
            it += 1


@gluon.jit
def _act_consumer(a_bufs, g_bufs, u_bufs, ready, empty, C, USED, NT, I, KD, STAGES: gl.constexpr):
    BM: gl.constexpr = a_bufs.type.shape[1]
    BN: gl.constexpr = g_bufs.type.shape[1]
    mma: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[gl.num_warps(), 1],
                                                  instr_shape=[16, BN, 16])
    total = gl.load(USED) // BM * NT
    it = 0
    for t in range(gl.program_id(0), total, gl.num_programs(0)):
        pm = t // NT
        pn = t % NT
        ga = gl.zeros((BM, BN), gl.float32, mma)
        ua = gl.zeros((BM, BN), gl.float32, mma)
        for k0 in range(0, KD, BK):
            s = it % STAGES
            mbarrier.wait(ready.index(s), (it // STAGES) & 1)
            fence_async_shared()   # the rows came through the generic proxy, wgmma reads through the async one
            ga = warpgroup_mma(a_bufs.index(s), g_bufs.index(s).permute((1, 0)), ga, is_async=True)
            ua = warpgroup_mma(a_bufs.index(s), u_bufs.index(s).permute((1, 0)), ua, is_async=True)
            ga, ua = warpgroup_mma_wait(num_outstanding=2, deps=(ga, ua))
            if k0 > 0:   # the previous step's products are done: its stage goes back to the loader
                mbarrier.arrive(empty.index((it + STAGES - 1) % STAGES), count=1)
            it += 1
        ga, ua = warpgroup_mma_wait(num_outstanding=0, deps=(ga, ua))
        mbarrier.arrive(empty.index((it + STAGES - 1) % STAGES), count=1)
        g = ga.to(C.dtype.element_ty).to(gl.float32)   # rounded as the gate/up rows are stored, then the SwiGLU of
        u = ua.to(C.dtype.element_ty).to(gl.float32)   # kernels/pointwise.py
        r = pm * BM + gl.arange(0, BM, layout=gl.SliceLayout(1, mma))
        cols = pn * BN + gl.arange(0, BN, layout=gl.SliceLayout(0, mma))
        ptr = C + gl.expand_dims(r.to(gl.int64) * I, 1) + gl.expand_dims(cols, 0)
        gl.store(ptr, (g / (1.0 + gl.exp(-g)) * u).to(C.dtype.element_ty), mask=gl.expand_dims(cols < I, 0))


@gluon.jit
def _act_kernel(X, sx, ROWS, n_pairs, topk, w_desc, C, BLK_E, USED, NT, NW, I, KD, BM: gl.constexpr,
                STAGES: gl.constexpr, LOADER_WARPS: gl.constexpr):
    BN: gl.constexpr = w_desc.block_type.shape[0]
    dt: gl.constexpr = w_desc.dtype
    a = gl.allocate_shared_memory(dt, [STAGES, BM, BK], gl.NVMMASharedLayout.get_default_for([BM, BK], dt))
    g = gl.allocate_shared_memory(dt, [STAGES, BN, BK], w_desc.layout)
    u = gl.allocate_shared_memory(dt, [STAGES, BN, BK], w_desc.layout)
    ready = gl.allocate_shared_memory(gl.int64, [STAGES, 1], mbarrier.MBarrierLayout())
    empty = gl.allocate_shared_memory(gl.int64, [STAGES, 1], mbarrier.MBarrierLayout())
    for i in gl.static_range(STAGES):
        mbarrier.init(ready.index(i), count=1 + 32 * LOADER_WARPS)   # the TMA's expect, then every copying thread
        mbarrier.init(empty.index(i), count=1)
    gl.warp_specialize([
        (_act_consumer, (a, g, u, ready, empty, C, USED, NT, I, KD, STAGES)),
        (_act_loader, (X, sx, ROWS, n_pairs, topk, w_desc, a, g, u, ready, empty, BLK_E, USED, NT, NW, I, KD, STAGES)),
    ], [LOADER_WARPS])
    for i in gl.static_range(STAGES):
        mbarrier.invalidate(ready.index(i))
        mbarrier.invalidate(empty.index(i))


@gluon.jit
def _down_loader(a_desc, w_desc, a_bufs, w_bufs, ready, empty, BLK_E, USED, NT, NW, KD, c, STAGES: gl.constexpr):
    BM: gl.constexpr = a_desc.block_type.shape[0]
    BN: gl.constexpr = w_desc.block_type.shape[0]
    total = gl.load(USED) // BM * NT
    it = 0
    for t in range(gl.program_id(0) * 2 + c, total, gl.num_programs(0) * 2):
        pm = t // NT
        pn = t % NT
        e = gl.load(BLK_E + pm)
        for k0 in range(0, KD, BK):
            s = it % STAGES
            mbarrier.wait(empty.index(s), ((it // STAGES) & 1) ^ 1)
            mbarrier.expect(ready.index(s), a_desc.block_type.nbytes + w_desc.block_type.nbytes)
            tma.async_copy_global_to_shared(a_desc, [pm * BM, k0], ready.index(s), a_bufs.index(s))
            tma.async_copy_global_to_shared(w_desc, [e * NW + pn * BN, k0], ready.index(s), w_bufs.index(s))
            it += 1


@gluon.jit
def _down_consumer(a_bufs, w_bufs, ready, empty, C, WT, ROWS, USED, NT, N, KD, sc, n_pairs, c, STAGES: gl.constexpr):
    BM: gl.constexpr = a_bufs.type.shape[1]
    BN: gl.constexpr = w_bufs.type.shape[1]
    mma: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[gl.num_warps(), 1],
                                                  instr_shape=[16, BN, 16])
    total = gl.load(USED) // BM * NT
    it = 0
    for t in range(gl.program_id(0) * 2 + c, total, gl.num_programs(0) * 2):
        pm = t // NT
        pn = t % NT
        acc = gl.zeros((BM, BN), gl.float32, mma)
        for k0 in range(0, KD, BK):
            s = it % STAGES
            mbarrier.wait(ready.index(s), (it // STAGES) & 1)
            acc = warpgroup_mma(a_bufs.index(s), w_bufs.index(s).permute((1, 0)), acc, is_async=True)
            acc = warpgroup_mma_wait(num_outstanding=1, deps=(acc,))
            if k0 > 0:
                mbarrier.arrive(empty.index((it + STAGES - 1) % STAGES), count=1)
            it += 1
        acc = warpgroup_mma_wait(num_outstanding=0, deps=(acc,))
        mbarrier.arrive(empty.index((it + STAGES - 1) % STAGES), count=1)
        pairs = gl.load(ROWS + pm * BM + gl.arange(0, BM, layout=gl.SliceLayout(1, mma)))
        valid = pairs < n_pairs
        cols = pn * BN + gl.arange(0, BN, layout=gl.SliceLayout(0, mma))
        acc = acc * gl.expand_dims(gl.load(WT + pairs, mask=valid, other=0.0), 1)
        ptr = C + gl.expand_dims(pairs.to(gl.int64) * sc, 1) + gl.expand_dims(cols, 0)
        gl.store(ptr, acc.to(C.dtype.element_ty), mask=gl.expand_dims(valid, 1) & gl.expand_dims(cols < N, 0))


@gluon.jit
def _down_kernel(a_desc, w_desc, C, WT, ROWS, BLK_E, USED, NT, N, KD, sc, n_pairs, STAGES: gl.constexpr):
    BM: gl.constexpr = a_desc.block_type.shape[0]
    BN: gl.constexpr = w_desc.block_type.shape[0]
    dt: gl.constexpr = a_desc.dtype
    a0 = gl.allocate_shared_memory(dt, [STAGES, BM, BK], a_desc.layout)
    w0 = gl.allocate_shared_memory(dt, [STAGES, BN, BK], w_desc.layout)
    a1 = gl.allocate_shared_memory(dt, [STAGES, BM, BK], a_desc.layout)
    w1 = gl.allocate_shared_memory(dt, [STAGES, BN, BK], w_desc.layout)
    ready0 = gl.allocate_shared_memory(gl.int64, [STAGES, 1], mbarrier.MBarrierLayout())
    empty0 = gl.allocate_shared_memory(gl.int64, [STAGES, 1], mbarrier.MBarrierLayout())
    ready1 = gl.allocate_shared_memory(gl.int64, [STAGES, 1], mbarrier.MBarrierLayout())
    empty1 = gl.allocate_shared_memory(gl.int64, [STAGES, 1], mbarrier.MBarrierLayout())
    for i in gl.static_range(STAGES):
        mbarrier.init(ready0.index(i), count=1)
        mbarrier.init(empty0.index(i), count=1)
        mbarrier.init(ready1.index(i), count=1)
        mbarrier.init(empty1.index(i), count=1)
    gl.warp_specialize([
        (_down_consumer, (a0, w0, ready0, empty0, C, WT, ROWS, USED, NT, N, KD, sc, n_pairs, 0, STAGES)),
        (_down_consumer, (a1, w1, ready1, empty1, C, WT, ROWS, USED, NT, N, KD, sc, n_pairs, 1, STAGES)),
        (_down_loader, (a_desc, w_desc, a0, w0, ready0, empty0, BLK_E, USED, NT, N, KD, 0, STAGES)),
        (_down_loader, (a_desc, w_desc, a1, w1, ready1, empty1, BLK_E, USED, NT, N, KD, 1, STAGES)),
    ], [4, 1, 1])
    for i in gl.static_range(STAGES):
        mbarrier.invalidate(ready0.index(i))
        mbarrier.invalidate(empty0.index(i))
        mbarrier.invalidate(ready1.index(i))
        mbarrier.invalidate(empty1.index(i))


def _desc(t: torch.Tensor, block):
    return TensorDescriptor.from_tensor(t, block, gl.NVMMASharedLayout.get_default_for(block, gl.bfloat16))


def usable(x: torch.Tensor, w: torch.Tensor, pairs: int) -> bool:
    """Hopper, 16-bit bfloat16 operands with rows TMA can address and reduced dims in whole k steps (the token rows
    are copied a k step at a time without a column mask), and enough pairs that the persistent kernels pay (below
    that the Triton products are as fast or faster)."""
    return (x.is_cuda and gpu.sm90(x.device) and x.dtype == torch.bfloat16 and w.dtype == torch.bfloat16
            and w.is_contiguous() and x.stride(1) == 1 and (x.stride(0) * 2) % 16 == 0 and w.shape[2] % K_STEP == 0
            and pairs >= MIN_PAIRS)


MIN_PAIRS = 3584


def tile(pairs: int) -> int:
    """Block rows (what align pads each expert's group to): 64 up to 16384 pairs, 128 above."""
    return 64 if pairs <= 16384 else 128


def act(x: torch.Tensor, w: torch.Tensor, rows, blocks, used, topk: int, bm: int) -> torch.Tensor:
    """[rows.shape[0], I] in the sorted order: the SwiGLU of each row's token times its block's expert's gate and up
    halves (w [E, 2I, H])."""
    E, N2, KD = w.shape
    I = N2 // 2
    out = x.new_empty(rows.shape[0], I)
    bn = 128
    _act_kernel[(gpu.sms(x.device),)](x, x.stride(0), rows, x.shape[0] * topk, topk,
                                      _desc(w.view(E * N2, KD), [bn, K_STEP]), out, blocks, used, triton.cdiv(I, bn),
                                      N2, I, KD, BM=bm, STAGES=4, LOADER_WARPS=4, num_warps=8 if bm == 128 else 4)
    return out


def down(a: torch.Tensor, w: torch.Tensor, out: torch.Tensor, rows, blocks, used, weights: torch.Tensor,
         bm: int) -> torch.Tensor:
    """out[pair] = a[sorted row] (as `act` leaves it) times its block's expert's down weight (w [E, H, I]), times the
    pair's weight, in out's dtype (float32 for the sum over a token's experts)."""
    E, N, KD = w.shape
    bn = 128
    _down_kernel[(gpu.sms(a.device),)](_desc(a, [bm, K_STEP]), _desc(w.view(E * N, KD), [bn, K_STEP]), out, weights,
                                       rows, blocks, used, triton.cdiv(N, bn), N, KD, out.stride(0), out.shape[0],
                                       STAGES=3 if bm == 128 else 4)
    return out


from .gluon_names import with_old_names   # here at the end, so the kernels above keep their lines
async_copy = with_old_names(async_copy)
tma = with_old_names(tma)

# SPDX-License-Identifier: Apache-2.0
