"""The exact-range attention of kernels/attention.py for Hopper (sm_90) in Gluon, scheduled as FlashAttention 3 does:
a loader warp brings each query tile and every key and value block by TMA into rings of stages, and two consumer
warpgroups of 64 query rows each multiply with wgmma, the scores of the next key block running on the tensor cores
while the softmax of the current one runs beside them (the products of the previous block's values still in flight).
Blocks inside every query's range run through a loop without masks, the few at a range's edges one at a time beside
it. The two consumers can take turns at the tensor cores (PINGPONG); left side by side they run faster. A key
stage goes back to the loader once both consumers have their scores from it, a value stage once both have their
products, the query tile once both have all their scores. The kernel is persistent: a block per multiprocessor walks
the (tile, head) items, the next item's queries and keys arriving while the last products and the stores of this one
run, which short sequences (a few key blocks an item) need.

Only what the decoders call with exact ranges (attention(..., qranges=...)): no window, no image blocks, one part of the
value dims, a head dim of 64 or 128, 16-bit inputs, and query, key and value rows TMA can address (`usable`). The bits
are this kernel's own (the tensor cores accumulate the value products in place), and the same for a query wherever its
keys sit and whatever runs beside it: every key block starts at its source range's start (as the tiles of block_ranges
count them), keys outside a query's range get no weight, and the rows a block reads past the range or the tensor
(zeros there) add nothing.
"""
from __future__ import annotations

import torch
from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.experimental.gluon.language.nvidia.hopper import mbarrier, tma, warpgroup_mma, warpgroup_mma_wait
from triton.experimental.gluon.nvidia.hopper import TensorDescriptor

from . import gpu

_GL = {torch.bfloat16: gl.bfloat16, torch.float16: gl.float16}
LOG2E = 1.4426950408889634


@gluon.jit
def _item(w, R, n_tiles, H: gl.constexpr):
    """Item w: its tile (the last tiles first, as _attention_fwd's grid runs them), head and rows."""
    tile = n_tiles - 1 - w // H
    return tile, w % H, gl.load(R + tile * 10), gl.load(R + tile * 10 + 1)


@gluon.jit
def _blocks(R, tile, BN: gl.constexpr):
    """A tile's sources: start and number of key blocks of each (none where its range is empty)."""
    lo1 = gl.load(R + tile * 10 + 2)
    hi1 = gl.load(R + tile * 10 + 5)
    lo2 = gl.load(R + tile * 10 + 6)
    hi2 = gl.load(R + tile * 10 + 9)
    n1 = (gl.maximum(hi1 - lo1, 0) + BN - 1) // BN
    n2 = (gl.maximum(hi2 - lo2, 0) + BN - 1) // BN
    return lo1, n1, lo2, n2


@gluon.jit
def _loader(q_desc, k1_desc, v1_desc, k2_desc, v2_desc, R, n_tiles, q_smem, k_bufs, v_bufs, q_ready, q_free, k_ready,
            v_ready, k_free, v_free, H: gl.constexpr, G: gl.constexpr, STAGES: gl.constexpr):
    BM: gl.constexpr = q_smem.type.shape[1]
    BN: gl.constexpr = k_bufs.type.shape[1]
    D: gl.constexpr = k_bufs.type.shape[2]
    it = 0   # key blocks so far: the place in the rings
    j = 0    # items so far: the query tile's phase
    for w in range(gl.program_id(0), n_tiles * H, gl.num_programs(0)):
        tile, h, row_lo, row_hi = _item(w, R, n_tiles, H)
        if row_hi > row_lo:
            hk = h // G
            lo1, n1, lo2, n2 = _blocks(R, tile, BN)
            mbarrier.wait(q_free, (j & 1) ^ 1)   # a fresh barrier passes the wait on the phase before its first
            mbarrier.expect(q_ready, 2 * q_desc.block_type.nbytes)
            tma.async_copy_global_to_shared(q_desc, [row_lo, h * D], q_ready, q_smem.index(0))
            tma.async_copy_global_to_shared(q_desc, [row_lo + BM, h * D], q_ready, q_smem.index(1))
            for b in range(n1 + n2):
                s = it % STAGES
                ph = ((it // STAGES) & 1) ^ 1
                mbarrier.wait(k_free.index(s), ph)
                mbarrier.expect(k_ready.index(s), k1_desc.block_type.nbytes)
                if b < n1:
                    tma.async_copy_global_to_shared(k1_desc, [lo1 + b * BN, hk * D], k_ready.index(s), k_bufs.index(s))
                else:
                    tma.async_copy_global_to_shared(k2_desc, [lo2 + (b - n1) * BN, hk * D], k_ready.index(s),
                                                    k_bufs.index(s))
                mbarrier.wait(v_free.index(s), ph)
                mbarrier.expect(v_ready.index(s), v1_desc.block_type.nbytes)
                if b < n1:
                    tma.async_copy_global_to_shared(v1_desc, [lo1 + b * BN, hk * D], v_ready.index(s), v_bufs.index(s))
                else:
                    tma.async_copy_global_to_shared(v2_desc, [lo2 + (b - n1) * BN, hk * D], v_ready.index(s),
                                                    v_bufs.index(s))
                it += 1
            j += 1


@gluon.jit
def _weights(s, m_i, c):
    """Weights of a key block inside every query's range of the tile, the new running maximum and the factor on what
    came before. The maximum is kept on the raw scores and c (each query's scale, in base 2) multiplies both it and the
    scores, so a weight is exp2 of one fused multiply-add."""
    m_new = gl.maximum(m_i, gl.max(s, 1))
    p = gl.exp2(s * c[:, None] - (m_new * c)[:, None])
    alpha = gl.exp2((m_i - m_new) * c)
    return p, m_new, alpha


@gluon.jit
def _weights_masked(s, m_i, start, qlo, qhi, c, BN: gl.constexpr, COL: gl.constexpr):
    """_weights of any other block (its keys from `start`), each query's keys outside its range masked, with the same
    arithmetic on the keys it sees (so a whole block gets the same bits either way)."""
    offs = start + gl.arange(0, BN, layout=COL)
    vis = (offs[None, :] >= qlo[:, None]) & (offs[None, :] < qhi[:, None])
    m_new = gl.maximum(m_i, gl.max(gl.where(vis, s, float("-inf")), 1))
    m_safe = gl.where(m_new == float("-inf"), 0.0, m_new)
    p = gl.where(vis, gl.exp2(s * c[:, None] - (m_safe * c)[:, None]), 0.0)
    alpha = gl.exp2((m_i - m_safe) * c)
    return p, m_new, alpha


@gluon.jit
def _run(R, tile, col: gl.constexpr, lo, n, BN: gl.constexpr):
    """Of a source's n key blocks from lo, the run [w0, w1) inside every query's range of the tile (block_ranges puts
    its ends on the blocks; an empty run where there is none)."""
    w0 = gl.minimum(gl.maximum(gl.load(R + tile * 10 + col) - lo, 0) // BN, n)
    w1 = gl.maximum(gl.minimum(gl.maximum(gl.load(R + tile * 10 + col + 1) - lo, 0) // BN, n), w0)
    return w0, w1


@gluon.jit
def _step(q, k_bufs, v_bufs, k_ready, v_ready, k_free, v_free, turn, acc, pa, m_i, l_i, c, pos, t, both, start, qlo,
          qhi, HALF: gl.constexpr, STAGES: gl.constexpr, PINGPONG: gl.constexpr, MASKED: gl.constexpr):
    """The key block at ring place pos: its scores on the tensor cores beside the last block's value products (pa), its
    weights while those products finish (masked from `start` by each query's range if MASKED), the accumulator scaled to
    the new maximum. Returns the state for the next block."""
    BM: gl.constexpr = q.type.shape[0]
    BN: gl.constexpr = k_bufs.type.shape[1]
    D: gl.constexpr = k_bufs.type.shape[2]
    S_L: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[gl.num_warps(), 1],
                                                  instr_shape=[16, BN, 16])
    O_L: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[gl.num_warps(), 1],
                                                  instr_shape=[16, D, 16])
    P_L: gl.constexpr = gl.DotOperandLayout(operand_index=0, parent=O_L, k_width=2)
    COL: gl.constexpr = gl.SliceLayout(0, S_L)
    OROW: gl.constexpr = gl.SliceLayout(1, O_L)
    s = pos % STAGES
    sp = (pos - 1) % STAGES
    mbarrier.wait(k_ready.index(s), (pos // STAGES) & 1)
    mbarrier.wait(v_ready.index(sp), ((pos - 1) // STAGES) & 1)
    if PINGPONG:
        if both:   # this consumer's turn at the tensor cores
            mbarrier.wait(turn.index(HALF), (t & 1) ^ (1 - HALF))
    tok = warpgroup_mma(q, k_bufs.index(s).permute((1, 0)), gl.zeros([BM, BN], gl.float32, S_L), use_acc=False,
                        is_async=True)
    acc = warpgroup_mma(pa, v_bufs.index(sp), acc, is_async=True)
    if PINGPONG:
        if both:
            mbarrier.arrive(turn.index(1 - HALF), count=1)
            t += 1
    sb = warpgroup_mma_wait(num_outstanding=1, deps=(tok,))
    mbarrier.arrive(k_free.index(s), count=1)
    if MASKED:
        p, m_new, alpha = _weights_masked(sb, m_i, start, qlo, qhi, c, BN, COL)
    else:
        p, m_new, alpha = _weights(sb, m_i, c)
    l_i = l_i * alpha + gl.sum(p, 1)
    acc = warpgroup_mma_wait(num_outstanding=0, deps=(acc,))
    mbarrier.arrive(v_free.index(sp), count=1)
    acc = acc * gl.convert_layout(alpha, OROW)[:, None]
    pa = gl.convert_layout(p.to(q.dtype), P_L)
    return acc, pa, m_new, l_i, t


@gluon.jit
def _rows(q, k_bufs, v_bufs, k_ready, v_ready, k_free, v_free, q_free, turn, O, so_t, so_h, R, QR, sqr_t, sqr_c, QS,
          scale_log2, tile, h, row_hi, first, lo1, n1, lo2, n2, it, t, both, HALF: gl.constexpr,
          STAGES: gl.constexpr, HAS_SCALE: gl.constexpr, PINGPONG: gl.constexpr):
    """One consumer's 64 rows of an item, from ring place `it`; returns its turns taken so far. The blocks of a run
    inside every query's range go through a loop of their own, without masks; the rest (the edges of a source's range,
    a tile that spans queries of different ranges) one at a time, masked. Either way in the order the loader brings
    them, so a query's bits do not depend on which blocks its tile reads whole."""
    BM: gl.constexpr = q.type.shape[0]
    BN: gl.constexpr = k_bufs.type.shape[1]
    D: gl.constexpr = k_bufs.type.shape[2]
    S_L: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[gl.num_warps(), 1],
                                                  instr_shape=[16, BN, 16])
    O_L: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[gl.num_warps(), 1],
                                                  instr_shape=[16, D, 16])
    P_L: gl.constexpr = gl.DotOperandLayout(operand_index=0, parent=O_L, k_width=2)
    ROW: gl.constexpr = gl.SliceLayout(1, S_L)
    COL: gl.constexpr = gl.SliceLayout(0, S_L)
    OROW: gl.constexpr = gl.SliceLayout(1, O_L)
    rows = first + gl.arange(0, BM, layout=ROW)
    mq = rows < row_hi
    qlo1 = gl.load(QR + rows * sqr_t, mask=mq, other=0)
    qhi1 = gl.load(QR + rows * sqr_t + sqr_c, mask=mq, other=0)
    qlo2 = gl.load(QR + rows * sqr_t + 2 * sqr_c, mask=mq, other=0)
    qhi2 = gl.load(QR + rows * sqr_t + 3 * sqr_c, mask=mq, other=0)
    if HAS_SCALE:   # each query's factor on its scores (q_scale)
        c = scale_log2 * gl.load(QS + rows, mask=mq, other=1.0).to(gl.float32)
    else:
        c = gl.zeros([BM], gl.float32, ROW) + scale_log2
    m_i = gl.full([BM], float("-inf"), gl.float32, ROW)
    l_i = gl.zeros([BM], gl.float32, ROW)
    acc = gl.zeros([BM, D], gl.float32, O_L)
    n = n1 + n2
    if n > 0:
        # block 0: its scores and weights; its value products wait for the next block's scores (the products'
        # accumulators start unused, use_acc=False, made where they are used so none is held across the loop)
        s = it % STAGES
        mbarrier.wait(k_ready.index(s), (it // STAGES) & 1)
        s0 = warpgroup_mma(q, k_bufs.index(s).permute((1, 0)), gl.zeros([BM, BN], gl.float32, S_L), use_acc=False)
        mbarrier.arrive(k_free.index(s), count=1)
        w10, w11 = _run(R, tile, 3, lo1, n1, BN)   # runs read whole, as places among the item's blocks
        w20, w21 = _run(R, tile, 7, lo2, n2, BN)
        w20 += n1
        w21 += n1
        if ((w10 == 0) & (w11 > 0)) | ((w20 == 0) & (w21 > 0)):
            p0, m_i, a0 = _weights(s0, m_i, c)
        elif n1 > 0:
            p0, m_i, a0 = _weights_masked(s0, m_i, lo1, qlo1, qhi1, c, BN, COL)
        else:
            p0, m_i, a0 = _weights_masked(s0, m_i, lo2, qlo2, qhi2, c, BN, COL)
        l_i = l_i * a0 + gl.sum(p0, 1)
        pa = gl.convert_layout(p0.to(q.dtype), P_L)
        b = 1
        while b < n:
            e = b   # past the run of whole blocks from b (b itself if b is masked)
            if (b >= w10) & (b < w11):
                e = w11
            if (b >= w20) & (b < w21):
                e = w21
            if e > b:
                for bw in range(b, e):
                    acc, pa, m_i, l_i, t = _step(q, k_bufs, v_bufs, k_ready, v_ready, k_free, v_free, turn, acc, pa,
                                                 m_i, l_i, c, it + bw, t, both, 0, qlo1, qhi1, HALF, STAGES, PINGPONG,
                                                 False)
                b = e
            else:
                start = lo2 + (b - n1) * BN
                qlo = qlo2
                qhi = qhi2
                if b < n1:
                    start = lo1 + b * BN
                    qlo = qlo1
                    qhi = qhi1
                acc, pa, m_i, l_i, t = _step(q, k_bufs, v_bufs, k_ready, v_ready, k_free, v_free, turn, acc, pa, m_i,
                                             l_i, c, it + b, t, both, start, qlo, qhi, HALF, STAGES, PINGPONG, True)
                b += 1
        mbarrier.arrive(q_free, count=1)   # every score of the item is in: the next query tile may come
        sp = (it + n - 1) % STAGES
        mbarrier.wait(v_ready.index(sp), ((it + n - 1) // STAGES) & 1)
        acc = warpgroup_mma(pa, v_bufs.index(sp), acc)
        mbarrier.arrive(v_free.index(sp), count=1)
    else:
        mbarrier.arrive(q_free, count=1)
    out = acc / gl.convert_layout(gl.where(l_i > 0, l_i, 1.0), OROW)[:, None]
    rows_o = first + gl.arange(0, BM, layout=OROW)
    cols = gl.arange(0, D, layout=gl.SliceLayout(0, O_L))
    gl.store(O + rows_o[:, None] * so_t + h * so_h + cols[None, :], out.to(O.dtype.element_ty),
             mask=(rows_o < row_hi)[:, None])
    return t


@gluon.jit
def _consumer(q_smem, k_bufs, v_bufs, q_ready, q_free, turn, k_ready, v_ready, k_free, v_free, O, so_t, so_h, R, n_tiles,
              QR, sqr_t, sqr_c, scale_log2, QS, H: gl.constexpr, HALF: gl.constexpr, STAGES: gl.constexpr,
              HAS_SCALE: gl.constexpr, PINGPONG: gl.constexpr):
    BM: gl.constexpr = q_smem.type.shape[1]
    BN: gl.constexpr = k_bufs.type.shape[1]
    q = q_smem.index(HALF)
    it = 0
    j = 0
    t = 0   # turns taken (PINGPONG)
    for w in range(gl.program_id(0), n_tiles * H, gl.num_programs(0)):
        tile, h, row_lo, row_hi = _item(w, R, n_tiles, H)
        if row_hi > row_lo:
            lo1, n1, lo2, n2 = _blocks(R, tile, BN)
            n = n1 + n2
            first = row_lo + HALF * BM
            mbarrier.wait(q_ready, j & 1)
            if first < row_hi:
                t = _rows(q, k_bufs, v_bufs, k_ready, v_ready, k_free, v_free, q_free, turn, O, so_t, so_h, R, QR,
                          sqr_t, sqr_c, QS, scale_log2, tile, h, row_hi, first, lo1, n1, lo2, n2, it, t,
                          row_lo + BM < row_hi, HALF, STAGES, HAS_SCALE, PINGPONG)
            else:   # no rows of the item here: pass every stage back as it comes
                mbarrier.arrive(q_free, count=1)
                for b in range(n):
                    s = (it + b) % STAGES
                    ph = ((it + b) // STAGES) & 1
                    mbarrier.wait(k_ready.index(s), ph)
                    mbarrier.arrive(k_free.index(s), count=1)
                    mbarrier.wait(v_ready.index(s), ph)
                    mbarrier.arrive(v_free.index(s), count=1)
            it += n
            j += 1


@gluon.jit(do_not_specialize=["n_tiles", "sqr_c"])   # both follow the round
def _attention_sm90(q_desc, k1_desc, v1_desc, k2_desc, v2_desc, O, R, n_tiles, QR, sqr_t, sqr_c, scale_log2, QS, so_t,
                    so_h, H: gl.constexpr, G: gl.constexpr, STAGES: gl.constexpr, HAS_SCALE: gl.constexpr,
                    PINGPONG: gl.constexpr, REGS: gl.constexpr, LOADER_REGS: gl.constexpr):
    BM: gl.constexpr = q_desc.block_type.shape[0]
    BN: gl.constexpr = k1_desc.block_type.shape[0]
    D: gl.constexpr = k1_desc.block_type.shape[1]
    dt: gl.constexpr = q_desc.dtype
    q_smem = gl.allocate_shared_memory(dt, [2, BM, D], q_desc.layout)
    k_bufs = gl.allocate_shared_memory(dt, [STAGES, BN, D], k1_desc.layout)
    v_bufs = gl.allocate_shared_memory(dt, [STAGES, BN, D], v1_desc.layout)
    q_ready = gl.allocate_shared_memory(gl.int64, [1], mbarrier.MBarrierLayout())
    q_free = gl.allocate_shared_memory(gl.int64, [1], mbarrier.MBarrierLayout())
    turn = gl.allocate_shared_memory(gl.int64, [2, 1], mbarrier.MBarrierLayout())
    k_ready = gl.allocate_shared_memory(gl.int64, [STAGES, 1], mbarrier.MBarrierLayout())
    v_ready = gl.allocate_shared_memory(gl.int64, [STAGES, 1], mbarrier.MBarrierLayout())
    k_free = gl.allocate_shared_memory(gl.int64, [STAGES, 1], mbarrier.MBarrierLayout())
    v_free = gl.allocate_shared_memory(gl.int64, [STAGES, 1], mbarrier.MBarrierLayout())
    mbarrier.init(q_ready, count=1)
    mbarrier.init(q_free, count=2)   # both consumers
    mbarrier.init(turn.index(0), count=1)
    mbarrier.init(turn.index(1), count=1)
    for i in gl.static_range(STAGES):
        mbarrier.init(k_ready.index(i), count=1)
        mbarrier.init(v_ready.index(i), count=1)
        mbarrier.init(k_free.index(i), count=2)
        mbarrier.init(v_free.index(i), count=2)
    gl.warp_specialize([
        (_consumer, (q_smem, k_bufs, v_bufs, q_ready, q_free, turn, k_ready, v_ready, k_free, v_free, O, so_t, so_h, R,
                     n_tiles, QR, sqr_t, sqr_c, scale_log2, QS, H, 0, STAGES, HAS_SCALE, PINGPONG)),
        (_consumer, (q_smem, k_bufs, v_bufs, q_ready, q_free, turn, k_ready, v_ready, k_free, v_free, O, so_t, so_h, R,
                     n_tiles, QR, sqr_t, sqr_c, scale_log2, QS, H, 1, STAGES, HAS_SCALE, PINGPONG)),
        (_loader, (q_desc, k1_desc, v1_desc, k2_desc, v2_desc, R, n_tiles, q_smem, k_bufs, v_bufs, q_ready, q_free,
                   k_ready, v_ready, k_free, v_free, H, G, STAGES)),
    ], [4, 1], [REGS, LOADER_REGS])   # the loader's warp group gives its registers to the consumers
    mbarrier.invalidate(q_ready)
    mbarrier.invalidate(q_free)
    mbarrier.invalidate(turn.index(0))
    mbarrier.invalidate(turn.index(1))
    for i in gl.static_range(STAGES):
        mbarrier.invalidate(k_ready.index(i))
        mbarrier.invalidate(v_ready.index(i))
        mbarrier.invalidate(k_free.index(i))
        mbarrier.invalidate(v_free.index(i))


def usable(q, k1, v1, k2, v2) -> bool:
    """Hopper, 16-bit inputs, a head dim of 64 or 128, and rows TMA can address: each head's dims contiguous, heads
    side by side, rows on 16-byte boundaries."""
    if not (q.is_cuda and gpu.sm90(q.device) and q.dtype in _GL and q.shape[2] in (64, 128)):
        return False
    for t in (q, k1, v1, k2, v2):
        if (t.dtype != q.dtype or t.shape[0] == 0 or t.stride(2) != 1 or t.stride(1) != t.shape[2]
                or (t.stride(0) * t.element_size()) % 16 or t.data_ptr() % 16):
            return False
    return True


def _desc(t: torch.Tensor, rows: int):
    T, heads, D = t.shape
    block = [rows, D]
    return TensorDescriptor.from_tensor(t.as_strided((T, heads * D), (t.stride(0), 1)), block,
                                        gl.NVMMASharedLayout.get_default_for(block, _GL[t.dtype]))


def attention(q, k1, v1, k2, v2, ranges, qranges, scale: float, cfg: dict, out=None, q_scale=None):
    """kernels/attention.attention for exact ranges (qranges int32 [4, Tq]) and the tiles of cfg (BLOCK_M 128: two
    consumers of 64 rows; BLOCK_N the key block, 64 or 128), STAGES (2) per ring; `q_scale` [Tq] multiplies each
    query's scores (a factor of exactly 1 leaves its bits as without). Returns out."""
    Tq, H, D = q.shape
    if out is None:
        out = torch.empty(Tq, H, D, device=q.device, dtype=q.dtype)
    bn, items = cfg["BLOCK_N"], H * ranges.shape[0]
    grid = min(items, gpu.sms(q.device)) if cfg.get("PERSIST", True) else items
    _attention_sm90[(grid,)](
        _desc(q, cfg["BLOCK_M"] // 2), _desc(k1, bn), _desc(v1, bn), _desc(k2, bn), _desc(v2, bn), out, ranges,
        ranges.shape[0], qranges, qranges.stride(1), qranges.stride(0), scale * LOG2E,
        qranges if q_scale is None else q_scale, out.stride(0), out.stride(1), H=H, G=H // k2.shape[1],
        STAGES=cfg.get("STAGES", 2), HAS_SCALE=q_scale is not None, PINGPONG=cfg.get("PINGPONG", False),
        REGS=cfg.get("REGS", 240), LOADER_REGS=cfg.get("LOADER_REGS", 24), num_warps=4)
    return out


from .gluon_names import with_old_names   # here at the end, so the kernels above keep their lines
tma = with_old_names(tma)

# SPDX-License-Identifier: Apache-2.0
