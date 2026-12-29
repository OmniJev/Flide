"""Attention for packed decision streams, in Triton.

Every query token carries (job, branch, position). A key is visible to a query when they belong to the
same job, the key is in the job's prefix (branch -1) or in the query's own branch, and the key's
position is not after the query's (with a sliding window, also less than `window` positions before it).
Each token of padding is its own job. A fourth column (block), when given, also shows a key after the query when
both carry the same block number >= 0: the tokens of one image see each other (Gemma 4's sliding layers).

Keys come from two sources, so one kernel serves both layouts:
  packed stream: both sources are the stream itself; source 1 covers the job's prefix, source 2 the
      query's own branch, so the prefixes of other jobs in between are never visited;
  branch graph: source 1 is a prefix key/value cache, source 2 the branch rows.
Each block of queries visits the key range [lo, hi) of each source, the union over its queries; the
mask above decides the rest element by element. When both sources are the same tensor, the two unions must not
overlap: a key inside both is read twice by a query that sees it (the prefix range of a packed stream comes first,
branch and padding ranges after it). All lengths and ranges are read from device tensors,
so the kernel runs inside CUDA graphs with a fixed grid.

A query that sees no key (padding outside every range) gets zeros.
"""
from __future__ import annotations

import os

import torch
import triton
import triton.language as tl

from .. import settings

_NEG = tl.constexpr(-(2 ** 30))


@triton.jit
def _attend_full(acc, m_i, l_i, q, K, V, lo, hi, hk, sk_t, sk_h, sv_t, sv_h, scale_log2, offs_d, offs_v,
                 D: tl.constexpr, BLOCK_N: tl.constexpr, PAD_D: tl.constexpr):
    """Key blocks every query of the tile sees whole: no metadata, no mask (the same arithmetic as the masked loop
    on visible keys)."""
    for start in range(lo, hi, BLOCK_N):
        offs_n = start + tl.arange(0, BLOCK_N)
        if PAD_D:
            k = tl.load(K + offs_n[:, None] * sk_t + hk * sk_h + offs_d[None, :], mask=offs_d[None, :] < D, other=0.0)
        else:
            k = tl.load(K + offs_n[:, None] * sk_t + hk * sk_h + offs_d[None, :])
        s = tl.dot(q, tl.trans(k)) * scale_log2
        m_new = tl.maximum(m_i, tl.max(s, 1))
        p = tl.exp2(s - m_new[:, None])
        alpha = tl.exp2(m_i - m_new)
        l_i = l_i * alpha + tl.sum(p, 1)
        if PAD_D:
            v = tl.load(V + offs_n[:, None] * sv_t + hk * sv_h + offs_v[None, :], mask=offs_v[None, :] < D, other=0.0)
        else:
            v = tl.load(V + offs_n[:, None] * sv_t + hk * sv_h + offs_v[None, :])
        acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)
        m_i = m_new
    return acc, m_i, l_i


@triton.jit
def _attend_source(acc, m_i, l_i, q, qj, qb, qp, qx, qlo, qhi, K, V, KJ, KB, KP, KX, lo, hi, hk, sk_t, sk_h, sv_t,
                   sv_h, scale_log2, window, offs_d, offs_v, D: tl.constexpr, BLOCK_N: tl.constexpr,
                   WINDOW: tl.constexpr, BLOCKS: tl.constexpr, PAD_D: tl.constexpr, EXACT: tl.constexpr):
    """Key blocks seen in part. EXACT: each query's own range [qlo, qhi) holds exactly the keys it sees (block_ranges
    with exact=True), so the range is the mask and no key metadata is read."""
    for start in range(lo, hi, BLOCK_N):
        offs_n = start + tl.arange(0, BLOCK_N)
        mk = offs_n < hi
        if PAD_D:
            mkd = mk[:, None] & (offs_d[None, :] < D)
        else:
            mkd = mk[:, None]
        k = tl.load(K + offs_n[:, None] * sk_t + hk * sk_h + offs_d[None, :], mask=mkd, other=0.0)
        s = tl.dot(q, tl.trans(k)) * scale_log2
        if EXACT:
            vis = (offs_n[None, :] >= qlo[:, None]) & (offs_n[None, :] < qhi[:, None])
        else:
            kj = tl.load(KJ + offs_n, mask=mk, other=_NEG)
            kb = tl.load(KB + offs_n, mask=mk, other=-3)
            kp = tl.load(KP + offs_n, mask=mk, other=0)
            vis = (kj[None, :] == qj[:, None]) & ((kb[None, :] == -1) | (kb[None, :] == qb[:, None]))
            seen = kp[None, :] <= qp[:, None]
            if BLOCKS:
                kx = tl.load(KX + offs_n, mask=mk, other=-1)
                seen = seen | ((kx[None, :] == qx[:, None]) & (qx[:, None] >= 0))
            vis = vis & seen & mk[None, :]
            if WINDOW:
                vis = vis & ((qp[:, None] - kp[None, :]) < window)
        m_new = tl.maximum(m_i, tl.max(tl.where(vis, s, float("-inf")), 1))
        m_safe = tl.where(m_new == float("-inf"), 0.0, m_new)
        # masked after the exponent, so the product and the subtraction contract into one FMA as in _attend_full
        p = tl.where(vis, tl.exp2(s - m_safe[:, None]), 0.0)
        alpha = tl.exp2(m_i - m_safe)
        l_i = l_i * alpha + tl.sum(p, 1)
        if PAD_D:
            mkv = mk[:, None] & (offs_v[None, :] < D)
        else:
            mkv = mk[:, None]
        v = tl.load(V + offs_n[:, None] * sv_t + hk * sv_h + offs_v[None, :], mask=mkv, other=0.0)
        acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)
        m_i = m_new
    return acc, m_i, l_i


@triton.jit(do_not_specialize=["Tq", "sqr_c"])   # the round's length (qranges' row stride too) follows the round
def _attention_fwd(Q, K1, V1, K2, V2, O, QJ, QB, QP, QX, K1J, K1B, K1P, K1X, K2J, K2B, K2P, K2X, R, QR, sqr_t, sqr_c,
                   scale_log2, Tq, window,
                   sq_t, sq_h, sk1_t, sk1_h, sv1_t, sv1_h, sk2_t, sk2_h, sv2_t, sv2_h, so_t, so_h,
                   G: tl.constexpr, D: tl.constexpr, DP: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
                   WINDOW: tl.constexpr, BLOCKS: tl.constexpr, EXACT: tl.constexpr, SPLIT: tl.constexpr):
    # the grid runs every head of the last query block first: under a causal mask later blocks see more keys, and the
    # longest blocks going first leave no long block running alone at the end
    # SPLIT > 1: each program writes 1 / SPLIT of the value dims (scores over the whole head, once per part)
    h = tl.program_id(0) // SPLIT
    part = tl.program_id(0) % SPLIT
    pid = tl.num_programs(1) - 1 - tl.program_id(1)
    hk = h // G
    row_lo = tl.load(R + pid * 10)
    row_hi = tl.load(R + pid * 10 + 1)
    if row_hi <= row_lo:   # a tile past the real ones
        return
    offs_m = row_lo + tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, DP)   # head dims not a power of two are padded with zeros
    offs_v = part * (DP // SPLIT) + tl.arange(0, DP // SPLIT)
    mq = offs_m < row_hi
    if DP != D:
        mqd = mq[:, None] & (offs_d[None, :] < D)
    else:
        mqd = mq[:, None]
    q = tl.load(Q + offs_m[:, None] * sq_t + h * sq_h + offs_d[None, :], mask=mqd, other=0.0)
    qj = tl.load(QJ + offs_m, mask=mq, other=_NEG + 1)
    qb = tl.load(QB + offs_m, mask=mq, other=-4)
    qp = tl.load(QP + offs_m, mask=mq, other=0)
    if BLOCKS:
        qx = tl.load(QX + offs_m, mask=mq, other=-1)
    else:
        qx = qp
    if EXACT:   # per-query key ranges, one column per (source, end)
        qlo1 = tl.load(QR + offs_m * sqr_t, mask=mq, other=0)
        qhi1 = tl.load(QR + offs_m * sqr_t + sqr_c, mask=mq, other=0)
        qlo2 = tl.load(QR + offs_m * sqr_t + 2 * sqr_c, mask=mq, other=0)
        qhi2 = tl.load(QR + offs_m * sqr_t + 3 * sqr_c, mask=mq, other=0)
    else:
        qlo1, qhi1, qlo2, qhi2 = qp, qp, qp, qp
    m_i = tl.full([BLOCK_M], float("-inf"), tl.float32)
    l_i = tl.zeros([BLOCK_M], tl.float32)
    acc = tl.zeros([BLOCK_M, DP // SPLIT], tl.float32)
    # per source: masked [lo, f0), whole [f0, f1), masked [f1, hi)
    lo1 = tl.load(R + pid * 10 + 2)
    f01 = tl.load(R + pid * 10 + 3)
    f11 = tl.load(R + pid * 10 + 4)
    hi1 = tl.load(R + pid * 10 + 5)
    lo2 = tl.load(R + pid * 10 + 6)
    f02 = tl.load(R + pid * 10 + 7)
    f12 = tl.load(R + pid * 10 + 8)
    hi2 = tl.load(R + pid * 10 + 9)
    acc, m_i, l_i = _attend_source(acc, m_i, l_i, q, qj, qb, qp, qx, qlo1, qhi1, K1, V1, K1J, K1B, K1P, K1X, lo1, f01,
                                   hk, sk1_t, sk1_h, sv1_t, sv1_h, scale_log2, window, offs_d, offs_v, D, BLOCK_N,
                                   WINDOW, BLOCKS, DP != D, EXACT)
    acc, m_i, l_i = _attend_full(acc, m_i, l_i, q, K1, V1, f01, f11, hk, sk1_t, sk1_h, sv1_t, sv1_h, scale_log2, offs_d,
                                 offs_v, D, BLOCK_N, DP != D)
    acc, m_i, l_i = _attend_source(acc, m_i, l_i, q, qj, qb, qp, qx, qlo1, qhi1, K1, V1, K1J, K1B, K1P, K1X, f11, hi1,
                                   hk, sk1_t, sk1_h, sv1_t, sv1_h, scale_log2, window, offs_d, offs_v, D, BLOCK_N,
                                   WINDOW, BLOCKS, DP != D, EXACT)
    acc, m_i, l_i = _attend_source(acc, m_i, l_i, q, qj, qb, qp, qx, qlo2, qhi2, K2, V2, K2J, K2B, K2P, K2X, lo2, f02,
                                   hk, sk2_t, sk2_h, sv2_t, sv2_h, scale_log2, window, offs_d, offs_v, D, BLOCK_N,
                                   WINDOW, BLOCKS, DP != D, EXACT)
    acc, m_i, l_i = _attend_full(acc, m_i, l_i, q, K2, V2, f02, f12, hk, sk2_t, sk2_h, sv2_t, sv2_h, scale_log2, offs_d,
                                 offs_v, D, BLOCK_N, DP != D)
    acc, m_i, l_i = _attend_source(acc, m_i, l_i, q, qj, qb, qp, qx, qlo2, qhi2, K2, V2, K2J, K2B, K2P, K2X, f12, hi2,
                                   hk, sk2_t, sk2_h, sv2_t, sv2_h, scale_log2, window, offs_d, offs_v, D, BLOCK_N,
                                   WINDOW, BLOCKS, DP != D, EXACT)
    out = acc / tl.where(l_i > 0, l_i, 1.0)[:, None]
    if DP != D:
        mqv = mq[:, None] & (offs_v[None, :] < D)
    else:
        mqv = mq[:, None]
    tl.store(O + offs_m[:, None] * so_t + h * so_h + offs_v[None, :], out.to(O.dtype.element_ty), mask=mqv)


def _config(device, dtype, head_dim: int) -> dict:
    """Tile sizes that fit the part's shared memory: about 99 KB per block on consumer and workstation cards,
    227 KB on H100 / H200. On the large parts, 128-query tiles (H200, bfloat16: 349 TFLOP/s causal at 256-dim heads
    against 182 with 64-query tiles; 182 against 59 at 64-dim heads, where 4 warps beat 8)."""
    big, dp = gpu.big_smem(device), triton.next_power_of_2(head_dim)
    if gpu.AMD and dtype != torch.float32:
        return _amd_config(dp)
    if dp > 256:   # Gemma 4 global layers (512); on the large parts in 16 bits, 128-query tiles with each program
        # writing half the value dims (H200: 200 TFLOP/s causal at 3584 tokens against 65 with 16-query tiles whole), two
        # stages (12 to 17 percent faster than one from 512 tokens on, the same bits)
        if big and dtype != torch.float32:
            return {"BLOCK_M": 128, "BLOCK_N": 32, "num_warps": 8, "num_stages": 2, "SPLIT": 2}
        return {"BLOCK_M": 16, "BLOCK_N": 32, "num_warps": 8, "num_stages": 1}
    if dtype == torch.float32:
        return {"BLOCK_M": 32, "BLOCK_N": 32, "num_warps": 4, "num_stages": 1}
    if not big:
        if dp > 128:
            # A 256-dim head fills a 64x256 accumulator on its own, so eight warps leave each thread too few registers
            # on Blackwell: four warps measured 1.2x at 4k tokens and 1.5x at 8k. BLOCK_M stays: the query tile is what
            # block_ranges groups rows by, and a smaller tile changes the key ranges those rows are masked against,
            # which moves long-prompt answers where the ranges differ.
            if gpu.consumer_blackwell(device):
                return {"BLOCK_M": 64, "BLOCK_N": 32, "num_warps": 4, "num_stages": 2}
            return {"BLOCK_M": 64, "BLOCK_N": 32, "num_warps": 8, "num_stages": 1}
        return {"BLOCK_M": 64, "BLOCK_N": 64, "num_warps": 8, "num_stages": 2}
    if dp > 64:
        return {"BLOCK_M": 128, "BLOCK_N": 64, "num_warps": 8, "num_stages": 2}
    return {"BLOCK_M": 128, "BLOCK_N": 64, "num_warps": 4, "num_stages": 2}


@triton.jit
def _max2(a, b):
    return tl.maximum(a, b)


@triton.jit
def _group(lo1, hi1, lo2, hi2, BRANCHES: tl.constexpr):
    if BRANCHES:
        return tl.where(lo1 < hi1, lo1.to(tl.int64) * 4294967296 + tl.where(lo2 < hi2, lo2.to(tl.int64) + 1, 0), -1)
    return tl.where(lo1 < hi1, 2 * lo1.to(tl.int64) + (lo2 < hi2).to(tl.int64), -1)


@triton.jit
def _tile_rows(LO1, HI1, LO2, HI2, sr, ROW_LO, ROW_HI, T, n_tiles, BM: tl.constexpr, GROUPS: tl.constexpr,
               BRANCHES: tl.constexpr, BLOCK: tl.constexpr):
    """One program scanning the T rows: tiles of at most BM rows, new at every BM rows (GROUPS: counted from the start
    of the row's run of one group, and new at every run). Writes each tile's [row_lo, row_hi); unused tiles 0, 0."""
    count = 0
    first = 0
    for b in range(0, tl.cdiv(T, BLOCK)):
        rows = b * BLOCK + tl.arange(0, BLOCK)
        m = rows < T
        if GROUPS:
            lo1 = tl.load(LO1 + rows * sr, mask=m, other=0)
            hi1 = tl.load(HI1 + rows * sr, mask=m, other=0)
            lo2 = tl.load(LO2 + rows * sr, mask=m, other=0)
            hi2 = tl.load(HI2 + rows * sr, mask=m, other=0)
            g = _group(lo1, hi1, lo2, hi2, BRANCHES)
            prev = tl.load(LO1 + (rows - 1) * sr, mask=m & (rows > 0), other=0)
            prev_h1 = tl.load(HI1 + (rows - 1) * sr, mask=m & (rows > 0), other=0)
            prev_l2 = tl.load(LO2 + (rows - 1) * sr, mask=m & (rows > 0), other=0)
            prev_h2 = tl.load(HI2 + (rows - 1) * sr, mask=m & (rows > 0), other=0)
            gp = _group(prev, prev_h1, prev_l2, prev_h2, BRANCHES)
            new = (g != gp) | (rows == 0)
            start = tl.maximum(tl.associative_scan(tl.where(new & m, rows, -1), 0, _max2), first)
            first = tl.max(tl.where(m, start, 0), 0)
            begin = (new | ((rows - start) % BM == 0)) & m
        else:
            begin = (rows % BM == 0) & m
        idx = count + tl.cumsum(begin.to(tl.int32), 0) - 1
        tl.store(ROW_LO + idx, rows, mask=begin & (idx < n_tiles))
        tl.store(ROW_HI + idx - 1, rows, mask=begin & (idx > 0) & (idx <= n_tiles))
        count += tl.sum(begin.to(tl.int32), 0)
    tl.store(ROW_HI + count - 1, T, mask=(count > 0) & (count <= n_tiles))
    for b in range(0, tl.cdiv(n_tiles, BLOCK)):
        t = b * BLOCK + tl.arange(0, BLOCK)
        rest = (t >= count) & (t < n_tiles)
        tl.store(ROW_LO + t, 0, mask=rest)
        tl.store(ROW_HI + t, 0, mask=rest)


@triton.jit
def _tile_source(lo, hi, m, BLOCK_N: tl.constexpr, EXACT: tl.constexpr):
    big = 2147483647
    empty = (lo >= hi) | ~m
    ulo = tl.min(tl.where(empty, big, lo), 0)
    uhi = tl.max(tl.where(empty, 0, hi), 0)
    has = ulo < uhi
    ulo = tl.where(has, ulo, 0)
    uhi = tl.where(has, uhi, 0)
    f0 = uhi
    f1 = uhi
    if EXACT:
        any_empty = tl.max(((lo >= hi) & m).to(tl.int32), 0) > 0
        ilo = tl.max(tl.where(m, lo, -big), 0)
        ihi = tl.min(tl.where(m, hi, big), 0)
        a0 = ulo + tl.maximum(ilo - ulo + BLOCK_N - 1, 0) // BLOCK_N * BLOCK_N
        a1 = a0 + tl.maximum(ihi - a0, 0) // BLOCK_N * BLOCK_N
        ok = has & ~any_empty & (a1 > a0)
        f0 = tl.where(ok, a0, uhi)
        f1 = tl.where(ok, a1, uhi)
    return ulo, f0, f1, uhi


@triton.jit
def _tile_ranges(LO1, HI1, LO2, HI2, sr, ROW_LO, ROW_HI, R, BM: tl.constexpr, BLOCK_N: tl.constexpr,
                 EXACT: tl.constexpr):
    """One program per tile: its rows, then per source the union of its rows' key ranges and the run of whole key
    blocks inside every row's range (see block_ranges)."""
    t = tl.program_id(0)
    r_lo = tl.load(ROW_LO + t)
    r_hi = tl.load(ROW_HI + t)
    rows = r_lo + tl.arange(0, BM)
    m = rows < r_hi
    lo1 = tl.load(LO1 + rows * sr, mask=m, other=0)
    hi1 = tl.load(HI1 + rows * sr, mask=m, other=0)
    lo2 = tl.load(LO2 + rows * sr, mask=m, other=0)
    hi2 = tl.load(HI2 + rows * sr, mask=m, other=0)
    a, b, c, d = _tile_source(lo1, hi1, m, BLOCK_N, EXACT)
    e, f, g, h = _tile_source(lo2, hi2, m, BLOCK_N, EXACT)
    out = R + t * 10
    tl.store(out, r_lo)
    tl.store(out + 1, r_hi)
    tl.store(out + 2, a)
    tl.store(out + 3, b)
    tl.store(out + 4, c)
    tl.store(out + 5, d)
    tl.store(out + 6, e)
    tl.store(out + 7, f)
    tl.store(out + 8, g)
    tl.store(out + 9, h)


from . import gpu   # below the kernels: Triton keys a compiled kernel by the line it starts on


def _amd_config(dp: int) -> dict:
    """AMD (MI210, 64 KB of LDS; bench/attn_sweep_amd.py, causal at 3584 tokens): one stage and four warps for all. The
    tiles below ran 2.5 to 7 times faster than NVIDIA's (82 TFLOP/s at 128-dim heads against 12). Only tiles that pass
    tests/test_attention.py whole: ROCm miscompiles some others into kernels that fault on the block layouts (m128 n64,
    m64 n64 with four warps, and m128 n32 without waves_per_eu, none of which reads outside its tensors under NVIDIA's
    compute-sanitizer), and eight warps with two stages at 256-dim heads returned wrong values."""
    if dp > 256:
        return {"BLOCK_M": 64, "BLOCK_N": 32, "num_warps": 4, "num_stages": 1}
    if dp > 128:
        return {"BLOCK_M": 64, "BLOCK_N": 32, "num_warps": 4, "num_stages": 1, "waves_per_eu": 2}
    return {"BLOCK_M": 128, "BLOCK_N": 32, "num_warps": 4, "num_stages": 1, "waves_per_eu": 2}


def block_ranges(lo1, hi1, lo2, hi2, block_m: int, block_n: int = 0, exact: bool = False, groups: int = 0,
                 tiles_from=None) -> torch.Tensor:
    """[n_tiles, 10] int32: per tile of at most `block_m` consecutive queries, its rows [row_lo, row_hi), then per source
    lo, f0, f1, hi: [lo, hi) the union of the per-query key ranges, [f0, f1) the run of whole `block_n`-key blocks
    (counted from lo) inside every query's own range, which the kernel reads without masking. Queries with an empty
    range must carry lo >= hi (any values); they do not widen the union and leave no unmasked run. `exact`: the caller's
    ranges hold only keys their query sees (job, branch, position and window agree everywhere inside them); otherwise
    every block is masked.

    Tiles are every `block_m` rows, or with `groups` > 0 runs of at most `block_m` rows of one group (queries with the
    same source-1 range start and the same kind: one job's prefix, one job's branches, padding), so that no tile spans
    two requests and scans the keys of both; with the batch-invariant products one group per branch, so a query's key
    blocks start where its own branch starts. `groups` bounds the number of runs of consecutive rows of one group; there
    are cdiv(T, block_m) + `groups` tiles, those past the real ones empty. Two kernels (a scan for the tiles' rows, a
    program per tile for its ranges), so the table costs two launches in a graph; `block_ranges_ref` is the same in
    torch operations. The four inputs are int32 vectors sharing one stride (rows of a [4, T] or columns of a [T, 4]).
    `tiles_from`: four such vectors whose groups decide the tiles in place of the ranges' own (a sliding window
    moves each query's range start, so its tiles follow the unwindowed ranges of the same queries)."""
    T = lo1.shape[0]
    n = triton.cdiv(T, block_m) + (groups if groups else 0)
    sr = lo1.stride(0)
    g = tiles_from or (lo1, hi1, lo2, hi2)
    sg = g[0].stride(0)
    if (any(x.stride(0) != sr or x.dtype != torch.int32 for x in (lo1, hi1, lo2, hi2))
            or any(x.stride(0) != sg or x.dtype != torch.int32 for x in g)):
        return block_ranges_ref(lo1, hi1, lo2, hi2, block_m, block_n, exact, groups, tiles_from)
    rows = torch.empty(2, n, dtype=torch.int32, device=lo1.device)
    R = torch.empty(n, 10, dtype=torch.int32, device=lo1.device)
    _tile_rows[(1,)](*g, sg, rows[0], rows[1], T, n, BM=block_m, GROUPS=bool(groups), BRANCHES=settings.batch_invariant,
                     BLOCK=1024, num_warps=8)
    _tile_ranges[(n,)](lo1, hi1, lo2, hi2, sr, rows[0], rows[1], R, BM=block_m, BLOCK_N=max(block_n, 1),
                       EXACT=bool(exact and block_n), num_warps=4)
    return R


def block_ranges_ref(lo1, hi1, lo2, hi2, block_m: int, block_n: int = 0, exact: bool = False,
                     groups: int = 0, tiles_from=None) -> torch.Tensor:
    """`block_ranges` in torch operations (the reference its kernels are tested against)."""
    T = lo1.shape[0]
    dev = lo1.device
    big = torch.iinfo(torch.int32).max
    ar = torch.arange(T, device=dev)
    if groups:
        g = _groups_ref(*(tiles_from or (lo1, hi1, lo2, hi2)))
        new = torch.ones(T, dtype=torch.bool, device=dev)
        new[1:] = g[1:] != g[:-1]
        first = torch.cummax(torch.where(new, ar, 0), 0).values
        tid = torch.cumsum((new | ((ar - first) % block_m == 0)).long(), 0) - 1
        n = triton.cdiv(T, block_m) + groups
    else:
        tid = ar // block_m
        n = triton.cdiv(T, block_m)

    def red(x, how, fill):
        return torch.full((n,), fill, dtype=x.dtype, device=dev).scatter_reduce(0, tid, x, how, include_self=True)

    row_hi = red(ar + 1, "amax", 0)
    row_lo = torch.where(row_hi > 0, red(ar, "amin", T), 0)

    def tile(lo, hi):
        lo, hi = lo.int(), hi.int()
        empty = lo >= hi
        ulo = red(torch.where(empty, big, lo), "amin", big)
        uhi = red(torch.where(empty, 0, hi), "amax", 0)
        has = ulo < uhi
        ulo, uhi = torch.where(has, ulo, 0), torch.where(has, uhi, 0)
        if not exact or not block_n:
            return ulo, uhi, uhi, uhi
        any_empty = red(empty.int(), "amax", 0) > 0
        ilo = red(lo, "amax", -big)
        ihi = red(hi, "amin", big)
        f0 = ulo + (ilo - ulo + block_n - 1).clamp(min=0) // block_n * block_n
        f1 = f0 + (ihi - f0).clamp(min=0) // block_n * block_n
        ok = has & ~any_empty & (f1 > f0)
        return ulo, torch.where(ok, f0, uhi), torch.where(ok, f1, uhi), uhi

    return torch.stack([row_lo.int(), row_hi.int(), *tile(lo1, hi1), *tile(lo2, hi2)], 1).to(torch.int32).contiguous()


def _groups_ref(lo1, hi1, lo2, hi2):
    if settings.batch_invariant:
        return torch.where(lo1 < hi1, lo1.long() * 2 ** 32 + torch.where(lo2 < hi2, lo2.long() + 1, 0), -1)
    return torch.where(lo1 < hi1, 2 * lo1.long() + (lo2 < hi2).long(), -1)


from ..ranges import runs  # noqa: E402,F401  (host side, Triton-free; the backbones read it here)


# Triton 3.9 for ROCm miscompiles the image-block kernel at a padded head dim (MI210, 72 in 128 dims): a tile that reads
# whole key blocks of its first source and then partly seen ones faults. Those calls read every key block masked, the
# same bits (the unmasked run is the masked loop's arithmetic on keys all seen). It also gets image blocks with a
# sliding window wrong at head dims past 256 in 16 bits when the key metadata masks the partly seen blocks (no
# qranges), so those calls stop.
_AMD_NO_RUNS = gpu.AMD and tuple(int(x) for x in triton.__version__.split(".")[:2]) >= (3, 9)


def _sdpa(q, k1, v1, k2, v2, qranges, scale, out):
    # Keep each source's indices local, even when both point at the packed stream.
    masks = []
    for k, (lo, hi) in zip((k1, k2), qranges.chunk(2)):
        pos = torch.arange(len(k), device=q.device)
        masks.append((lo[:, None] <= pos) & (pos < hi[:, None]))
    mask = torch.cat(masks, dim=1)
    groups = q.shape[1] // k2.shape[1]

    def kv(a, b):
        x = torch.cat((a, b)).transpose(0, 1)
        return (x if groups == 1 else x.repeat_interleave(groups, dim=0)).unsqueeze(0)

    result = torch.nn.functional.scaled_dot_product_attention(
        q.transpose(0, 1).unsqueeze(0), kv(k1, k2), kv(v1, v2), attn_mask=mask, scale=scale)
    return out.copy_(result.squeeze(0).transpose(0, 1))


def attention(q, k1, v1, k2, v2, q_meta, k1_meta, k2_meta, ranges, scale: float, window: int = 0,
              cfg: dict | None = None, out=None, qranges=None, q_scale=None):
    """q [Tq, H, D]; k*, v* [T*, Hkv, D] (last dim contiguous); *_meta = (job, branch, position[, block]) int32 [T*]
    (blocks on all three or none); ranges from `block_ranges` with cfg["BLOCK_M"] (one program per tile and head).
    `qranges`: the per-query ranges `ranges` came from with exact=True, int32 [4, Tq] (rows lo1, hi1, lo2, hi2, any
    strides); they then mask the partly seen key blocks, and the key metadata is not read. `q_scale`: a factor per
    query [Tq] in q's dtype on its query; the Hopper kernel takes it into its scores, the others get q times it.
    Returns [Tq, H, D] in q's dtype."""
    Tq, H, D = q.shape
    G = H // k2.shape[1]
    cfg = cfg or config(q.device, q.dtype, D)
    if out is None:
        out = torch.empty(Tq, H, D, device=q.device, dtype=q.dtype)
    if qranges is not None and tuple(qranges.shape) != (4, Tq):
        raise ValueError(f"qranges {tuple(qranges.shape)}, expected (4, {Tq})")
    if cfg.get("SM90") and qranges is not None and not window and len(q_meta) == 3:   # exact ranges (attention_sm90)
        from . import attention_sm90

        if attention_sm90.usable(q, k1, v1, k2, v2):
            return attention_sm90.attention(q, k1, v1, k2, v2, ranges, qranges, scale, cfg, out, q_scale)
    if q_scale is not None:
        q = q * q_scale[:, None, None]
    if cfg.get("GLUON") and qranges is not None and not window and len(q_meta) == 3:   # exact ranges (attention_gl)
        from . import attention_gl, attention_gl120

        kernel = attention_gl120 if cfg.get("GL120") else attention_gl
        return kernel.attention(q, k1, v1, k2, v2, ranges, qranges, scale, cfg, out)[1]
    split = cfg.get("SPLIT", 1)
    grid = (H * split, ranges.shape[0])
    blocks = len(q_meta) == 4
    if blocks != (len(k1_meta) == 4) or blocks != (len(k2_meta) == 4):
        raise ValueError("block numbers on every metadata or on none")
    # Opt in: dense SDPA changes rounding and is quadratic in the packed lengths.
    if (qranges is not None and not blocks and not window and not settings.batch_invariant
            and q.dtype == torch.float16 and D in (64, 128) and 0 < Tq <= 4096
            and 0 < len(k1) + len(k2) <= 8192 and (len(k1) + len(k2)) % 8 == 0
            and H <= 32 and os.environ.get("FLIDE_ATTENTION") == "sdpa"
            and not gpu.AMD and torch.cuda.get_device_capability(q.device) == (7, 5)):
        return _sdpa(q, k1, v1, k2, v2, qranges, scale, out)
    x = lambda m: m[3] if blocks else m[0]
    if _AMD_NO_RUNS and blocks and D != triton.next_power_of_2(D):
        ranges = ranges.clone()
        ranges[:, 3:5] = ranges[:, 5:6]
        ranges[:, 7:9] = ranges[:, 9:10]
    if _AMD_NO_RUNS and blocks and window and D > 256 and q.element_size() == 2 and qranges is None:
        raise NotImplementedError(f"attention: image blocks with a sliding window at head dim {D} in {q.dtype} need "
                                  f"qranges on AMD GPUs with Triton {triton.__version__}. Please report this at "
                                  "https://github.com/OmniJev/Flide/issues with the model you ran.")
    if qranges is not None:
        sqr_t, sqr_c = qranges.stride(1), qranges.stride(0)
    else:
        sqr_t = sqr_c = 0
    _attention_fwd[grid](
        q, k1, v1, k2, v2, out, *q_meta[:3], x(q_meta), *k1_meta[:3], x(k1_meta), *k2_meta[:3], x(k2_meta), ranges,
        qranges if qranges is not None else ranges, sqr_t, sqr_c, scale * 1.4426950408889634, Tq, window,
        q.stride(0), q.stride(1), k1.stride(0), k1.stride(1), v1.stride(0), v1.stride(1),
        k2.stride(0), k2.stride(1), v2.stride(0), v2.stride(1), out.stride(0), out.stride(1),
        G=G, D=D, DP=triton.next_power_of_2(D), BLOCK_M=cfg["BLOCK_M"], BLOCK_N=cfg["BLOCK_N"], WINDOW=window > 0,
        BLOCKS=blocks, EXACT=qranges is not None, SPLIT=split,
        num_warps=cfg["num_warps"], num_stages=cfg["num_stages"], **gpu.SAME_BITS,
        **({"waves_per_eu": cfg["waves_per_eu"]} if "waves_per_eu" in cfg else {}))
    return out


def config(device, dtype, head_dim: int) -> dict:
    """The Triton kernel's tiles (_config), marked GLUON where the Gluon kernel (attention_gl.py) takes the calls with
    exact ranges: their tile rows are its, and its 32-key blocks divide the tile's key blocks, so the ranges block_ranges
    makes for the tile serve it; every other call runs the Triton kernel at the same tile as before. GL120 on top, at
    head dim 256 on SM12x (RTX 50, RTX PRO 6000, DGX Spark): attention_gl120.py, the same bits in fewer registers."""
    cfg = _config(device, dtype, head_dim)
    if _gluon_ok(device, dtype, head_dim) and cfg["BLOCK_M"] == 64 and cfg["BLOCK_N"] % 32 == 0 and "SPLIT" not in cfg:
        cfg = {**cfg, "GLUON": True}
        if head_dim == 256 and torch.cuda.get_device_capability(device)[0] == 12:
            cfg["GL120"] = True
    return cfg


def hopper_config(device, dtype, head_dim: int) -> dict | None:
    """Tiles for the Hopper kernel (attention_sm90.py: TMA, wgmma, a loader warp and two consumer warpgroups) where it
    runs (H100, H200; 16 bits; head dim 64 or 128), else None. A backbone opts in by taking these as its attn_cfg; the
    calls that kernel does not take run the Triton kernel at the same tiles."""
    if not gpu.sm90(device) or dtype not in (torch.bfloat16, torch.float16) or head_dim not in (64, 128):
        return None
    return {"BLOCK_M": 128, "BLOCK_N": 128, "num_warps": 8, "num_stages": 3, "SM90": True}


def _gluon_ok(device, dtype, head_dim: int) -> bool:
    return (os.environ.get("FLIDE_ATTENTION", "") != "triton" and dtype in (torch.bfloat16, torch.float16)
            and head_dim in (64, 128, 256) and gpu.mma_sync_small(device))

# SPDX-License-Identifier: Apache-2.0
