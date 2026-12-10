"""Qwen Sparse Attention for the far queries (those that see more than `causal_len` keys) on the GPU, in fixed shapes
so it runs inside CUDA graphs: the same choice and the same attention as decoder.qsa_select and
decoder.sparse_attention, without host loops.

A query's keys are its sequence (its prefix, then its branch for a branch query) up to its last key (itself; under
block attention its block's end, ops.last_seen), in groups of `ratio` positions from the start. Each group's indexer key
is computed once, at the row of the group's last token (that row belongs to exactly the sequences that hold the whole
group: a group inside a prefix is shared by its branches, one that runs into a branch is that branch's): the mean of its
raw keys, normed and rotated at its first position. One kernel scores every far query against the whole groups it sees
(sum over the indexer heads of relu(q . key), over sqrt(D), in float32 through three TF32 products, about float32's
error); torch's topk keeps the best `top` groups per query (unsorted); a flash-attention kernel then reads each far
query's sequence with a mask of the kept groups, the incomplete group at its end always kept, and overwrites that
query's row of the causal kernel's output. Query tiles never span two sequences (a run per branch in the tile scan).
"""
from __future__ import annotations

import math
import os
from types import SimpleNamespace

import numpy as np
import torch
import triton
import triton.language as tl

from ...kernels import attention as attn_kernel, gpu
from ...kernels.fp8 import mm
from .ops import _rms, _rope, last_seen

_BN_SCORES = 32
# the scores' products: float32 through three TF32 products on the tensor cores (about float32's error; IEEE products
# ran 1.6 ms a layer on a 3.6k-token prompt on an H200); the interpreter and AMD GPUs run IEEE products
_PREC = "ieee" if os.environ.get("TRITON_INTERPRET") == "1" or gpu.AMD else "tf32x3"


@triton.jit
def _row_of(p, br, lo1, P, lo2):
    """The stream row of position p of a sequence: a prefix's from lo1; a branch's prefix part from lo1, then its own
    rows from lo2."""
    return tl.where(br < 0, lo1 + p, tl.where(p < P, lo1 + p, lo2 + p - P))


@triton.jit(do_not_specialize=["NB", "ss_t"])   # the group count (S's row stride too) follows the round
def _scores_kernel(QI, GK, S, POS, BR, LO1, HI1, LO2, sr, ROW_LO, ROW_HI, causal_len, NB, inv,
                   sqi_t, sqi_h, sg_t, ss_t,
                   NH: tl.constexpr, D: tl.constexpr, RG: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr,
                   BK: tl.constexpr, PREC: tl.constexpr):
    tile = tl.program_id(0)
    jb = tl.program_id(1)
    row_lo = tl.load(ROW_LO + tile)
    row_hi = tl.load(ROW_HI + tile)
    if row_hi <= row_lo:
        return
    rows = row_lo + tl.arange(0, BM)
    mq = rows < row_hi
    qpos = tl.load(POS + rows, mask=mq, other=0)
    far = mq & (qpos >= causal_len)
    whole = tl.where(far, (qpos + 1) // RG, 0)
    top_whole = tl.max(whole, 0)
    if jb * BN >= top_whole:
        return
    br = tl.load(BR + row_lo)
    lo1 = tl.load(LO1 + row_lo * sr)
    lo2 = tl.load(LO2 + row_lo * sr)
    P = tl.load(HI1 + row_lo * sr) - lo1
    j = jb * BN + tl.arange(0, BN)
    mj = j < top_whole
    grow = _row_of(j * RG + RG - 1, br, lo1, P, lo2).to(tl.int64)
    dk = tl.arange(0, BK)
    r64 = rows.to(tl.int64)
    acc = tl.zeros([BM, BN], tl.float32)
    for h in tl.static_range(NH):   # each head's whole dot product, in BK-wide parts, then its relu
        dh = tl.zeros([BM, BN], tl.float32)
        for c in tl.static_range(D // BK):
            g = tl.load(GK + grow[:, None] * sg_t + c * BK + dk[None, :], mask=mj[:, None], other=0.0)
            qh = tl.load(QI + r64[:, None] * sqi_t + h * sqi_h + c * BK + dk[None, :], mask=far[:, None], other=0.0)
            dh += tl.dot(qh, tl.trans(g), input_precision=PREC)
        acc += tl.maximum(dh, 0.0)
    s = tl.where(j[None, :] < whole[:, None], acc * inv, float("-inf"))
    tl.store(S + r64[:, None] * ss_t + j[None, :], s, mask=far[:, None] & (j[None, :] < NB))


@triton.jit(do_not_specialize=["skeep", "far_hi"])   # groups follow the round; far_hi is 2**31 - 1 or ROWS_FROM
def _attn_kernel(Q, K, V, O, POS, BR, LO1, HI1, LO2, sr, KEEP, skeep, ROW_LO, ROW_HI, causal_len, far_hi,
                 scale_log2, sq_t, sq_h, sk_t, sk_h, sv_t, sv_h, so_t, so_h,
                 G: tl.constexpr, D: tl.constexpr, RG: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr):
    h = tl.program_id(0)
    tile = tl.program_id(1)
    row_lo = tl.load(ROW_LO + tile)
    row_hi = tl.load(ROW_HI + tile)
    if row_hi <= row_lo:
        return
    rows = row_lo + tl.arange(0, BM)
    mq = rows < row_hi
    qpos = tl.load(POS + rows, mask=mq, other=0)
    far = mq & (qpos >= causal_len) & (qpos < far_hi)   # from far_hi on, qsa_attend_rows
    top = tl.max(tl.where(far, qpos, -1), 0)
    if top < 0:
        return
    whole = (qpos + 1) // RG
    br = tl.load(BR + row_lo)
    lo1 = tl.load(LO1 + row_lo * sr)
    lo2 = tl.load(LO2 + row_lo * sr)
    P = tl.load(HI1 + row_lo * sr) - lo1
    hk = h // G
    d = tl.arange(0, D)
    r64 = rows.to(tl.int64)
    q = tl.load(Q + r64[:, None] * sq_t + h * sq_h + d[None, :], mask=far[:, None], other=0.0)
    m_i = tl.full([BM], float("-inf"), tl.float32)
    l_i = tl.zeros([BM], tl.float32)
    acc = tl.zeros([BM, D], tl.float32)
    for start in range(0, top + 1, BN):
        kp = start + tl.arange(0, BN)
        mk = kp <= top
        krow = _row_of(kp, br, lo1, P, lo2).to(tl.int64)
        k = tl.load(K + krow[:, None] * sk_t + hk * sk_h + d[None, :], mask=mk[:, None], other=0.0)
        s = tl.dot(q, tl.trans(k)) * scale_log2
        gi = start // RG + tl.arange(0, BN // RG)   # the block's groups (BN a multiple of RG)
        kg = tl.load(KEEP + r64[:, None] * skeep + gi[None, :], mask=far[:, None] & (gi[None, :] < whole[:, None]),
                     other=1)
        kept = tl.reshape(tl.broadcast_to(kg[:, :, None], [BM, BN // RG, RG]), [BM, BN])
        vis = far[:, None] & mk[None, :] & (kp[None, :] <= qpos[:, None]) & (kept != 0)
        s = tl.where(vis, s, float("-inf"))
        m_new = tl.maximum(m_i, tl.max(s, 1))
        m_safe = tl.where(m_new == float("-inf"), 0.0, m_new)
        alpha = tl.exp2(m_i - m_safe)
        p = tl.exp2(s - m_safe[:, None])
        l_i = l_i * alpha + tl.sum(p, 1)
        v = tl.load(V + krow[:, None] * sv_t + hk * sv_h + d[None, :], mask=mk[:, None], other=0.0)
        acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)
        m_i = m_new
    out = acc / tl.where(l_i > 0, l_i, 1.0)[:, None]
    tl.store(O + r64[:, None] * so_t + h * so_h + d[None, :], out.to(O.dtype.element_ty), mask=far[:, None])


def _inv_sqrt(D: int) -> float:
    """1 / sqrt(D) as torch's division by math.sqrt(D) computes it on the GPU (the reciprocal in float32)."""
    return float(np.float32(1.0) / np.float32(math.sqrt(D)))


def near_ranges(r4: torch.Tensor, last: torch.Tensor, causal_len: int) -> torch.Tensor:
    """[4, T] int32: the key ranges (rows lo1, hi1, lo2, hi2 of r4) with every far query's emptied, so the causal kernel
    skips the queries QSA answers (an empty query gets zeros; qsa_far writes its row). The exact ranges keep every
    other query's sums as they were, whatever its tile holds."""
    far = last >= causal_len
    return torch.stack([r4[0], torch.where(far, r4[0], r4[1]), r4[2], torch.where(far, r4[2], r4[3])]).contiguous()


class QsaMeta:
    """Per round (a packed batch or a flat graph's staged buffers): positions, branches and the prefix and branch
    ranges of every row ([T] int32 vectors sharing stride `sr` for the ranges), the last position each row's query sees
    (`last`, which the kernels read for its keys and groups), each row's group rows (the stream rows of its position and
    the ratio - 1 before it, along its sequence), the query tiles, and the group columns `nb`."""

    def __init__(self, pos, br, lo1, hi1, lo2, hi2, sr: int, ratio: int, causal_len: int, runs: int, nb: int,
                 head_dim: int, dtype, job=None):
        T, dev = pos.shape[0], pos.device
        self.pos, self.br, self.lo1, self.hi1, self.lo2, self.sr, self.job = pos, br, lo1, hi1, lo2, sr, job
        self.ratio, self.causal_len, self.nb = ratio, causal_len, nb
        cfg = attn_kernel.config(dev, dtype, head_dim) if dev.type == "cuda" else {"BLOCK_M": 16, "BLOCK_N": 16}
        self.cfg = {"BM": cfg["BLOCK_M"], "BN": cfg["BLOCK_N"], "num_warps": cfg.get("num_warps", 4),
                    "num_stages": cfg.get("num_stages", 1)}
        self.last = last_seen(lo1, hi1, lo2, hi2)
        p, b, l1, h1, l2 = pos.long(), br.long(), lo1.long(), hi1.long(), lo2.long()
        P = h1 - l1
        rows = []
        for k in range(ratio):
            q = p - (ratio - 1) + k
            row = torch.where(b < 0, l1 + q, torch.where(q < P, l1 + q, l2 + q - P))
            rows.append(torch.where(q >= 0, row, 0))
        self.grow = torch.stack(rows, 1).clamp(min=0, max=T - 1)
        self.n_tiles = triton.cdiv(T, self.cfg["BM"]) + runs
        self.row_lo, self.row_hi = tile_rows(lo1, hi1, lo2, hi2, sr, T, self.n_tiles, self.cfg["BM"])
        self.rows_from = rows_from((nb - 1) * ratio, dev)


ROWS_FROM = 10240        # far queries from this position on: a program each over its kept keys (qsa_attend_rows)
ROWS_MIN_L2 = 40 << 20   # on GPUs whose L2 cache holds this much: neighbouring queries keep mostly the same keys,
# so a program per query reads them from the cache. On an H200 per 32k-token prompt and layer: tiles 30.3 ms, a program
# per query 18.6 ms, the same distance from float32; tiles cost a query its position's worth of keys, a program per
# query its 2048 kept ones, about equal at 10k.
ROWS_MIN_SMEM = 200 << 10   # and Hopper's shared memory or more, which the program's pipelined loads fill
ROWS_LONGEST = 16384   # in rounds whose longest sequence reaches past this. Whole forwards on an H200 against the
# tiles alone: 12k tokens 1% slower, 16k even, 24k 1.07 times as fast, 32k 1.15 times.


def rows_from(last: int, device) -> int | None:
    """The position from which far queries take a program each, or None (the round's sequences end before ROWS_LONGEST,
    `last` at most the start of its last group; or the GPU's L2 cache or shared memory is small)."""
    if last <= max(ROWS_FROM, ROWS_LONGEST):
        return None
    if device.type == "cuda":
        big = torch.cuda.get_device_properties(device).L2_cache_size >= ROWS_MIN_L2
        return ROWS_FROM if big and gpu.smem(device) >= ROWS_MIN_SMEM else None
    return ROWS_FROM if ROWS_MIN_L2 == 0 else None   # the interpreter: when a test asks


def tile_rows(lo1, hi1, lo2, hi2, sr: int, T: int, n_tiles: int, BM: int):
    """The query tiles' first and end rows (attention._tile_rows: runs of one group, a branch each), two [n_tiles]
    int32 vectors cut from one table whose rows are padded to 16 entries, so the second starts on 16 bytes whatever the
    count (one compiled form of the kernels that read them)."""
    t = torch.zeros(2, -(-n_tiles // 16) * 16, dtype=torch.int32, device=lo1.device)
    if T:
        attn_kernel._tile_rows[(1,)](lo1, hi1, lo2, hi2, sr, t[0], t[1], T, n_tiles, BM=BM, GROUPS=True, BRANCHES=True,
                                     BLOCK=1024, num_warps=8)
    return t[0, :n_tiles], t[1, :n_tiles]


def warm_tiles(device, dtype, head_dim: int) -> None:
    """`tile_rows` in every form Triton compiles it for a round (kernel bundles): the flat graphs' ranges (rows of
    one [4, T] tensor) and the packed batches' (columns of a [T, 4] one), at token counts of one, a multiple of 16 and
    neither, the rows on 16 bytes or not, and tile counts a multiple of 16 or not. A round of another length then
    compiles none of them while it answers."""
    BM = attn_kernel.config(device, dtype, head_dim)["BLOCK_M"]
    for T in (1, 16, 17, 20):
        for rows in (True, False):
            x = torch.zeros((4, T) if rows else (T, 4), dtype=torch.int32, device=device)
            v = list(x) if rows else list(x.T)
            least = triton.cdiv(T, BM) + 1
            for n in (-(-least // 16) * 16, -(-least // 16) * 16 + 1):
                tile_rows(*v, v[0].stride(0), T, n, BM)


def qsa_keep(idx, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, meta: QsaMeta) -> torch.Tensor:
    """[T, nb] uint8: the groups the indexer keeps for every far query (its top `top` whole groups); other rows hold
    no meaning."""
    return _keep(idx, x, cos, sin, meta)[0]


def _keep(idx, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, meta: QsaMeta):
    """qsa_keep's mask and the kept group numbers [T, top] it was made from (in no order)."""
    r, top, D, nh = idx.flide_qsa
    T = x.shape[0]
    qk = mm(x, idx.index_qk_proj.weight)
    kraw = qk[:, nh * D: (nh + 1) * D]
    qi = _rope(_rms(qk[:, : nh * D].reshape(T, nh, D), idx.q_layernorm), cos, sin).float().contiguous()
    g = kraw.index_select(0, meta.grow.flatten()).view(T, r, D).float().mean(1).to(kraw.dtype)
    first = meta.grow[:, 0]
    g = _rope(_rms(g, idx.k_layernorm), cos.index_select(0, first), sin.index_select(0, first)).float().contiguous()
    S = torch.full((T, meta.nb), float("-inf"), dtype=torch.float32, device=x.device)
    _scores_kernel[(meta.n_tiles, triton.cdiv(meta.nb, _BN_SCORES))](
        qi, g, S, meta.last, meta.br, meta.lo1, meta.hi1, meta.lo2, meta.sr, meta.row_lo, meta.row_hi,
        meta.causal_len, meta.nb, _inv_sqrt(D), qi.stride(0), qi.stride(1), g.stride(0), S.stride(0),
        NH=nh, D=D, RG=r, BM=meta.cfg["BM"], BN=_BN_SCORES, BK=min(D, 64), PREC=_PREC, num_warps=4)
    keep = torch.zeros(T, meta.nb, dtype=torch.uint8, device=x.device)
    # a set (qsa_far sorts it for the per-query kernel, which sums in the order given). Scores tie (relu zeros) at the
    # cut on rows just past causal_len; ROCm's topk breaks those ties by the matrix around a row: _first_top, below.
    best = (_first_top(S, top) if gpu.AMD
            else S.topk(top, dim=1, sorted=False).indices)
    keep.scatter_(1, best, 1)
    return keep, best


def qsa_attend(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, o: torch.Tensor, keep: torch.Tensor, meta: QsaMeta,
               scale: float, far_hi: int = 2 ** 31 - 1) -> None:
    """The far queries' attention over their kept groups (`keep` from qsa_keep) and the incomplete group at their end,
    written into o at their rows; those at position far_hi or past it are left as they are."""
    H, hd = q.shape[1], q.shape[2]
    c = meta.cfg
    _attn_kernel[(H, meta.n_tiles)](
        q, k, v, o, meta.last, meta.br, meta.lo1, meta.hi1, meta.lo2, meta.sr, keep, keep.stride(0), meta.row_lo,
        meta.row_hi, meta.causal_len, far_hi, scale * 1.4426950408889634, q.stride(0), q.stride(1), k.stride(0),
        k.stride(1),
        v.stride(0), v.stride(1), o.stride(0), o.stride(1), G=H // k.shape[1], D=hd, RG=meta.ratio, BM=c["BM"],
        BN=c["BN"], num_warps=c.get("num_warps", 4), num_stages=c.get("num_stages", 1))


def qsa_far(idx, x: torch.Tensor, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, o: torch.Tensor,
            cos: torch.Tensor, sin: torch.Tensor, meta: QsaMeta, scale: float) -> None:
    """Overwrite o [T, heads, D] at the far queries with their sparse attention (q [T, heads, D], k and v [T, kv, D],
    the layer's rotated queries and keys; x the layer input the indexer reads)."""
    if x.shape[0] == 0 or meta.nb < idx.flide_qsa[1]:
        return
    keep, best = _keep(idx, x, cos, sin, meta)
    if meta.rows_from is None:
        qsa_attend(q, k, v, o, keep, meta, scale)
        return
    qsa_attend(q, k, v, o, keep, meta, scale, far_hi=meta.rows_from)
    qsa_attend_rows(q, k, v, o, best.sort(dim=1).values, meta, scale, max(meta.rows_from, meta.causal_len))


@triton.jit(do_not_specialize=["from_pos"])   # ROWS_FROM or causal_len, whichever is later
def _rows_kernel(Q, K, V, O, POS, BR, LO1, HI1, LO2, sr, SEL, ssel, from_pos, scale_log2,
                 sq_t, sq_h, sk_t, sk_h, sv_t, sv_h, so_t, so_h,
                 TOP: tl.constexpr, G: tl.constexpr, GP: tl.constexpr, D: tl.constexpr, RG: tl.constexpr,
                 NG: tl.constexpr):
    """One far query (at position from_pos or past it) and one key head: the query's G heads over its own kept
    groups only (SEL, in any order), then the incomplete group at its end."""
    r = tl.program_id(0)
    hk = tl.program_id(1)
    qpos = tl.load(POS + r)
    if qpos < from_pos:
        return
    br = tl.load(BR + r)
    lo1 = tl.load(LO1 + r * sr)
    lo2 = tl.load(LO2 + r * sr)
    P = tl.load(HI1 + r * sr) - lo1
    r64 = r.to(tl.int64)
    hs = tl.arange(0, GP)
    mh = hs < G
    d = tl.arange(0, D)
    q = tl.load(Q + r64 * sq_t + (hk * G + hs)[:, None] * sq_h + d[None, :], mask=mh[:, None], other=0.0)
    j = tl.arange(0, NG * RG)
    m_i = tl.full([GP], float("-inf"), tl.float32)
    l_i = tl.zeros([GP], tl.float32)
    acc = tl.zeros([GP, D], tl.float32)
    for c in range(0, TOP, NG):   # NG kept groups a step, every key of them visible (past TOP, none)
        mg = c + j // RG < TOP
        g = tl.load(SEL + r64 * ssel + c + j // RG, mask=mg, other=0).to(tl.int64)
        krow = _row_of(g * RG + j % RG, br, lo1, P, lo2).to(tl.int64)
        k = tl.load(K + krow[:, None] * sk_t + hk * sk_h + d[None, :], mask=mg[:, None], other=0.0)
        s = tl.dot(q, tl.trans(k)) * scale_log2
        if TOP % NG != 0:
            s = tl.where(mg[None, :], s, float("-inf"))
        m_new = tl.maximum(m_i, tl.max(s, 1))
        alpha = tl.exp2(m_i - m_new)
        p = tl.exp2(s - m_new[:, None])
        l_i = l_i * alpha + tl.sum(p, 1)
        v = tl.load(V + krow[:, None] * sv_t + hk * sv_h + d[None, :], mask=mg[:, None], other=0.0)
        acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)
        m_i = m_new
    kp = (qpos + 1) // RG * RG + j   # the incomplete group: its keys up to the query
    mk = kp <= qpos
    krow = _row_of(kp, br, lo1, P, lo2).to(tl.int64)
    k = tl.load(K + krow[:, None] * sk_t + hk * sk_h + d[None, :], mask=mk[:, None], other=0.0)
    s = tl.where(mk[None, :], tl.dot(q, tl.trans(k)) * scale_log2, float("-inf"))
    m_new = tl.maximum(m_i, tl.max(s, 1))
    alpha = tl.exp2(m_i - m_new)
    p = tl.exp2(s - m_new[:, None])
    l_i = l_i * alpha + tl.sum(p, 1)
    v = tl.load(V + krow[:, None] * sv_t + hk * sv_h + d[None, :], mask=mk[:, None], other=0.0)
    acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)
    out = acc / l_i[:, None]
    tl.store(O + r64 * so_t + (hk * G + hs)[:, None] * so_h + d[None, :], out.to(O.dtype.element_ty),
             mask=mh[:, None])


def qsa_attend_rows(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, o: torch.Tensor, sel: torch.Tensor,
                    meta: QsaMeta, scale: float, from_pos: int, ng: int = 16, warps: int = 4, stages: int = 2) -> None:
    """The far queries at position from_pos or past it, each over its own kept groups (sel [T, top] group numbers in
    any order, its rows of other queries unread) and the incomplete group at its end, written into o at their rows: a
    program per query and key head, reading the keys the query keeps rather than every key up to it."""
    T, H, hd = q.shape
    kv = k.shape[1]
    G = H // kv
    if T == 0:
        return
    _rows_kernel[(T, kv)](
        q, k, v, o, meta.last, meta.br, meta.lo1, meta.hi1, meta.lo2, meta.sr, sel, sel.stride(0), from_pos,
        scale * 1.4426950408889634, q.stride(0), q.stride(1), k.stride(0), k.stride(1), v.stride(0), v.stride(1),
        o.stride(0), o.stride(1), TOP=sel.shape[1], G=G, GP=max(16, triton.next_power_of_2(G)), D=hd, RG=meta.ratio,
        NG=ng, num_warps=warps, num_stages=gpu.fit_stages(stages, q.device) if q.is_cuda else 1)


def warm_rows(device, dtype, head_dim: int, heads: int, kv: int, top: int, ratio: int) -> None:
    """`_rows_kernel` in every form Triton compiles it for a round (kernel bundles), though the export's prompts stay
    short of ROWS_FROM: the flat graphs' ranges (rows of one [4, T] tensor, on 16 bytes or not) and the packed batches'
    (columns of a [T, 4] one), the values a view of the layer's fused projection as the layers pass them. Nothing on
    GPUs that never run it (rows_from)."""
    if rows_from(max(ROWS_FROM, ROWS_LONGEST) + 1, torch.device(device)) is None:
        return
    for T in (16, 17):
        for rows in (True, False):
            x = torch.zeros((4, T) if rows else (T, 4), dtype=torch.int32, device=device)
            lo1, hi1, lo2, _ = list(x) if rows else list(x.T)
            pos = torch.zeros(T, dtype=torch.int32, device=device)
            meta = SimpleNamespace(pos=pos, last=pos, br=pos, lo1=lo1, hi1=hi1, lo2=lo2, sr=lo1.stride(0), ratio=ratio)
            p = torch.zeros(T, heads * 2 * head_dim + 2 * kv * head_dim, dtype=dtype, device=device)
            q = torch.zeros(T, heads, head_dim, dtype=dtype, device=device)
            k = torch.zeros(T, kv, head_dim, dtype=dtype, device=device)
            v = p[:, heads * 2 * head_dim + kv * head_dim:].view(T, kv, head_dim)
            sel = torch.zeros(T, top, dtype=torch.long, device=device)   # qsa_far passes topk's indices
            qsa_attend_rows(q, k, v, torch.empty_like(q), sel, meta, 1.0, ROWS_FROM)


def _first_top(S: torch.Tensor, top: int) -> torch.Tensor:
    """[T, top]: the best `top` groups of each row of S, of equal scores the first ones, as a stable sort keeps them
    (S.argsort(dim=1, descending=True, stable=True)[:, :top]), in no order. topk over keys that never tie: the score's
    bits in the order of the floats (-0.0 as 0.0), then the group number reversed. torch 2.14.1 on ROCm 7.2 does not
    capture a stable sort of rows past 4096 groups in a CUDA graph; topk it does."""
    b = S.contiguous().view(torch.int32)
    key = torch.where(b < 0, -(b & 0x7FFFFFFF), b).to(torch.int64)
    key <<= 32
    key |= torch.arange(S.shape[1] - 1, -1, -1, device=S.device)
    return key.topk(top, dim=1, sorted=False).indices

# SPDX-License-Identifier: Apache-2.0
