"""Qwen Sparse Attention for the far queries (those that see more than `causal_len` keys) on the GPU, in fixed shapes
so it runs inside CUDA graphs: the same choice and the same attention as decoder.qsa_select and
decoder.sparse_attention, without host loops.

A query's keys are its sequence (its prefix, then its branch for a branch query) up to itself, in groups of `ratio`
positions from the start. Each group's indexer key is computed once, at the row of the group's last token (that row
belongs to exactly the sequences that hold the whole group: a group inside a prefix is shared by its branches, one that
runs into a branch is that branch's): the mean of its raw keys, normed and rotated at its first position. One kernel
scores every far query against the whole groups it sees (sum over the indexer heads of relu(q . key), over sqrt(D),
in float32 without TF32); torch's topk keeps the best `top` groups per query (unsorted); a flash-attention kernel then reads each
far query's sequence with a mask of the kept groups, the incomplete group at its end always kept, and overwrites that
query's row of the causal kernel's output. Query tiles never span two sequences (attention.py's tile scan with a run per
branch), so a tile reads one sequence's rows.
"""
from __future__ import annotations

import math
import os

import numpy as np
import torch
import triton
import triton.language as tl

from ...kernels import attention as attn_kernel, gpu
from ...kernels.fp8 import mm
from .ops import _rms, _rope

_BN_SCORES = 32
# the scores' products: float32 through three TF32 products on the tensor cores (about float32's error; IEEE products
# ran 1.6 ms a layer on a 3.6k-token prompt on an H200); the interpreter and AMD GPUs run IEEE products
_PREC = "ieee" if os.environ.get("TRITON_INTERPRET") == "1" or gpu.AMD else "tf32x3"


@triton.jit
def _row_of(p, br, lo1, P, lo2):
    """The stream row of position p of a sequence: a prefix's from lo1; a branch's prefix part from lo1, then its own
    rows from lo2."""
    return tl.where(br < 0, lo1 + p, tl.where(p < P, lo1 + p, lo2 + p - P))


@triton.jit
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


@triton.jit
def _attn_kernel(Q, K, V, O, POS, BR, LO1, HI1, LO2, sr, KEEP, skeep, ROW_LO, ROW_HI, causal_len, scale_log2,
                 sq_t, sq_h, sk_t, sk_h, sv_t, sv_h, so_t, so_h,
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
    far = mq & (qpos >= causal_len)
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


def near_ranges(r4: torch.Tensor, pos: torch.Tensor, causal_len: int) -> torch.Tensor:
    """[4, T] int32: the key ranges (rows lo1, hi1, lo2, hi2 of r4) with every far query's emptied, so the causal kernel
    skips the queries QSA answers (an empty query gets zeros; qsa_far writes its row). The exact ranges keep every
    other query's sums as they were, whatever its tile holds."""
    far = pos >= causal_len
    return torch.stack([r4[0], torch.where(far, r4[0], r4[1]), r4[2], torch.where(far, r4[2], r4[3])]).contiguous()


class QsaMeta:
    """Per round (a packed batch or a flat graph's staged buffers): positions, branches and the prefix and branch
    ranges of every row ([T] int32 vectors sharing stride `sr` for the ranges), each row's group rows (the stream rows
    of its position and the ratio - 1 before it, along its sequence), the query tiles, and the group columns `nb`."""

    def __init__(self, pos, br, lo1, hi1, lo2, hi2, sr: int, ratio: int, causal_len: int, runs: int, nb: int,
                 head_dim: int, dtype, job=None):
        T = pos.shape[0]
        dev = pos.device
        self.pos, self.br, self.lo1, self.hi1, self.lo2, self.sr, self.job = pos, br, lo1, hi1, lo2, sr, job
        self.ratio, self.causal_len, self.nb = ratio, causal_len, nb
        cfg = attn_kernel.config(dev, dtype, head_dim) if dev.type == "cuda" else {"BLOCK_M": 16, "BLOCK_N": 16}
        self.cfg = {"BM": cfg["BLOCK_M"], "BN": cfg["BLOCK_N"], "num_warps": cfg.get("num_warps", 4),
                    "num_stages": cfg.get("num_stages", 1)}
        p, b = pos.long(), br.long()
        l1, h1, l2 = lo1.long(), hi1.long(), lo2.long()
        P = h1 - l1
        rows = []
        for k in range(ratio):
            q = p - (ratio - 1) + k
            row = torch.where(b < 0, l1 + q, torch.where(q < P, l1 + q, l2 + q - P))
            rows.append(torch.where(q >= 0, row, 0))
        self.grow = torch.stack(rows, 1).clamp(min=0, max=T - 1)
        self.n_tiles = triton.cdiv(T, self.cfg["BM"]) + runs
        self.row_lo, self.row_hi = tile_rows(lo1, hi1, lo2, hi2, sr, T, self.n_tiles, self.cfg["BM"])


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
        qi, g, S, meta.pos, meta.br, meta.lo1, meta.hi1, meta.lo2, meta.sr, meta.row_lo, meta.row_hi,
        meta.causal_len, meta.nb, _inv_sqrt(D), qi.stride(0), qi.stride(1), g.stride(0), S.stride(0),
        NH=nh, D=D, RG=r, BM=meta.cfg["BM"], BN=_BN_SCORES, BK=min(D, 64), PREC=_PREC, num_warps=4)
    keep = torch.zeros(T, meta.nb, dtype=torch.uint8, device=x.device)
    # a set: no sort of the kept ones. Scores tie (relu zeros) at the cut on rows just past causal_len; ROCm's topk
    # breaks those ties by the matrix around a row, so AMD GPUs keep the first tied groups through a stable sort.
    best = (S.argsort(dim=1, descending=True, stable=True)[:, :top] if gpu.AMD
            else S.topk(top, dim=1, sorted=False).indices)
    keep.scatter_(1, best, 1)
    return keep


def qsa_attend(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, o: torch.Tensor, keep: torch.Tensor, meta: QsaMeta,
               scale: float) -> None:
    """The far queries' attention over their kept groups (`keep` from qsa_keep) and the incomplete group at their end,
    written into o at their rows."""
    H, hd = q.shape[1], q.shape[2]
    c = meta.cfg
    _attn_kernel[(H, meta.n_tiles)](
        q, k, v, o, meta.pos, meta.br, meta.lo1, meta.hi1, meta.lo2, meta.sr, keep, keep.stride(0), meta.row_lo,
        meta.row_hi, meta.causal_len, scale * 1.4426950408889634, q.stride(0), q.stride(1), k.stride(0), k.stride(1),
        v.stride(0), v.stride(1), o.stride(0), o.stride(1), G=H // k.shape[1], D=hd, RG=meta.ratio, BM=c["BM"],
        BN=c["BN"], num_warps=c.get("num_warps", 4), num_stages=c.get("num_stages", 1))


def qsa_far(idx, x: torch.Tensor, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, o: torch.Tensor,
            cos: torch.Tensor, sin: torch.Tensor, meta: QsaMeta, scale: float) -> None:
    """Overwrite o [T, heads, D] at the far queries with their sparse attention (q [T, heads, D], k and v [T, kv, D],
    the layer's rotated queries and keys; x the layer input the indexer reads)."""
    if x.shape[0] == 0 or meta.nb < idx.flide_qsa[1]:
        return
    qsa_attend(q, k, v, o, qsa_keep(idx, x, cos, sin, meta), meta, scale)

# SPDX-License-Identifier: Apache-2.0
