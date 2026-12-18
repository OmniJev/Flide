"""Paged and live multi-span attention for --prefix-tree.

Each query token t reads up to 3 (or 4 in mixed cached+uncached rounds) causal key/value spans specified by
`key_ranges` of shape [2*S, T] int32:
  - Span 0: [lo0, hi0) -- cached trunk in static paged pool `K_pool/V_pool` (indexed via concatenated `page_table`,
    where page 0 is the eagerly mapped dump page) OR live L0 shared trunk in `K_live/V_live`.
  - Span 1: [lo1, hi1) -- live shared document / trunk span in `K_live/V_live`.
  - Span 2: [lo2, hi2) -- live document / branch span in `K_live/V_live`.
  - Span 3 (optional): [lo3, hi3) -- live branch span when a mixed batch combines cached Span 0 + L0 + L1 + leaf.
  - Span 4 (optional): [lo4, hi4) -- the leaf under a request's tail split at its save point in such a batch.

A live span runs main's attention loops (attention.py) on the tile's key range: the key blocks every query of the tile
sees whole without a mask, the rest masked by each query's own range (main's exact-range path). The tiles are main's
(`_config`: 128 queries by 64 keys, 8 warps for 256-dim heads on H100 and H200). Query tiles sit on program_id(0)
(gridDim.x limit 2^31 - 1), so 65,536-token rounds never hit CUDA's 65,535 gridDim.y limit, the last tile first.
"""
from __future__ import annotations

import math

import torch

from ..states import PAGE

try:
    import triton
    import triton.language as tl

    from . import gpu
    from .attention import _attend_full, _attend_source, _config
except ImportError:  # pragma: no cover - CPU environments without Triton still run attention_tree_ref
    triton = None
    tl = None


if triton is not None:
    _INF_IDX = tl.constexpr(2147483647)

    @triton.jit
    def _attend_span_live(
        acc, m_i, l_i, q, qlo, qhi, mq, K, V, hk, scale_log2, sk_t, sk_h, sv_t, sv_h, offs_d,
        D: tl.constexpr, BLOCK_N: tl.constexpr,
    ):
        """One live span [qlo, qhi) per query: the tile's key range in three parts, the blocks before every query's
        own start masked, then the whole blocks every query sees in full (unmasked), then the rest masked."""
        active = mq & (qhi > qlo)
        lo = tl.min(tl.where(active, qlo, _INF_IDX), axis=0)
        hi = tl.max(tl.where(active, qhi, 0), axis=0)
        every = tl.max(tl.where(mq & (qhi <= qlo), 1, 0), axis=0) == 0
        f0 = tl.max(tl.where(mq, qlo, 0), axis=0)
        f1 = tl.min(tl.where(mq, qhi, _INF_IDX), axis=0)
        n_full = tl.where(every & (f1 > f0), (f1 - f0) // BLOCK_N, 0)
        f0 = tl.where(n_full > 0, f0, hi)
        f1 = f0 + n_full * BLOCK_N
        acc, m_i, l_i = _attend_source(acc, m_i, l_i, q, qlo, qlo, qlo, qlo, qlo, qhi, K, V, K, K, K, K, lo, f0, hk,
                                       sk_t, sk_h, sv_t, sv_h, scale_log2, 0, offs_d, offs_d, D, BLOCK_N,
                                       False, False, False, True)
        acc, m_i, l_i = _attend_full(acc, m_i, l_i, q, K, V, f0, f1, hk, sk_t, sk_h, sv_t, sv_h, scale_log2, offs_d,
                                     offs_d, D, BLOCK_N, False)
        acc, m_i, l_i = _attend_source(acc, m_i, l_i, q, qlo, qlo, qlo, qlo, qlo, qhi, K, V, K, K, K, K, f1, hi, hk,
                                       sk_t, sk_h, sv_t, sv_h, scale_log2, 0, offs_d, offs_d, D, BLOCK_N,
                                       False, False, False, True)
        return acc, m_i, l_i

    @triton.jit
    def _attend_span_paged_tiled(
        acc, m_i, l_i, q, qlo, qhi, mq, K_pool, V_pool, PAGE_TABLE, PT_LEN, MAX_POOL_PAGES,
        hk, scale_log2, sk_t, sk_h, sv_t, sv_h,
        PAGE_SIZE: tl.constexpr, D: tl.constexpr, BLOCK_N: tl.constexpr,
    ):
        """Online softmax over paged Span 0 with strict page-table & pool bounds clamping (main's masked arithmetic)."""
        active = mq & (qhi > qlo)
        tile_lo = tl.min(tl.where(active, qlo, _INF_IDX), axis=0)
        tile_hi = tl.max(tl.where(active, qhi, 0), axis=0)
        offs_d = tl.arange(0, D)
        offs_n_base = tl.arange(0, BLOCK_N)
        for start in range(tile_lo, tile_hi, BLOCK_N):
            offs_n = start + offs_n_base
            mk = offs_n < tile_hi
            safe_kn = tl.where(mk, tl.maximum(offs_n, 0), 0)
            log_pg = safe_kn // PAGE_SIZE
            in_pg = safe_kn % PAGE_SIZE
            pt_ok = mk & (log_pg >= 0) & (log_pg < PT_LEN)
            phys_pg = tl.load(PAGE_TABLE + tl.where(pt_ok, log_pg, 0), mask=pt_ok, other=0)
            phys_ok = pt_ok & (phys_pg >= 0) & (phys_pg < MAX_POOL_PAGES)
            safe_pg = tl.where(phys_ok, phys_pg, 0)
            phys_row = safe_pg.to(tl.int64) * PAGE_SIZE + tl.where(phys_ok, in_pg, 0).to(tl.int64)
            k = tl.load(
                K_pool + phys_row[:, None] * sk_t + hk * sk_h + offs_d[None, :],
                mask=phys_ok[:, None],
                other=0.0,
            )
            s = tl.dot(q, tl.trans(k)) * scale_log2
            vis = (offs_n[None, :] >= qlo[:, None]) & (offs_n[None, :] < qhi[:, None]) & phys_ok[None, :]
            m_new = tl.maximum(m_i, tl.max(tl.where(vis, s, float("-inf")), 1))
            m_safe = tl.where(m_new == float("-inf"), 0.0, m_new)
            p = tl.where(vis, tl.exp2(s - m_safe[:, None]), 0.0)
            alpha = tl.exp2(m_i - m_safe)
            l_i = l_i * alpha + tl.sum(p, 1)
            v = tl.load(
                V_pool + phys_row[:, None] * sv_t + hk * sv_h + offs_d[None, :],
                mask=phys_ok[:, None],
                other=0.0,
            )
            acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)
            m_i = m_new
        return acc, m_i, l_i

    @triton.jit(do_not_specialize=["T", "PT_LEN", "MAX_POOL_PAGES"])
    def _attention_tree_tiled(
        Q, K_live, V_live, K_pool, V_pool, PAGE_TABLE, RANGES, O,
        scale_log2, T, PT_LEN, MAX_POOL_PAGES,
        sq_t, sq_h, skl_t, skl_h, svl_t, svl_h, skp_t, skp_h, svp_t, svp_h, so_t, so_h,
        G: tl.constexpr, D: tl.constexpr, PAGE_SIZE: tl.constexpr,
        BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
        SPAN0_PAGED: tl.constexpr, HAS_SPAN3: tl.constexpr, HAS_SPAN4: tl.constexpr,
    ):
        """Block-tiled 3/4/5-span attention kernel: program (pid_m, h) keeps T on gridDim.x; the last tiles (the leaves,
        which see the most keys) run first."""
        pid_m = tl.num_programs(0) - 1 - tl.program_id(0)
        h = tl.program_id(1)
        hk = h // G
        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_d = tl.arange(0, D)
        mq = offs_m < T
        offs_m64 = offs_m.to(tl.int64)

        q = tl.load(
            Q + offs_m64[:, None] * sq_t + h * sq_h + offs_d[None, :],
            mask=mq[:, None],
            other=0.0,
        )

        lo0 = tl.load(RANGES + 0 * T + offs_m, mask=mq, other=0)
        hi0 = tl.load(RANGES + 1 * T + offs_m, mask=mq, other=0)
        lo1 = tl.load(RANGES + 2 * T + offs_m, mask=mq, other=0)
        hi1 = tl.load(RANGES + 3 * T + offs_m, mask=mq, other=0)
        lo2 = tl.load(RANGES + 4 * T + offs_m, mask=mq, other=0)
        hi2 = tl.load(RANGES + 5 * T + offs_m, mask=mq, other=0)

        acc = tl.zeros([BLOCK_M, D], dtype=tl.float32)
        m_i = tl.full([BLOCK_M], float("-inf"), dtype=tl.float32)
        l_i = tl.zeros([BLOCK_M], dtype=tl.float32)

        if SPAN0_PAGED:
            acc, m_i, l_i = _attend_span_paged_tiled(
                acc, m_i, l_i, q, lo0, hi0, mq, K_pool, V_pool, PAGE_TABLE, PT_LEN, MAX_POOL_PAGES,
                hk, scale_log2, skp_t, skp_h, svp_t, svp_h,
                PAGE_SIZE=PAGE_SIZE, D=D, BLOCK_N=BLOCK_N,
            )
        else:
            acc, m_i, l_i = _attend_span_live(acc, m_i, l_i, q, lo0, hi0, mq, K_live, V_live, hk, scale_log2,
                                              skl_t, skl_h, svl_t, svl_h, offs_d, D=D, BLOCK_N=BLOCK_N)
        acc, m_i, l_i = _attend_span_live(acc, m_i, l_i, q, lo1, hi1, mq, K_live, V_live, hk, scale_log2,
                                          skl_t, skl_h, svl_t, svl_h, offs_d, D=D, BLOCK_N=BLOCK_N)
        acc, m_i, l_i = _attend_span_live(acc, m_i, l_i, q, lo2, hi2, mq, K_live, V_live, hk, scale_log2,
                                          skl_t, skl_h, svl_t, svl_h, offs_d, D=D, BLOCK_N=BLOCK_N)
        if HAS_SPAN3:
            lo3 = tl.load(RANGES + 6 * T + offs_m, mask=mq, other=0)
            hi3 = tl.load(RANGES + 7 * T + offs_m, mask=mq, other=0)
            acc, m_i, l_i = _attend_span_live(acc, m_i, l_i, q, lo3, hi3, mq, K_live, V_live, hk, scale_log2,
                                              skl_t, skl_h, svl_t, svl_h, offs_d, D=D, BLOCK_N=BLOCK_N)
        if HAS_SPAN4:
            lo4 = tl.load(RANGES + 8 * T + offs_m, mask=mq, other=0)
            hi4 = tl.load(RANGES + 9 * T + offs_m, mask=mq, other=0)
            acc, m_i, l_i = _attend_span_live(acc, m_i, l_i, q, lo4, hi4, mq, K_live, V_live, hk, scale_log2,
                                              skl_t, skl_h, svl_t, svl_h, offs_d, D=D, BLOCK_N=BLOCK_N)

        out = acc / tl.where(l_i > 0.0, l_i, 1.0)[:, None]
        tl.store(
            O + offs_m64[:, None] * so_t + h * so_h + offs_d[None, :],
            out.to(O.dtype.element_ty),
            mask=mq[:, None],
        )


def attention_tree_ref(
    q: torch.Tensor,
    k_live: torch.Tensor,
    v_live: torch.Tensor,
    key_ranges: torch.Tensor,
    scale: float | None = None,
    k_pool: torch.Tensor | None = None,
    v_pool: torch.Tensor | None = None,
    page_table: torch.Tensor | None = None,
    page_size: int = PAGE,
) -> torch.Tensor:
    """Exact PyTorch reference for N-span paged/live prefix-tree attention (works on CPU & GPU)."""
    T, H_q, D = q.shape
    H_kv = k_live.shape[1]
    if H_q % H_kv != 0:
        raise ValueError(f"H_q={H_q} must be a multiple of H_kv={H_kv}")
    G = H_q // H_kv
    if scale is None:
        scale = D ** -0.5
    num_spans = key_ranges.shape[0] // 2
    span0_paged = k_pool is not None and v_pool is not None and page_table is not None

    out = torch.zeros(q.shape, dtype=q.dtype, device=q.device)
    ranges_cpu = key_ranges.detach().cpu().numpy()
    pt_cpu = page_table.detach().cpu() if page_table is not None else None
    max_pool_pages = (k_pool.shape[0] // page_size) if span0_paged else 0

    for t in range(T):
        k_chunks = []
        v_chunks = []
        for s in range(num_spans):
            lo = int(ranges_cpu[2 * s, t])
            hi = int(ranges_cpu[2 * s + 1, t])
            if hi <= lo:
                continue
            if s == 0 and span0_paged:
                log_pos = torch.arange(lo, hi, dtype=torch.long)
                log_pg = log_pos // page_size
                valid = (log_pg >= 0) & (log_pg < pt_cpu.numel())
                if not bool(valid.all()):
                    log_pos = log_pos[valid]
                    log_pg = log_pg[valid]
                if log_pos.numel() == 0:
                    continue
                phys_pg = pt_cpu[log_pg].long()
                pok = (phys_pg >= 0) & (phys_pg < max_pool_pages)
                if not bool(pok.all()):
                    log_pos = log_pos[pok]
                    phys_pg = phys_pg[pok]
                if log_pos.numel() == 0:
                    continue
                phys_rows = (phys_pg * page_size + (log_pos % page_size)).to(k_pool.device)
                k_chunks.append(k_pool.index_select(0, phys_rows))
                v_chunks.append(v_pool.index_select(0, phys_rows))
            else:
                k_chunks.append(k_live[lo:hi])
                v_chunks.append(v_live[lo:hi])
        if not k_chunks:
            continue
        k_cat = torch.cat(k_chunks, dim=0)
        v_cat = torch.cat(v_chunks, dim=0)
        if G > 1:
            k_cat = k_cat.repeat_interleave(G, dim=1)
            v_cat = v_cat.repeat_interleave(G, dim=1)
        qt = q[t].float()
        scores = torch.einsum("hd,shd->hs", qt, k_cat.float()) * scale
        probs = torch.softmax(scores, dim=-1)
        ot = torch.einsum("hs,shd->hd", probs, v_cat.float())
        out[t] = ot.to(q.dtype)
    return out


def attention_tree(
    q: torch.Tensor,
    k_live: torch.Tensor,
    v_live: torch.Tensor,
    key_ranges: torch.Tensor,
    scale: float | None = None,
    k_pool: torch.Tensor | None = None,
    v_pool: torch.Tensor | None = None,
    page_table: torch.Tensor | None = None,
    page_size: int = PAGE,
) -> torch.Tensor:
    """3/4/5-span paged/live attention dispatcher: TensorCore-tiled Triton on CUDA, exact reference elsewhere."""
    T, H_q, D = q.shape
    H_kv = k_live.shape[1]
    if H_q % H_kv != 0:
        raise ValueError(f"H_q={H_q} must be a multiple of H_kv={H_kv}")
    if scale is None:
        scale = D ** -0.5
    span0_paged = k_pool is not None and v_pool is not None and page_table is not None

    if (
        triton is not None
        and q.is_cuda
        and T > 0
        and key_ranges.shape[0] in (6, 8, 10)
        and (D & (D - 1)) == 0
        and D in (64, 128, 256)
    ):
        q_c = q if q.stride(-1) == 1 else q.contiguous()
        kl_c = k_live if k_live.stride(-1) == 1 else k_live.contiguous()
        vl_c = v_live if v_live.stride(-1) == 1 else v_live.contiguous()
        kp_c = (k_pool if k_pool.stride(-1) == 1 else k_pool.contiguous()) if span0_paged else kl_c
        vp_c = (v_pool if v_pool.stride(-1) == 1 else v_pool.contiguous()) if span0_paged else vl_c
        pt = (
            page_table.contiguous().to(dtype=torch.int32, device=q_c.device)
            if span0_paged
            else torch.empty(1, dtype=torch.int32, device=q_c.device)
        )
        pt_len = int(pt.numel()) if span0_paged else 0
        max_pool_pages = int(kp_c.shape[0] // page_size) if span0_paged else 0
        ranges_c = key_ranges.contiguous().to(dtype=torch.int32, device=q_c.device)
        if ranges_c.shape[0] < 10:   # a 3- or 4-span plan runs as 5 spans, the others empty (no keys: the same bits), so
            # the kernel has the one form the graphs run, and a round no graph takes compiles nothing new
            ranges_c = torch.cat([ranges_c, ranges_c.new_zeros((10 - ranges_c.shape[0], T))])
        o = torch.empty(q_c.shape, dtype=q_c.dtype, device=q_c.device)
        scale_log2 = float(scale) * (1.0 / math.log(2.0))
        cfg = _config(q_c.device, q_c.dtype, D)   # main's tiles for this card, dtype and head size
        has_span3 = ranges_c.shape[0] >= 8
        grid = (triton.cdiv(T, cfg["BLOCK_M"]), H_q)
        _attention_tree_tiled[grid](
            q_c, kl_c, vl_c, kp_c, vp_c, pt, ranges_c, o,
            scale_log2, T, pt_len, max_pool_pages,
            q_c.stride(0), q_c.stride(1),
            kl_c.stride(0), kl_c.stride(1),
            vl_c.stride(0), vl_c.stride(1),
            kp_c.stride(0), kp_c.stride(1),
            vp_c.stride(0), vp_c.stride(1),
            o.stride(0), o.stride(1),
            G=H_q // H_kv, D=D, PAGE_SIZE=page_size,
            BLOCK_M=cfg["BLOCK_M"], BLOCK_N=cfg["BLOCK_N"],
            SPAN0_PAGED=span0_paged, HAS_SPAN3=has_span3, HAS_SPAN4=ranges_c.shape[0] == 10,
            num_warps=cfg["num_warps"], num_stages=cfg["num_stages"], **gpu.SAME_BITS,
            **({"waves_per_eu": cfg["waves_per_eu"]} if "waves_per_eu" in cfg else {}),
        )
        return o

    return attention_tree_ref(
        q, k_live, v_live, key_ranges, scale=scale,
        k_pool=k_pool, v_pool=v_pool, page_table=page_table, page_size=page_size,
    )

# SPDX-License-Identifier: Apache-2.0
