"""Isolated multi-level tree Gated DeltaNet forward with periodic mid-loop snapshots for --experimental-prefix-tree.

Placed in a dedicated module (leaving kernels/gdn.py and kernels/gdn_sm90.py 100% untouched!) so Triton kernel
line-number keys in Flide's precompiled bundles never shift and default execution paths remain bit-identical.

Key properties:
  - Tiles V_DIM across programs (`BV = 32` when `V_DIM >= 64`) to keep Qwen3.5 `K=128, V=128` FP32 state tiles in
    registers without spilling.
  - Supports read-only parent slot indexing (`PARENT_IDX`), zero-token internal pass-through (always writes `H_buf[w]`
    when `w >= 0` even if `T == 0`), and zero leaf writeback (`WRITE_IDX[slot] < 0`).
  - Supports `PERIODIC_SNAPSHOT: tl.constexpr` with dynamic `SNAP_STRIDE` bounds checking (no hardcoded 64-slot limit)
    and dead-code elimination when `PERIODIC_SNAPSHOT=False`.
"""
from __future__ import annotations

from typing import Any

import torch

try:
    import triton
    import triton.language as tl
except ImportError:  # pragma: no cover - CPU environments without Triton still run gdn_tree_forward_ref
    triton = None
    tl = None


if triton is not None:

    @triton.jit
    def _gdn_tree_slot_kernel(
        Q, K, V, G_decay, Beta, O,
        H_buf, SNAP_buf,
        CU, POS_START, PARENT_IDX, WRITE_IDX, SNAP_SLOTS,
        scale, SNAP_STRIDE,
        H: tl.constexpr, HV: tl.constexpr, K_DIM: tl.constexpr, V_DIM: tl.constexpr,
        BV: tl.constexpr, SNAP_EVERY: tl.constexpr, PERIODIC_SNAPSHOT: tl.constexpr,
    ):
        """Per-(slot, head, v_tile) GDN recurrence with parent read, leaf skip-writeback, and bounds-checked snapshots."""
        slot = tl.program_id(0)
        i_h = tl.program_id(1)
        i_v = tl.program_id(2)

        bos = tl.load(CU + slot).to(tl.int32)
        eos = tl.load(CU + slot + 1).to(tl.int32)
        pos_start = tl.load(POS_START + slot).to(tl.int32)
        T = eos - bos

        hk = i_h // (HV // H)
        ok = tl.arange(0, K_DIM)
        ov = i_v * BV + tl.arange(0, BV)
        mv = ov < V_DIM

        # Load parent/resume state in float32 (or zero when parent_idx < 0).
        p_idx = tl.load(PARENT_IDX + slot).to(tl.int32)
        state = tl.zeros([K_DIM, BV], dtype=tl.float32)
        if p_idx >= 0:
            p_base = H_buf + (p_idx.to(tl.int64) * HV + i_h) * K_DIM * V_DIM
            state = tl.load(p_base + ok[:, None] * V_DIM + ov[None, :], mask=mv[None, :], other=0.0).to(tl.float32)

        snap_cursor = 0
        if T > 0:
            for step in range(T):
                t = (bos + step).to(tl.int64)
                q_t = tl.load(Q + (t * H + hk) * K_DIM + ok).to(tl.float32)
                k_t = tl.load(K + (t * H + hk) * K_DIM + ok).to(tl.float32)
                v_t = tl.load(V + (t * HV + i_h) * V_DIM + ov, mask=mv, other=0.0).to(tl.float32)
                g_t = tl.load(G_decay + t * HV + i_h).to(tl.float32)
                b_t = tl.load(Beta + t * HV + i_h).to(tl.float32)

                decay = tl.exp(g_t)
                state = state * decay
                pred = tl.sum(k_t[:, None] * state, axis=0)
                delta = (v_t - pred) * b_t
                state = state + k_t[:, None] * delta[None, :]
                out_t = tl.sum(q_t[:, None] * state, axis=0) * scale
                tl.store(O + (t * HV + i_h) * V_DIM + ov, out_t.to(O.dtype.element_ty), mask=mv)

                if PERIODIC_SNAPSHOT:
                    if (pos_start + step + 1) % SNAP_EVERY == 0:
                        if snap_cursor < SNAP_STRIDE:
                            s_slot = tl.load(SNAP_SLOTS + slot.to(tl.int64) * SNAP_STRIDE + snap_cursor).to(tl.int32)
                            if s_slot >= 0:
                                s_base = SNAP_buf + (s_slot.to(tl.int64) * HV + i_h) * K_DIM * V_DIM
                                tl.store(
                                    s_base + ok[:, None] * V_DIM + ov[None, :],
                                    state.to(SNAP_buf.dtype.element_ty),
                                    mask=mv[None, :],
                                )
                        snap_cursor += 1

        # Always propagate state when w_idx >= 0 (even when T == 0 for a fully cached internal node).
        # Leaf branches have w_idx < 0 and skip writeback completely.
        w_idx = tl.load(WRITE_IDX + slot).to(tl.int32)
        if w_idx >= 0:
            w_base = H_buf + (w_idx.to(tl.int64) * HV + i_h) * K_DIM * V_DIM
            tl.store(
                w_base + ok[:, None] * V_DIM + ov[None, :],
                state.to(H_buf.dtype.element_ty),
                mask=mv[None, :],
            )


def gdn_tree_forward_ref(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    plan: Any,
    scale: float | None = None,
    resume_states: dict[int, torch.Tensor] | None = None,
    snapshot_every: int = 0,
    mark_dtype: str = "fp32",
) -> tuple[torch.Tensor, torch.Tensor, dict[tuple[int, int], torch.Tensor]]:
    """Exact PyTorch reference for multi-level TreePlan Gated DeltaNet (CPU & GPU)."""
    T, H_k, K = q.shape
    H_v, V = v.shape[1], v.shape[2]
    if H_v % H_k != 0:
        raise ValueError(f"H_v={H_v} must be a multiple of H_k={H_k}")
    group = H_v // H_k
    if scale is None:
        scale = K ** -0.5

    snap_dt = torch.bfloat16 if mark_dtype == "bf16" else torch.float32
    o = torch.empty(v.shape, dtype=v.dtype, device=v.device)
    state_slots = torch.zeros(max(1, plan.num_state_slots), H_v, K, V, device=v.device, dtype=torch.float32)
    snapshots: dict[tuple[int, int], torch.Tensor] = {}
    resume_map = resume_states or {}

    for lvl in plan.levels:
        for slot_i, nid in enumerate(lvl.node_ids):
            node = plan.nodes[nid]
            p_slot = int(lvl.parent_state_slots[slot_i])
            w_slot = int(lvl.write_state_slots[slot_i])
            if p_slot >= 0:
                state = state_slots[p_slot].clone()
            elif nid in resume_map:
                state = resume_map[nid].float().to(v.device).clone()
            else:
                state = torch.zeros(H_v, K, V, device=v.device, dtype=torch.float32)

            lo, hi = node.stream_lo, node.stream_hi
            for local_step, t in enumerate(range(lo, hi), start=1):
                qt = q[t].float()
                kt = k[t].float()
                if group > 1:
                    qt = qt.repeat_interleave(group, dim=0)
                    kt = kt.repeat_interleave(group, dim=0)
                vt = v[t].float()
                decay = torch.exp(g[t].float())[:, None, None]
                bt = beta[t].float()[:, None]

                state = state * decay
                pred = torch.einsum("hk,hkv->hv", kt, state)
                delta = (vt - pred) * bt
                state = state + torch.einsum("hk,hv->hkv", kt, delta)
                ot = torch.einsum("hk,hkv->hv", qt, state) * scale
                o[t] = ot.to(v.dtype)

                if snapshot_every > 0 and not node.is_leaf and (node.pos_start + local_step) % snapshot_every == 0:
                    snapshots[(nid, node.pos_start + local_step)] = state.to(snap_dt).clone()

            # Leaf branches have w_slot == -1 and never write state back!
            if w_slot >= 0:
                state_slots[w_slot] = state

    return o, state_slots[: plan.num_state_slots], snapshots


def gdn_tree_forward(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    plan: Any,
    scale: float | None = None,
    resume_states: dict[int, torch.Tensor] | None = None,
    snapshot_every: int = 0,
    mark_dtype: str = "fp32",
) -> tuple[torch.Tensor, torch.Tensor, dict[tuple[int, int], torch.Tensor]]:
    """Multi-level TreePlan GDN dispatcher: V-tiled Triton kernel on CUDA (with resume & snapshots), ref on CPU."""
    T, H_k, K = q.shape
    H_v, V = v.shape[1], v.shape[2]
    if H_v % H_k != 0:
        raise ValueError(f"H_v={H_v} must be a multiple of H_k={H_k}")
    if scale is None:
        scale = K ** -0.5

    if (
        triton is not None
        and q.is_cuda
        and (K & (K - 1)) == 0
        and (V & (V - 1)) == 0
        and K <= 128
        and V <= 128
    ):
        q_c = q.contiguous()
        k_c = k.contiguous()
        v_c = v.contiguous()
        g_c = g.contiguous()
        b_c = beta.contiguous()
        o = torch.empty(v_c.shape, dtype=v_c.dtype, device=v_c.device)

        # Reserve extra tail slots in h_buf for any cached root resume states.
        resume_map = resume_states or {}
        resume_slot_of: dict[int, int] = {}
        n_base = max(1, plan.num_state_slots)
        n_total_h = n_base + len(resume_map)
        h_buf = torch.zeros(n_total_h, H_v, K, V, device=v_c.device, dtype=torch.float32)
        for offset, (nid, st_tensor) in enumerate(resume_map.items()):
            slot = n_base + offset
            h_buf[slot].copy_(st_tensor.float().to(v_c.device))
            resume_slot_of[nid] = slot

        # Pre-allocate snapshot slots for internal nodes when snapshot_every > 0.
        snap_meta: list[tuple[int, int]] = []
        per_level_snap_slots: list[torch.Tensor] = []
        max_snaps_per_slot = 1
        if snapshot_every > 0:
            for lvl in plan.levels:
                for nid in lvl.node_ids:
                    nd = plan.nodes[nid]
                    if not nd.is_leaf:
                        L = nd.stream_hi - nd.stream_lo
                        n_s = sum(1 for st in range(1, L + 1) if (nd.pos_start + st) % snapshot_every == 0)
                        max_snaps_per_slot = max(max_snaps_per_slot, n_s)
            for lvl in plan.levels:
                mat = torch.full((max(1, len(lvl.node_ids)), max_snaps_per_slot), -1, dtype=torch.int32)
                for si, nid in enumerate(lvl.node_ids):
                    nd = plan.nodes[nid]
                    if not nd.is_leaf:
                        L = nd.stream_hi - nd.stream_lo
                        k_i = 0
                        for st in range(1, L + 1):
                            abs_pos = nd.pos_start + st
                            if abs_pos % snapshot_every == 0:
                                s_slot = len(snap_meta)
                                snap_meta.append((nid, abs_pos))
                                mat[si, k_i] = s_slot
                                k_i += 1
                per_level_snap_slots.append(mat.to(v_c.device))

        snap_dt = torch.bfloat16 if mark_dtype == "bf16" else torch.float32
        snap_buf = torch.empty(max(1, len(snap_meta)), H_v, K, V, device=v_c.device, dtype=snap_dt)
        bv = 32 if V >= 64 else V
        n_v_tiles = triton.cdiv(V, bv)

        for lvl_idx, lvl in enumerate(plan.levels):
            n_slots = len(lvl.node_ids)
            if n_slots == 0:
                continue
            cu_abs = torch.as_tensor(lvl.cu_seqlens + lvl.stream_lo, dtype=torch.int32, device=v_c.device)
            pos_starts = torch.tensor(
                [int(plan.nodes[nid].pos_start) for nid in lvl.node_ids],
                dtype=torch.int32,
                device=v_c.device,
            )
            p_list = [
                int(lvl.parent_state_slots[si])
                if int(lvl.parent_state_slots[si]) >= 0
                else resume_slot_of.get(nid, -1)
                for si, nid in enumerate(lvl.node_ids)
            ]
            p_idx = torch.tensor(p_list, dtype=torch.int32, device=v_c.device)
            w_idx = torch.as_tensor(lvl.write_state_slots, dtype=torch.int32, device=v_c.device)
            s_slots = (
                per_level_snap_slots[lvl_idx]
                if snapshot_every > 0
                else torch.full((n_slots, 1), -1, dtype=torch.int32, device=v_c.device)
            )
            use_snap = snapshot_every > 0 and not lvl.is_leaf_level
            _gdn_tree_slot_kernel[(n_slots, H_v, n_v_tiles)](
                q_c, k_c, v_c, g_c, b_c, o,
                h_buf, snap_buf,
                cu_abs, pos_starts, p_idx, w_idx, s_slots,
                scale, max_snaps_per_slot,
                H=H_k, HV=H_v, K_DIM=K, V_DIM=V,
                BV=bv, SNAP_EVERY=max(1, snapshot_every),
                PERIODIC_SNAPSHOT=use_snap,
                num_warps=4,
            )

        snapshots = {key: snap_buf[idx] for idx, key in enumerate(snap_meta)}
        return o, h_buf[: plan.num_state_slots], snapshots

    return gdn_tree_forward_ref(
        q, k, v, g, beta, plan, scale=scale,
        resume_states=resume_states, snapshot_every=snapshot_every, mark_dtype=mark_dtype,
    )


def gdn_tree_level_static(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    o: torch.Tensor,
    h_buf: torch.Tensor,
    cu: torch.Tensor,
    pos_start: torch.Tensor,
    parent_idx: torch.Tensor,
    write_idx: torch.Tensor,
    *,
    scale: float | None = None,
    snap_buf: torch.Tensor | None = None,
    snap_slots: torch.Tensor | None = None,
    snapshot_every: int = 0,
) -> torch.Tensor:
    """CUDA-graph-safe fixed-shape single-level GDN tree recurrence (in-place on static buffers).

    On CUDA, launches `_gdn_tree_slot_kernel` over the fixed static slot count `cu.shape[0] - 1` with ZERO `.item()`
    syncs and ZERO dynamic tensor allocations. Unused/padded slots must be staged with `cu[s] == cu[s+1]`,
    `parent_idx[s] == -1`, `write_idx[s] == -1`, so they exit immediately with zero memory traffic.
    """
    _, H_k, K = q.shape
    H_v, V = v.shape[1], v.shape[2]
    if H_v % H_k != 0:
        raise ValueError(f"H_v={H_v} must be a multiple of H_k={H_k}")
    n_slots = int(cu.shape[0]) - 1
    if n_slots <= 0:
        return o
    if scale is None:
        scale = K ** -0.5

    use_snap = snapshot_every > 0 and snap_buf is not None and snap_slots is not None

    if (
        triton is not None
        and q.is_cuda
        and (K & (K - 1)) == 0
        and (V & (V - 1)) == 0
        and K <= 128
        and V <= 128
    ):
        q_c = q if q.is_contiguous() else q.contiguous()
        k_c = k if k.is_contiguous() else k.contiguous()
        v_c = v if v.is_contiguous() else v.contiguous()
        g_c = g if g.is_contiguous() else g.contiguous()
        b_c = beta if beta.is_contiguous() else beta.contiguous()
        s_buf = snap_buf if use_snap else h_buf
        s_slots = snap_slots if use_snap else parent_idx
        snap_stride = int(snap_slots.shape[1]) if use_snap else 1
        bv = 32 if V >= 64 else V
        n_v_tiles = triton.cdiv(V, bv)
        _gdn_tree_slot_kernel[(n_slots, H_v, n_v_tiles)](
            q_c, k_c, v_c, g_c, b_c, o,
            h_buf, s_buf,
            cu, pos_start, parent_idx, write_idx, s_slots,
            scale, snap_stride,
            H=H_k, HV=H_v, K_DIM=K, V_DIM=V,
            BV=bv, SNAP_EVERY=max(1, int(snapshot_every)),
            PERIODIC_SNAPSHOT=use_snap,
            num_warps=4,
        )
        return o

    # Exact PyTorch CPU / non-Triton fallback (matches _gdn_tree_slot_kernel bit-for-bit in fp32 accumulation).
    group = H_v // H_k
    snap_stride = int(snap_slots.shape[1]) if use_snap else 0
    cu_list = cu.detach().cpu().tolist()
    pos_list = pos_start.detach().cpu().tolist()
    p_list = parent_idx.detach().cpu().tolist()
    w_list = write_idx.detach().cpu().tolist()
    s_mat = snap_slots.detach().cpu().tolist() if use_snap else None

    for slot in range(n_slots):
        bos = int(cu_list[slot])
        eos = int(cu_list[slot + 1])
        p_idx = int(p_list[slot])
        w_idx = int(w_list[slot])
        if eos <= bos and p_idx < 0 and w_idx < 0:
            continue
        if p_idx >= 0:
            state = h_buf[p_idx].float().clone()
        else:
            state = torch.zeros(H_v, K, V, device=v.device, dtype=torch.float32)

        p_start = int(pos_list[slot])
        snap_cursor = 0
        for step in range(max(0, eos - bos)):
            t = bos + step
            qt = q[t].float()
            kt = k[t].float()
            if group > 1:
                qt = qt.repeat_interleave(group, dim=0)
                kt = kt.repeat_interleave(group, dim=0)
            vt = v[t].float()
            decay = torch.exp(g[t].float())[:, None, None]
            bt = beta[t].float()[:, None]

            state = state * decay
            pred = torch.einsum("hk,hkv->hv", kt, state)
            delta = (vt - pred) * bt
            state = state + torch.einsum("hk,hv->hkv", kt, delta)
            ot = torch.einsum("hk,hkv->hv", qt, state) * scale
            o[t] = ot.to(o.dtype)

            if use_snap and (p_start + step + 1) % snapshot_every == 0:
                if snap_cursor < snap_stride:
                    s_slot = int(s_mat[slot][snap_cursor])
                    if s_slot >= 0:
                        snap_buf[s_slot].copy_(state.to(snap_buf.dtype))
                snap_cursor += 1

        if w_idx >= 0:
            h_buf[w_idx].copy_(state.to(h_buf.dtype))
    return o


# SPDX-License-Identifier: Apache-2.0
