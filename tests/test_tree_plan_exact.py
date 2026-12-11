"""Exact equivalence of 3-level & 4-level TreePlan (causal attention + GDN parent lineage + 0 us single bypass)."""
from __future__ import annotations

import numpy as np
import types

import pytest
import torch
import torch.nn.functional as F

from flide.kernels.attention_tree import attention_tree, attention_tree_ref
from flide.kernels.gdn_tree import gdn_tree_forward, gdn_tree_forward_ref, gdn_tree_level_static
from flide.runtime.tree_plan import PackedTokenTracker, TreeRequest, build_tree_plan, hash_blocks


def _toks(seed: int, n: int) -> list[int]:
    return np.random.default_rng(seed).integers(10, 5000, size=n, dtype=np.int32).tolist()


def _dense_causal_attention(q, k, v, scale):
    """Exact isolated single-sequence causal attention ground truth."""
    T, H_q, D = q.shape
    H_kv = k.shape[1]
    G = H_q // H_kv
    k_exp = k.repeat_interleave(G, dim=1)
    v_exp = v.repeat_interleave(G, dim=1)
    scores = torch.einsum("thd,shd->hts", q.float(), k_exp.float()) * scale
    mask = torch.triu(torch.ones(T, T, dtype=torch.bool, device=q.device), diagonal=1)
    scores = scores.masked_fill(mask.unsqueeze(0), float("-inf"))
    probs = torch.softmax(scores, dim=-1)
    return torch.einsum("hts,shd->thd", probs, v_exp.float()).to(q.dtype)


def _dense_gdn(q, k, v, g, beta, scale):
    """Exact isolated sequential Gated DeltaNet ground truth."""
    T, H_k, K = q.shape
    H_v, V = v.shape[1], v.shape[2]
    group = H_v // H_k
    state = torch.zeros(H_v, K, V, dtype=torch.float32)
    out = torch.empty_like(v)
    for t in range(T):
        qt = q[t].float().repeat_interleave(group, dim=0)
        kt = k[t].float().repeat_interleave(group, dim=0)
        vt = v[t].float()
        state = state * torch.exp(g[t].float())[:, None, None]
        pred = torch.einsum("hk,hkv->hv", kt, state)
        delta = (vt - pred) * beta[t].float()[:, None]
        state = state + torch.einsum("hk,hv->hkv", kt, delta)
        out[t] = (torch.einsum("hk,hkv->hv", qt, state) * scale).to(v.dtype)
    return out, state


def test_single_request_zero_us_bypass():
    req = TreeRequest(prefix=_toks(1, 137), suffixes=[_toks(2, 19), _toks(3, 23)])
    plan = build_tree_plan([req], page_size=64, max_depth=3)
    assert plan.bypassed is True
    assert plan.packed_tokens == 137 + 19 + 23
    assert plan.raw_tokens == plan.packed_tokens
    assert plan.key_ranges.shape == (6, plan.packed_tokens)
    assert plan.levels[-1].is_leaf_level is True
    assert np.all(plan.levels[-1].write_state_slots == -1)


def test_3level_tree_attention_and_gdn_match_isolated_exact():
    # L0 shared rubric (128 tok) -> L1 doc A (90 tok, non-64-aligned remainder!) / doc B (75 tok) -> L2 2 branches each.
    rubric = _toks(10, 128)
    doc_a = rubric + _toks(11, 90)
    doc_b = rubric + _toks(12, 75)
    reqs = [
        TreeRequest(prefix=doc_a, suffixes=[_toks(21, 12), _toks(22, 15)]),
        TreeRequest(prefix=doc_b, suffixes=[_toks(23, 10), _toks(24, 14)]),
    ]
    plan = build_tree_plan(reqs, page_size=64, max_depth=3)
    assert plan.bypassed is False
    # Shared 128-token rubric computed once instead of twice.
    assert plan.raw_tokens - plan.packed_tokens == 128
    assert plan.key_ranges.shape == (6, plan.packed_tokens)
    assert np.all(plan.levels[-1].write_state_slots == -1)   # zero leaf GDN writeback

    # Deterministic token-indexed embeddings so shared tokens get identical Q/K/V/g/beta in tree & isolated runs.
    torch.manual_seed(7)
    vocab = 5050
    H_q, H_kv, D = 4, 2, 16
    H_k, H_v, K, V = 2, 4, 16, 16
    emb_q = torch.randn(vocab, H_q, D)
    emb_k = torch.randn(vocab, H_kv, D)
    emb_v = torch.randn(vocab, H_kv, D)

    tok_ids = torch.as_tensor(plan.input_ids, dtype=torch.long)
    out_tree_attn = attention_tree(emb_q[tok_ids], emb_k[tok_ids], emb_v[tok_ids], torch.as_tensor(plan.key_ranges))

    # GDN tensors
    gdn_q = F.normalize(torch.randn(vocab, H_k, K), dim=-1)
    gdn_k = F.normalize(torch.randn(vocab, H_k, K), dim=-1)
    gdn_v = torch.randn(vocab, H_v, V)
    gdn_g = -torch.rand(vocab, H_v) * 0.2
    gdn_b = torch.sigmoid(torch.randn(vocab, H_v))

    out_tree_gdn, states, snaps = gdn_tree_forward(
        gdn_q[tok_ids], gdn_k[tok_ids], gdn_v[tok_ids], gdn_g[tok_ids], gdn_b[tok_ids],
        plan, snapshot_every=64, mark_dtype="fp32",
    )
    assert states.shape[0] == plan.num_state_slots
    assert len(snaps) >= 2   # rubric (128 tok) emits snapshots at 64 & 128

    # Compare every single branch readout against isolated sequential execution!
    for ri, req in enumerate(reqs):
        for bi, suf in enumerate(req.suffixes):
            full_seq = torch.tensor(list(req.prefix) + list(suf), dtype=torch.long)
            iso_attn = _dense_causal_attention(emb_q[full_seq], emb_k[full_seq], emb_v[full_seq], D ** -0.5)
            iso_gdn, _ = _dense_gdn(gdn_q[full_seq], gdn_k[full_seq], gdn_v[full_seq], gdn_g[full_seq], gdn_b[full_seq], K ** -0.5)

            leaf_node = plan.nodes[plan.branch_node_ids[ri][bi]]
            tree_br_attn = out_tree_attn[leaf_node.stream_lo : leaf_node.stream_hi]
            tree_br_gdn = out_tree_gdn[leaf_node.stream_lo : leaf_node.stream_hi]

            assert torch.allclose(tree_br_attn, iso_attn[-len(suf) :], atol=1e-5, rtol=1e-5)
            assert torch.allclose(tree_br_gdn, iso_gdn[-len(suf) :], atol=1e-5, rtol=1e-5)
            assert plan.positions[leaf_node.stream_lo : leaf_node.stream_hi].tolist() == list(
                range(len(req.prefix), len(req.prefix) + len(suf))
            )


def test_4level_tree_exact_equivalence():
    # L0 (64) -> L1 (64) -> L2 (70, non-aligned remainder) -> L3 branches
    l0 = _toks(1, 64)
    l1_a = l0 + _toks(2, 64)
    l1_b = l0 + _toks(3, 64)
    reqs = [
        TreeRequest(prefix=l1_a + _toks(4, 70), suffixes=[_toks(8, 8)]),
        TreeRequest(prefix=l1_a + _toks(5, 66), suffixes=[_toks(9, 8)]),
        TreeRequest(prefix=l1_b + _toks(6, 72), suffixes=[_toks(10, 8)]),
    ]
    plan = build_tree_plan(reqs, page_size=64, max_depth=4)
    assert plan.key_ranges.shape == (8, plan.packed_tokens)
    assert len(plan.levels) == 4

    torch.manual_seed(13)
    vocab = 5050
    q_t = torch.randn(vocab, 4, 16)
    k_t = torch.randn(vocab, 2, 16)
    v_t = torch.randn(vocab, 2, 16)
    ids = torch.as_tensor(plan.input_ids, dtype=torch.long)
    tree_out = attention_tree_ref(q_t[ids], k_t[ids], v_t[ids], torch.as_tensor(plan.key_ranges))

    for ri, req in enumerate(reqs):
        full = torch.tensor(list(req.prefix) + list(req.suffixes[0]), dtype=torch.long)
        iso = _dense_causal_attention(q_t[full], k_t[full], v_t[full], 16 ** -0.5)
        leaf = plan.nodes[plan.branch_node_ids[ri][0]]
        assert torch.allclose(tree_out[leaf.stream_lo : leaf.stream_hi], iso[-8:], atol=1e-5, rtol=1e-5)


def test_paged_span0_noncontiguous_pages_match_dense():
    # Verify Span 0 reading from non-contiguous physical pages [5, 2] (page 0 is dump page!) matches dense attention.
    torch.manual_seed(3)
    page_size = 64
    H_q, H_kv, D = 4, 2, 16
    cached_len = 128
    live_len = 24
    k_full = torch.randn(cached_len + live_len, H_kv, D)
    v_full = torch.randn(cached_len + live_len, H_kv, D)
    q_live = torch.randn(live_len, H_q, D)

    k_pool = torch.zeros((8 * page_size, H_kv, D))
    v_pool = torch.zeros((8 * page_size, H_kv, D))
    # Place logical page 0 -> physical page 5, logical page 1 -> physical page 2; fill dump page 0 with NaNs/junk!
    k_pool[:page_size].fill_(999.0)
    v_pool[:page_size].fill_(999.0)
    k_pool[5 * page_size : 6 * page_size] = k_full[:page_size]
    v_pool[5 * page_size : 6 * page_size] = v_full[:page_size]
    k_pool[2 * page_size : 3 * page_size] = k_full[page_size : 2 * page_size]
    v_pool[2 * page_size : 3 * page_size] = v_full[page_size : 2 * page_size]
    page_table = torch.tensor([5, 2], dtype=torch.int32)

    ranges = torch.zeros((6, live_len), dtype=torch.int32)
    ranges[0, :] = 0
    ranges[1, :] = cached_len
    ranges[2, :] = 0
    ranges[3, :] = torch.arange(1, live_len + 1, dtype=torch.int32)

    paged_out = attention_tree_ref(
        q_live, k_full[cached_len:], v_full[cached_len:], ranges,
        k_pool=k_pool, v_pool=v_pool, page_table=page_table, page_size=page_size,
    )
    q_full = torch.cat([torch.zeros(cached_len, H_q, D), q_live], dim=0)
    dense_out = _dense_causal_attention(q_full, k_full, v_full, D ** -0.5)[cached_len:]
    assert torch.allclose(paged_out, dense_out, atol=1e-5, rtol=1e-5)


def test_tree_plan_cached_span0_heterogeneous_page_tables_and_3span_cap():
    # Two requests resuming from DIFFERENT cached page tables ([5] and [7, 2]) in one round!
    p_a = _toks(50, 64) + _toks(51, 30)   # start=64 (1 cached page: [5]), 30 live prefix tok
    p_b = _toks(60, 128) + _toks(61, 20)  # start=128 (2 cached pages: [7, 2]), 20 live prefix tok
    reqs = [
        TreeRequest(prefix=p_a, suffixes=[_toks(70, 10)], start=64, cached_pages=[5]),
        TreeRequest(prefix=p_b, suffixes=[_toks(71, 12)], start=128, cached_pages=[7, 2]),
    ]
    plan = build_tree_plan(reqs, page_size=64, max_depth=3)
    assert plan.has_cached_span0 is True
    assert plan.key_ranges.shape == (6, plan.packed_tokens)
    assert plan.page_table.tolist() == [5, 7, 2]

    # Request A branch sees Span 0 = [0, 64) -> page [5]; Request B branch sees Span 0 = [64, 192) -> pages [7, 2].
    br_a = plan.nodes[plan.branch_node_ids[0][0]]
    br_b = plan.nodes[plan.branch_node_ids[1][0]]
    assert plan.key_ranges[0, br_a.stream_lo] == 0 and plan.key_ranges[1, br_a.stream_lo] == 64
    assert plan.key_ranges[0, br_b.stream_lo] == 64 and plan.key_ranges[1, br_b.stream_lo] == 192

    # Verify exact attention equivalence against dense ground truth using concatenated page_table!
    torch.manual_seed(42)
    vocab = 5050
    H_q, H_kv, D = 4, 2, 16
    emb_q = torch.randn(vocab, H_q, D)
    emb_k = torch.randn(vocab, H_kv, D)
    emb_v = torch.randn(vocab, H_kv, D)

    k_pool = torch.zeros(10 * 64, H_kv, D)
    v_pool = torch.zeros(10 * 64, H_kv, D)
    k_pool[:64].fill_(999.0)   # poison dump page 0
    k_pool[5 * 64 : 6 * 64] = emb_k[torch.tensor(p_a[:64])]
    v_pool[5 * 64 : 6 * 64] = emb_v[torch.tensor(p_a[:64])]
    k_pool[7 * 64 : 8 * 64] = emb_k[torch.tensor(p_b[:64])]
    v_pool[7 * 64 : 8 * 64] = emb_v[torch.tensor(p_b[:64])]
    k_pool[2 * 64 : 3 * 64] = emb_k[torch.tensor(p_b[64:128])]
    v_pool[2 * 64 : 3 * 64] = emb_v[torch.tensor(p_b[64:128])]

    live_ids = torch.as_tensor(plan.input_ids, dtype=torch.long)
    out = attention_tree_ref(
        emb_q[live_ids], emb_k[live_ids], emb_v[live_ids],
        torch.as_tensor(plan.key_ranges),
        k_pool=k_pool, v_pool=v_pool,
        page_table=torch.as_tensor(plan.page_table),
        page_size=64,
    )
    for ri, req in enumerate(reqs):
        full = torch.tensor(list(req.prefix) + list(req.suffixes[0]), dtype=torch.long)
        iso = _dense_causal_attention(emb_q[full], emb_k[full], emb_v[full], D ** -0.5)
        leaf = plan.nodes[plan.branch_node_ids[ri][0]]
        assert torch.allclose(out[leaf.stream_lo : leaf.stream_hi], iso[-len(req.suffixes[0]) :], atol=1e-5, rtol=1e-5)

def _seq_toks(base: int, n: int) -> list[int]:
    return list(range(base, base + n))


def _rand_toks(seed: int, n: int) -> list[int]:
    return np.random.default_rng(seed).integers(10, 4000, size=n, dtype=np.int32).tolist()


def test_b6_mixed_cached_and_uncached_w4_preserves_dedup():
    rubric = _seq_toks(100, 4096)
    reqs = [
        TreeRequest(
            prefix=_seq_toks(50000, 512),
            suffixes=[_seq_toks(60000, 32)],
            start=256,
            cached_pages=(1, 2, 3, 4),
        )
    ]
    for i in range(8):
        reqs.append(
            TreeRequest(
                prefix=rubric + _seq_toks(70000 + i * 2000, 1024),
                suffixes=[_seq_toks(90000 + i * 100 + b * 50, 48) for b in range(5)],
            )
        )
    plan = build_tree_plan(reqs, page_size=64, max_depth=3)
    assert plan.has_cached_span0 is True
    assert plan.max_depth == 4
    assert plan.key_ranges.shape == (8, plan.packed_tokens)
    assert plan.packed_tokens < 16384, f"mixed cached+W4 lost dedup: {plan.packed_tokens} / {plan.raw_tokens}"
    assert plan.dedup_ratio > 2.5


def test_sf2_attention_tree_and_gdn_tree_validation_and_absolute_snapshots():
    q = torch.randn(4, 5, 64)
    k = torch.randn(4, 2, 64)
    v = torch.randn(4, 2, 64)
    kr = torch.zeros(6, 4, dtype=torch.int32)
    with pytest.raises(ValueError, match="multiple"):
        attention_tree(q, k, v, kr)

    # GDN tree snapshot_every aligns to absolute token position (node.pos_start + local_step).
    req = TreeRequest(prefix=_seq_toks(1, 20), suffixes=[_seq_toks(100, 4)], start=6, cached_pages=(1, 2, 3))
    tp = build_tree_plan([req], page_size=2, max_depth=3)
    T = tp.packed_tokens
    qg = torch.randn(T, 2, 4)
    kg = torch.randn(T, 2, 4)
    vg = torch.randn(T, 2, 4)
    gg = -torch.rand(T, 2) * 0.1
    bg = torch.sigmoid(torch.randn(T, 2))
    _, _, snaps = gdn_tree_forward_ref(qg, kg, vg, gg, bg, tp, snapshot_every=8)
    # pos_start=6, length=14 -> absolute positions 7..20 -> multiples of 8 are 8 and 16!
    snap_positions = sorted(pos for _, pos in snaps.keys())
    assert snap_positions == [8, 16]


def test_sf6_packed_token_tracker_uses_media_keys_and_tensor_positions():
    p1 = types.SimpleNamespace(prefix=_seq_toks(1, 128), suffixes=[_seq_toks(900, 8)], media_keys={0: b"imgA"})
    p2 = types.SimpleNamespace(prefix=_seq_toks(1, 128), suffixes=[_seq_toks(900, 8)], media_keys={0: b"imgB"})
    tr = PackedTokenTracker(page_size=64)
    tr.add(p1)
    # Block 0 has different media_keys -> chained hashes diverge at block 0 and block 1 (128 + 8 = 136 tokens)!
    assert tr.added_tokens(p2) == 128 + 8

    # Torch tensor M-RoPE positions convert cleanly without numpy TypeError.
    pos_t = torch.arange(128).unsqueeze(0).expand(3, 128)
    tp = build_tree_plan([TreeRequest(prefix=_seq_toks(1, 128), suffixes=[_seq_toks(9, 4)], positions=pos_t)], page_size=64)
    assert tp.pos3 is not None and tp.pos3.shape == (3, 132)


def test_gdn_tree_level_static_matches_ref_across_multilevel_leaf_skip_and_fp32_bf16_snaps():
    torch.manual_seed(101)
    # 3-level tree: L0 shared rubric (128) -> L1 doc A (70) & doc B (64) -> L2 2 leaves each (with non-64 remainder!).
    rubric = _rand_toks(1, 128)
    reqs = [
        TreeRequest(prefix=rubric + _rand_toks(2, 70), suffixes=[_rand_toks(3, 11), _rand_toks(4, 9)]),
        TreeRequest(prefix=rubric + _rand_toks(5, 64), suffixes=[_rand_toks(6, 13), _rand_toks(7, 7)]),
    ]
    plan = build_tree_plan(reqs, page_size=64, max_depth=3)
    T = plan.packed_tokens
    H_k, H_v, K, V = 2, 4, 16, 16

    q = F.normalize(torch.randn(T, H_k, K), dim=-1)
    k = F.normalize(torch.randn(T, H_k, K), dim=-1)
    v = torch.randn(T, H_v, V)
    g_dec = -torch.rand(T, H_v) * 0.25
    beta = torch.sigmoid(torch.randn(T, H_v))

    # Also test resumed non-zero root state!
    resume_state = torch.randn(H_v, K, V, dtype=torch.float32) * 0.5

    for mark_dtype in ("fp32", "bf16"):
        o_ref, states_ref, snaps_ref = gdn_tree_forward_ref(
            q, k, v, g_dec, beta, plan,
            resume_states={0: resume_state},
            snapshot_every=64,
            mark_dtype=mark_dtype,
        )

        # Run via static padded tensors through gdn_tree_level_static (fixed S_max=16 slots per level!).
        S_max = 16
        o_stat = torch.zeros_like(v)
        # Put sentinel 999.0 in unused h_buf rows to prove leaf skip_writeback (-1) never touches them!
        h_buf = torch.full((32, H_v, K, V), 999.0, dtype=torch.float32)
        resume_slot = 20
        h_buf[resume_slot].copy_(resume_state)

        snap_dt = torch.bfloat16 if mark_dtype == "bf16" else torch.float32
        snap_buf = torch.zeros(16, H_v, K, V, dtype=snap_dt)
        snap_cursor = 0
        snap_map: dict[tuple[int, int], int] = {}

        for lvl in plan.levels:
            cu = torch.zeros(S_max + 1, dtype=torch.int32)
            p_start = torch.zeros(S_max, dtype=torch.int32)
            p_idx = torch.full((S_max,), -1, dtype=torch.int32)
            w_idx = torch.full((S_max,), -1, dtype=torch.int32)
            s_slots = torch.full((S_max, 4), -1, dtype=torch.int32)

            n_s = len(lvl.node_ids)
            cu_abs = lvl.cu_seqlens + lvl.stream_lo
            cu[: n_s + 1] = torch.as_tensor(cu_abs, dtype=torch.int32)
            cu[n_s + 1 :] = int(cu_abs[-1])
            for si, nid in enumerate(lvl.node_ids):
                nd = plan.nodes[nid]
                p_start[si] = int(nd.pos_start)
                ps = int(lvl.parent_state_slots[si])
                p_idx[si] = ps if ps >= 0 else (resume_slot if nid == 0 else -1)
                w_idx[si] = int(lvl.write_state_slots[si])
                if not nd.is_leaf:
                    L_nd = nd.stream_hi - nd.stream_lo
                    k_i = 0
                    for step in range(1, L_nd + 1):
                        abs_pos = nd.pos_start + step
                        if abs_pos % 64 == 0:
                            snap_map[(nid, abs_pos)] = snap_cursor
                            s_slots[si, k_i] = snap_cursor
                            snap_cursor += 1
                            k_i += 1

            gdn_tree_level_static(
                q, k, v, g_dec, beta, o_stat, h_buf,
                cu, p_start, p_idx, w_idx,
                snap_buf=snap_buf if not lvl.is_leaf_level else None,
                snap_slots=s_slots if not lvl.is_leaf_level else None,
                snapshot_every=64 if not lvl.is_leaf_level else 0,
            )

        assert torch.allclose(o_stat, o_ref, atol=1e-6, rtol=1e-6)
        assert torch.allclose(h_buf[: plan.num_state_slots], states_ref, atol=1e-6, rtol=1e-6)
        # Unused h_buf rows (outside 0..num_state_slots-1 and resume_slot) MUST still hold sentinel 999.0!
        assert (h_buf[plan.num_state_slots : resume_slot] == 999.0).all()
        assert (h_buf[resume_slot + 1 :] == 999.0).all()

        # Verify every periodic snapshot matches exact dtype and values!
        assert set(snap_map.keys()) == set(snaps_ref.keys())
        for key_s, s_idx in snap_map.items():
            assert snap_buf[s_idx].dtype == snap_dt
            assert torch.equal(snap_buf[s_idx], snaps_ref[key_s])

    # Also verify zero-token internal pass-through (bos == eos, p_idx >= 0, w_idx >= 0).
    h_pass = torch.zeros(4, H_v, K, V, dtype=torch.float32)
    h_pass[0].copy_(resume_state)
    gdn_tree_level_static(
        q, k, v, g_dec, beta, torch.zeros_like(v), h_pass,
        cu=torch.tensor([0, 0, 0], dtype=torch.int32),
        pos_start=torch.tensor([64, 0], dtype=torch.int32),
        parent_idx=torch.tensor([0, -1], dtype=torch.int32),
        write_idx=torch.tensor([2, -1], dtype=torch.int32),
    )
    assert torch.equal(h_pass[2], resume_state)
    assert (h_pass[3] == 0).all()


def test_single_request_max_depth_2_cached_and_save_mark():
    cached_req = TreeRequest(prefix=_toks(11, 128), suffixes=[_toks(12, 8)], start=64, cached_pages=[1])
    with pytest.raises(ValueError, match="max_depth >= 3"):
        build_tree_plan([cached_req], page_size=64, max_depth=2)

    mark_req = TreeRequest(prefix=_toks(13, 128), suffixes=[_toks(14, 8)], save_mark=64)
    plan = build_tree_plan([mark_req], page_size=64, max_depth=2)
    assert plan.bypassed is True
    assert plan.max_depth == 3
    assert plan.key_ranges.shape == (6, 136)


def test_multi_request_slices_oversized_block_hashes():
    long_prefix = _toks(21, 128)
    two_block_hashes = hash_blocks(long_prefix, page_size=64)
    assert len(two_block_hashes) == 2
    short_prefix = long_prefix[:64]
    reqs = [
        TreeRequest(prefix=short_prefix, suffixes=[_toks(22, 8)], block_hashes=two_block_hashes),
        TreeRequest(prefix=short_prefix, suffixes=[_toks(23, 6)], block_hashes=two_block_hashes),
    ]
    plan = build_tree_plan(reqs, page_size=64, max_depth=3)
    assert plan.packed_tokens == 64 + 8 + 6
    assert len(plan.branch_node_ids) == 2


def test_attention_tree_ref_masks_oob_page_table_without_dump_page_leak():
    torch.manual_seed(77)
    page_size = 64
    H_q, H_kv, D = 2, 2, 64
    scale = D ** -0.5
    q = torch.randn(2, H_q, D)
    k_live = torch.randn(2, H_kv, D)
    v_live = torch.randn(2, H_kv, D)

    k_pool = torch.randn(3 * page_size, H_kv, D)
    v_pool = torch.randn(3 * page_size, H_kv, D)
    # Poison dump page 0 and last page 2 so any clamping leaks immediately.
    k_pool[:page_size] = 1e4
    v_pool[:page_size] = 1e6
    k_pool[2 * page_size :] = -1e4
    v_pool[2 * page_size :] = -1e6

    # Logical page 0 -> -1 (OOB), logical page 1 -> 99 (OOB), logical page 2 -> 1 (valid).
    page_table = torch.tensor([-1, 99, 1], dtype=torch.int32)
    key_ranges = torch.tensor(
        [[0, 0], [3 * page_size, 2 * page_size], [0, 0], [0, 0], [0, 0], [0, 0]],
        dtype=torch.int32,
    )
    out = attention_tree_ref(
        q, k_live, v_live, key_ranges, scale=scale,
        k_pool=k_pool, v_pool=v_pool, page_table=page_table, page_size=page_size,
    )
    # Token 0 sees only physical page 1; token 1 sees only OOB pages so outputs exact zero.
    k_valid = k_pool[page_size : 2 * page_size]
    v_valid = v_pool[page_size : 2 * page_size]
    expected_0 = torch.einsum(
        "hs,shd->hd",
        torch.softmax(torch.einsum("hd,shd->hs", q[0], k_valid) * scale, dim=-1),
        v_valid,
    )
    assert torch.allclose(out[0], expected_0, atol=1e-6, rtol=1e-6)
    assert torch.equal(out[1], torch.zeros_like(out[1]))

    # Empty pool (max_pool_pages == 0) must mask all paged positions instead of crashing.
    empty_pool = torch.empty(0, H_kv, D)
    out_empty = attention_tree_ref(
        q, k_live, v_live, key_ranges, scale=scale,
        k_pool=empty_pool, v_pool=empty_pool, page_table=torch.tensor([0, 1, 2], dtype=torch.int32),
        page_size=page_size,
    )
    assert torch.equal(out_empty, torch.zeros_like(out_empty))

    if torch.cuda.is_available():
        q_c = q.cuda().to(torch.bfloat16)
        kl_c = k_live.cuda().to(torch.bfloat16)
        vl_c = v_live.cuda().to(torch.bfloat16)
        kp_c = k_pool.cuda().to(torch.bfloat16)
        vp_c = v_pool.cuda().to(torch.bfloat16)
        kr_c = key_ranges.cuda()
        pt_c = page_table.cuda()
        out_c = attention_tree(
            q_c, kl_c, vl_c, kr_c, scale=scale,
            k_pool=kp_c, v_pool=vp_c, page_table=pt_c, page_size=page_size,
        )
        ref_c = attention_tree_ref(
            q_c, kl_c, vl_c, kr_c, scale=scale,
            k_pool=kp_c, v_pool=vp_c, page_table=pt_c, page_size=page_size,
        )
        assert torch.allclose(out_c.float(), ref_c.float(), atol=1e-2, rtol=1e-2)


# SPDX-License-Identifier: Apache-2.0
