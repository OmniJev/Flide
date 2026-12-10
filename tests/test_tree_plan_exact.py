"""Exact equivalence of 3-level & 4-level TreePlan (causal attention + GDN parent lineage + 0 us single bypass)."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from flide.kernels.attention_tree import attention_tree, attention_tree_ref
from flide.kernels.gdn_tree import gdn_tree_forward, gdn_tree_forward_ref
from flide.runtime.tree_plan import TreeRequest, build_tree_plan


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

# SPDX-License-Identifier: Apache-2.0
