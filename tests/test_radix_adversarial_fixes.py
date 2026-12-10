"""Regression tests for every blocking & should-fix finding from flide-adversarial-review."""
from __future__ import annotations

import time
import types

import numpy as np
import pytest
import torch

from flide import settings
from flide.formats.base import FINAL, Plan, Read
from flide.kernels.attention_tree import attention_tree, attention_tree_ref
from flide.kernels.gdn_tree import gdn_tree_forward_ref
from flide.runtime.engine import Engine
from flide.runtime.online import RadixBatcher
from flide.runtime.radix_arena import RadixKVArena, StepPlan
from flide.runtime.session import Entry
from flide.runtime.tree_plan import PackedTokenTracker, TreeRequest, build_tree_plan, hash_blocks


def _toks(base: int, n: int) -> list[int]:
    return list(range(base, base + n))


def test_b1_auto_budget_compat_mode_zero_host_ram_oom():
    t0 = time.perf_counter()
    arena = RadixKVArena(budget_bytes=0, page_size=64)
    arena.budget = 64 * 2**30
    elapsed = time.perf_counter() - t0
    assert elapsed < 0.25, f"auto budget took too long ({elapsed:.3f}s)"
    assert len(arena.free_pages) == 0
    assert arena.max_pages == 0
    assert arena.uses_vmm is False


def test_b2_mid_edge_split_never_returns_pages_dict_or_corrupts_kv():
    arena = RadixKVArena(budget_bytes=1024 * 1024 * 1024, page_size=64)

    def make_kv(length: int):
        return {3: (torch.randn(length, 2, 8), torch.randn(length, 2, 8))}

    def make_state():
        return {"S": {0: torch.randn(4, 8, 8, dtype=torch.float32)}, "conv": {0: [torch.randn(8, 4)]}}

    # Insert p1 (3300 tokens, marks at 2816 and 3072).
    p1 = _toks(1000, 3300)
    arena.insert(Entry(p1, {2816: make_state(), 3072: make_state()}, make_kv(3300)))

    # Insert p2 sharing 2688 tokens, diverging mid-edge with mark at 2560 (lands on split mid node!) and 2816.
    p2 = p1[:2688] + _toks(90000, 412)
    arena.insert(Entry(p2, {2560: make_state(), 2816: make_state()}, make_kv(3100)))

    # Matching a third request sharing 2688 tokens MUST hit 2560 with real layer-3 KV (never {"pages": [...]}!).
    p3 = p1[:2688] + _toks(50000, 400)
    entry, start = arena.match(p3)
    assert start == 2560
    assert entry is not None
    assert 3 in entry.kv and "pages" not in entry.kv
    k3, v3 = entry.kv[3]
    assert k3.shape[0] >= 2560 and v3.shape[0] >= 2560


def test_b2_arena_rows_split_never_degrades_to_pages_dict():
    class _FakeRows:
        def __init__(self, nbytes: int):
            self.rows = [1, 2, 3]
            self.arena_bytes = nbytes
            self.freed = False

        def free(self):
            self.freed = True

    class _FakeStore:
        capacity = 64 * 2**20

    arena = RadixKVArena(budget_bytes=0, page_size=64)
    arena.attach(_FakeStore())
    p1 = _toks(100, 512)
    r1 = _FakeRows(4096)
    arena.insert(Entry(p1, {256: {}, 384: {}}, r1))

    # Duplicate insert must free the duplicate ArenaRows (B5)!
    r_dup = _FakeRows(4096)
    arena.insert(Entry(p1, {256: {}, 384: {}}, r_dup))
    assert r_dup.freed is True

    # Mid-edge split on ArenaRows must either return a real ArenaRows object or miss cleanly (never {"pages": [...]}!).
    p2 = p1[:256] + _toks(8000, 256)
    r2 = _FakeRows(4096)
    arena.insert(Entry(p2, {384: {}}, r2))
    hit, pos = arena.match(p1[:256] + _toks(9999, 256))
    if hit is not None:
        assert hasattr(hit.kv, "rows")


def test_b3_bf16_compression_works_on_real_qwen35_nested_state_dict():
    s0 = torch.randn(4, 16, 16, dtype=torch.float32)
    s1 = torch.randn(4, 16, 16, dtype=torch.float32)
    conv0 = [torch.randn(16, 4, dtype=torch.bfloat16) for _ in range(3)]
    qwen_state = {256: {"S": {0: s0, 1: s1}, "conv": {0: conv0}}}
    kv = {3: (torch.randn(512, 2, 8, dtype=torch.bfloat16), torch.randn(512, 2, 8, dtype=torch.bfloat16))}

    a_fp32 = RadixKVArena(budget_bytes=10**8, page_size=64, mark_dtype="fp32")
    a_bf16 = RadixKVArena(budget_bytes=10**8, page_size=64, mark_dtype="bf16")
    toks = _toks(1, 512)
    a_fp32.insert(Entry(toks, qwen_state, kv))
    a_bf16.insert(Entry(toks, qwen_state, kv))

    # Real Qwen3.5 nested S dicts must be compressed in bf16 (~2x smaller mark bytes, conv untouched).
    s_bytes_fp32 = s0.numel() * 4 + s1.numel() * 4
    s_bytes_bf16 = s0.numel() * 2 + s1.numel() * 2
    assert a_fp32.used_mark_bytes - a_bf16.used_mark_bytes == s_bytes_fp32 - s_bytes_bf16

    # Internal stored S tensors are bf16; match() restores them back to fp32 while leaving conv untouched!
    child = next(iter(a_bf16.root.children.values()))
    assert child.mark_states[256]["S"][0].dtype == torch.bfloat16
    assert child.mark_states[256]["S"][1].dtype == torch.bfloat16
    assert child.mark_states[256]["conv"][0][0].dtype == torch.bfloat16

    hit, pos = a_bf16.match(toks)
    assert pos == 256 and hit is not None
    assert hit.states[256]["S"][0].dtype == torch.float32
    assert hit.states[256]["S"][1].dtype == torch.float32
    assert hit.states[256]["conv"][0][0].dtype == torch.bfloat16


def test_b5_w5_growing_agent_keeps_1x_kv_payload_hbm():
    arena = RadixKVArena(budget_bytes=10**9, page_size=64, mark_dtype="fp32")
    base = _toks(1, 512)
    single_step_max_bytes = 0
    for step in range(1, 9):
        toks = base + _toks(10000, step * 256)
        L = len(toks)
        mark_pos = (L // 256) * 256 - 256 if L >= 512 else 256
        kv = {3: (torch.randn(L, 2, 16, dtype=torch.bfloat16), torch.randn(L, 2, 16, dtype=torch.bfloat16))}
        single_step_max_bytes = 2 * kv[3][0].numel() * 2
        st = {mark_pos: {"S": {0: torch.randn(2, 8, 8)}, "conv": {0: [torch.randn(8, 4)]}}}
        arena.insert(Entry(toks, st, kv), parent=None if step == 1 else object())

    # 8-step growing linear agent must hold ~1x KV payload bytes (not 5.5x-8x!).
    assert arena.used_payload_bytes <= int(1.05 * single_step_max_bytes), (
        f"expected ~1x KV payload ({single_step_max_bytes}), got {arena.used_payload_bytes}"
    )


def test_b6_mixed_cached_and_uncached_w4_preserves_dedup():
    rubric = _toks(100, 4096)
    reqs = [
        TreeRequest(
            prefix=_toks(50000, 512),
            suffixes=[_toks(60000, 32)],
            start=256,
            cached_pages=(1, 2, 3, 4),
        )
    ]
    for i in range(8):
        reqs.append(
            TreeRequest(
                prefix=rubric + _toks(70000 + i * 2000, 1024),
                suffixes=[_toks(90000 + i * 100 + b * 50, 48) for b in range(5)],
            )
        )
    plan = build_tree_plan(reqs, page_size=64, max_depth=3)
    assert plan.has_cached_span0 is True
    assert plan.max_depth == 4
    assert plan.key_ranges.shape == (8, plan.packed_tokens)
    assert plan.packed_tokens < 16384, f"mixed cached+W4 lost dedup: {plan.packed_tokens} / {plan.raw_tokens}"
    assert plan.dedup_ratio > 2.5


def test_b8_precomputed_hashes_and_pinned_fresh_trunk():
    arena = RadixKVArena(budget_bytes=2048, page_size=64, page_bytes=256)
    toks = _toks(1, 256)
    pre_h = hash_blocks(toks, page_size=64)
    e = Entry(toks, {128: {"S": torch.zeros(2, 2)}}, None)
    arena.insert(e, precomputed_hashes=pre_h)
    arena.pinned.add(id(e))

    # Fill budget with other entries: pinned fresh trunk `e` MUST NOT be evicted!
    for i in range(20):
        other = Entry(_toks(10000 + i * 300, 256), {128: {"S": torch.zeros(2, 2)}}, None)
        arena.insert(other)

    hit, pos = arena.match(toks, precomputed_hashes=pre_h)
    assert pos == 128 and hit is not None


def test_sf1_step_plan_monotonic_step_id_and_clear_reset():
    r0 = RadixKVArena(budget_bytes=800, page_size=64, page_bytes=100)
    r1 = RadixKVArena(budget_bytes=800, page_size=64, page_bytes=100)
    r0.insert_prefix(_toks(1, 128))
    sp1 = r0.export_step_plan()
    assert sp1.step_id == 1 and sp1.reset is False
    r1.apply_step_plan(sp1)
    assert r1.free_pages == r0.free_pages

    # Out-of-order step_id must be rejected cleanly.
    with pytest.raises(RuntimeError, match="out of order"):
        r1.apply_step_plan(StepPlan(np.empty(0, np.int32), np.empty(0, np.int32), np.empty(0, np.int32), np.empty(0, np.int32), step_id=5))

    # /flush_cache clear() must propagate reset=True to worker rank in lockstep.
    r0.clear()
    r0.insert_prefix(_toks(500, 64))
    sp2 = r0.export_step_plan()
    assert sp2.step_id == 2 and sp2.reset is True
    r1.apply_step_plan(sp2)
    assert r1.free_pages == r0.free_pages


def test_sf2_attention_tree_and_gdn_tree_validation_and_absolute_snapshots():
    q = torch.randn(4, 5, 64)
    k = torch.randn(4, 2, 64)
    v = torch.randn(4, 2, 64)
    kr = torch.zeros(6, 4, dtype=torch.int32)
    with pytest.raises(ValueError, match="multiple"):
        attention_tree(q, k, v, kr)

    # GDN tree snapshot_every aligns to absolute token position (node.pos_start + local_step).
    req = TreeRequest(prefix=_toks(1, 20), suffixes=[_toks(100, 4)], start=6, cached_pages=(1, 2, 3))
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
    p1 = Plan(prefix=_toks(1, 128), suffixes=[_toks(900, 8)], reads=[(Read(FINAL),)], media_keys={0: b"imgA"})
    p2 = Plan(prefix=_toks(1, 128), suffixes=[_toks(900, 8)], reads=[(Read(FINAL),)], media_keys={0: b"imgB"})
    tr = PackedTokenTracker(page_size=64)
    tr.add(p1)
    # Block 0 has different media_keys -> chained hashes diverge at block 0 and block 1 (128 + 8 = 136 tokens)!
    assert tr.added_tokens(p2) == 128 + 8

    # Torch tensor M-RoPE positions convert cleanly without numpy TypeError.
    pos_t = torch.arange(128).unsqueeze(0).expand(3, 128)
    tp = build_tree_plan([TreeRequest(prefix=_toks(1, 128), suffixes=[_toks(9, 4)], positions=pos_t)], page_size=64)
    assert tp.pos3 is not None and tp.pos3.shape == (3, 132)


def test_b4_radix_batcher_gates_dedup_on_backbone_forward_tree():
    eng_without = types.SimpleNamespace(experimental_prefix_tree=True, _supports_tree_forward=False)
    eng_with = types.SimpleNamespace(experimental_prefix_tree=True, _supports_tree_forward=True)
    b_no = RadixBatcher.__new__(RadixBatcher)
    b_no.engine = eng_without
    b_yes = RadixBatcher.__new__(RadixBatcher)
    b_yes.engine = eng_with
    assert b_no._can_dedup_round() is False
    assert b_yes._can_dedup_round() is True


def test_sf7_engine_init_does_not_mutate_global_settings():
    assert settings.experimental_prefix_tree is False
    assert settings.session_mark_dtype == "fp32"
    # Engine.experimental_features reflects instance attributes without touching module globals.
    e = Engine.__new__(Engine)
    e.experimental_prefix_tree = True
    e.session_mark_dtype = "bf16"
    assert e.experimental_features() == {"prefix_tree": True, "session_mark_dtype": "bf16"}
    assert settings.experimental_prefix_tree is False
    assert settings.session_mark_dtype == "fp32"


def test_r2_b1_gdn_tree_layout_excludes_leaf_level_from_levels():
    from flide.backbones.qwen35.decoder import Qwen35

    rubric = _toks(1, 256)
    reqs = [
        TreeRequest(prefix=rubric + _toks(1000 + i * 200, 64), suffixes=[_toks(9000 + b * 20, 12) for b in range(5)])
        for i in range(4)
    ]
    tp = build_tree_plan(reqs, page_size=64, max_depth=3)
    lay = Qwen35._gdn_tree_layout(tp, [], [], "cpu")
    total_branches = 4 * 5
    total_slots = len(lay["cu"]) - 1
    assert sum(lay["levels"]) == total_slots - total_branches
    assert total_slots - sum(lay["levels"]) == total_branches


def test_r2_b2_run_tree_descendant_reqs_and_shared_cached_trunk_resume():
    rubric = _toks(1, 256)
    shared_mid = _toks(500, 128)
    reqs = [
        TreeRequest(
            prefix=rubric + shared_mid + _toks(2000 + i * 200, 64),
            suffixes=[_toks(8000 + i * 20, 8)],
            start=256,
            cached_pages=(1, 2, 3, 4),
        )
        for i in range(2)
    ]
    tp = build_tree_plan(reqs, page_size=64, max_depth=4)
    # Root trunk (node 0) has empty request_indices because all requests descended into children.
    root = tp.nodes[0]
    assert root.parent_id == -1 and root.cached_start == 256 and root.request_indices == []
    desc = Engine._tree_descendant_reqs(root.node_id, tp.nodes)
    assert sorted(desc) == [0, 1]


def test_r2_b3_b4_supports_tree_forward_respects_batch_invariant_and_tp():
    from flide.runtime.tp import TPBackbone

    fake_bb = types.SimpleNamespace(forward_tree=lambda *a, **k: None, midloop=None, tp=None)
    e = Engine.__new__(Engine)
    e.experimental_prefix_tree = True
    e.backbone = fake_bb
    assert e._supports_tree_forward is True

    # B3: --batch-invariant disables _supports_tree_forward (and RadixBatcher dedup).
    prev = settings.batch_invariant
    try:
        settings.batch_invariant = True
        assert e._supports_tree_forward is False
        b = RadixBatcher.__new__(RadixBatcher)
        b.engine = e
        assert b._can_dedup_round() is False
    finally:
        settings.batch_invariant = prev

    # B4: TPBackbone wrapper disables _supports_tree_forward (no unmirrored forward_tree RPC).
    e.backbone = TPBackbone(local=fake_bb, link=types.SimpleNamespace())
    assert e._supports_tree_forward is False


def test_r2_sf1_sf2_radix_key_shares_cached_group_and_non_sharing_does_not_double_count():
    arena = RadixKVArena(budget_bytes=10**8, page_size=64)
    rubric = _toks(1, 256)
    kv = {3: (torch.randn(256, 2, 8), torch.randn(256, 2, 8))}
    st = {256: {"S": {0: torch.zeros(2, 4, 4)}, "conv": {0: [torch.zeros(4, 4)]}}}
    arena.insert(Entry(rubric, st, kv))

    e1, p1 = arena.match(rubric + _toks(500, 64))
    e2, p2 = arena.match(rubric + _toks(900, 64))
    assert p1 == 256 and p2 == 256
    assert getattr(e1, "_radix_key") == getattr(e2, "_radix_key")

    # Non-sharing round must NOT call _session_match inside _run_tree (zero double-counting).
    e = Engine.__new__(Engine)
    e.experimental_prefix_tree = True
    e.sessions = arena
    e.backbone = types.SimpleNamespace(forward_tree=lambda *a, **k: None, midloop=None, tp=None)
    hits_before, misses_before = arena.hits, arena.misses
    plans = [
        Plan(prefix=_toks(10000, 128), suffixes=[_toks(99, 4)], reads=[(Read(FINAL),)]),
        Plan(prefix=_toks(20000, 128), suffixes=[_toks(99, 4)], reads=[(Read(FINAL),)]),
    ]
    assert e._run_tree(plans, skip=set()) == {}
    assert arena.hits == hits_before and arena.misses == misses_before


# SPDX-License-Identifier: Apache-2.0
