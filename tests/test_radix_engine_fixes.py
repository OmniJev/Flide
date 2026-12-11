"""Regression tests for engine, decoder, batcher, and TP prefix-tree integration."""
from __future__ import annotations

import types

import torch

from flide import settings
from flide.formats.base import FINAL, Plan, Read
from flide.runtime.engine import Engine
from flide.runtime.online import RadixBatcher
from flide.runtime.radix_arena import RadixKVArena
from flide.runtime.session import Entry
from flide.runtime.tree_plan import TreeRequest, build_tree_plan


def _toks(base: int, n: int) -> list[int]:
    return list(range(base, base + n))


def test_b4_radix_batcher_gates_dedup_on_backbone_forward_tree():
    eng_without = types.SimpleNamespace(experimental_prefix_tree=True, _supports_tree_forward=False)
    eng_with = types.SimpleNamespace(experimental_prefix_tree=True, _supports_tree_forward=True)
    b_no = RadixBatcher.__new__(RadixBatcher)
    b_no.engine = eng_without
    b_yes = RadixBatcher.__new__(RadixBatcher)
    b_yes.engine = eng_with
    assert b_no._can_dedup_round() is False
    assert b_yes._can_dedup_round() is True


def _build_stub_engine(monkeypatch, *, device: str, session_states: bool, session_cache_gb: float = 0.0, capture=False):
    from flide.runtime import engine as engine_mod

    captured_calls: list[str] = []

    class _StubGraphs:
        graphs = {}

        def capture_flat(self, max_tokens=None):
            captured_calls.append("flat")

        def capture_tree(self, max_tokens=None):
            captured_calls.append("tree")

    class _StubBackbone:
        def __init__(self, dev):
            self.device = dev
            self.dtype = torch.bfloat16
            self.session_states = session_states
            self.midloop = None
            self.tp = None
            self._link = None
            self._graphs = _StubGraphs()

        def forward_tree(self, *args, **kwargs):
            return None, {}

        def request_graphs(self):
            return self._graphs

    class _StubPlatform:
        def check_device(self, dev):
            pass

        def set_device(self, dev):
            pass

        def validate_runtime(self, **kwargs):
            pass

        def load_backbone(self, model_dir, *, config, family, device, dtype, tp_size, options):
            return _StubBackbone(device)

    class _StubFormat:
        name = "stub"
        dtype = "bfloat16"
        backbones = ()
        backbone_options = {}
        merge_lora = False
        whole_stream = 0
        attention = "causal"

        @staticmethod
        def run_dir(d):
            return d

        def __init__(self, model_dir, **kwargs):
            pass

        def load_heads(self, backbone):
            return {}

    monkeypatch.setattr(engine_mod.platforms, "get", lambda _dev: _StubPlatform())
    monkeypatch.setattr(engine_mod, "check_cuda", lambda: None)
    monkeypatch.setattr(engine_mod.gpu, "choose_blas", lambda: None)
    monkeypatch.setattr(engine_mod, "check_torch", lambda: None)
    monkeypatch.setattr(engine_mod, "resolve_model", lambda m: m)
    monkeypatch.setattr(engine_mod, "model_config", lambda _d: types.SimpleNamespace(model_type="qwen3_5"))
    monkeypatch.setattr(engine_mod.formats, "detect", lambda _d, _c, _f: _StubFormat)
    monkeypatch.setattr(engine_mod, "refuse_length_rope", lambda _c: None)
    monkeypatch.setattr(engine_mod, "eager_tokens", lambda _mt, _bb: None)
    monkeypatch.setattr(engine_mod, "_gib", lambda _dev: (0.0, 0.0, 0.0))
    monkeypatch.setattr(engine_mod, "_total_memory", lambda _dev: 80 * 2**30)
    monkeypatch.setattr(Engine, "warmup", lambda self: None)

    eng = Engine(
        "stub-model",
        device=device,
        capture=capture,
        session_cache_gb=session_cache_gb,
        experimental_prefix_tree=True,
        session_mark_dtype="bf16",
    )
    return eng, captured_calls


def test_sf7_engine_init_does_not_mutate_global_settings(monkeypatch):
    assert settings.experimental_prefix_tree is False
    assert settings.session_mark_dtype == "fp32"
    eng, _ = _build_stub_engine(monkeypatch, device="cpu", session_states=False, capture=False)
    assert eng.experimental_features() == {"prefix_tree": True, "session_mark_dtype": "bf16"}
    assert settings.experimental_prefix_tree is False
    assert settings.session_mark_dtype == "fp32"


def test_capture_tree_gating_skips_inactive_cuda_but_keeps_non_cuda_tpu(monkeypatch):
    # On CUDA with sessions disabled (self.sessions is None), capture_tree is skipped to avoid ~7 GiB wasted buffers.
    eng_cuda, cuda_calls = _build_stub_engine(
        monkeypatch, device="cuda:0", session_states=False, session_cache_gb=0.0, capture=True
    )
    assert eng_cuda.sessions is None
    assert "tree" not in cuda_calls

    # On non-CUDA backends (e.g. TPU with session_states=False), capture_tree still runs.
    eng_tpu, tpu_calls = _build_stub_engine(
        monkeypatch, device="tpu:0", session_states=False, session_cache_gb=0.0, capture=True
    )
    assert eng_tpu.sessions is None
    assert "tree" in tpu_calls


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


def test_run_tree_batches_shared_cached_root_with_disjoint_live_tails():
    arena = RadixKVArena(budget_bytes=10**8, page_size=64, min_tokens=64)
    rubric_a = _toks(1, 256)
    rubric_b = _toks(5000, 256)
    kv = {3: (torch.randn(256, 2, 8), torch.randn(256, 2, 8))}
    st = {256: {"S": {0: torch.zeros(2, 4, 4)}, "conv": {0: [torch.zeros(4, 4)]}}}
    arena.insert(Entry(rubric_a, st, kv))
    arena.insert(Entry(rubric_b, st, kv))

    calls = []

    class _SpyGraphs:
        def run_tree(self, tp, arena=None, resumes=None, save_nodes=(), **_kwargs):
            calls.append((tp, resumes, list(save_nodes)))
            n_br = sum(len(r) for r in tp.branch_read_pos)
            return torch.zeros(n_br, 8), {}

    e = Engine.__new__(Engine)
    e.experimental_prefix_tree = True
    e.session_mark_dtype = "fp32"
    e.sessions = arena
    e.heads = {}
    e.backbone = types.SimpleNamespace(
        forward_tree=lambda *a, **k: None,
        request_graphs=lambda: _SpyGraphs(),
        session_states=True,
        midloop=None,
        tp=None,
        _link=None,
    )

    # 1. Two requests resuming from DIFFERENT cached prefixes of equal length (256) must NOT enter _run_tree.
    hits_0, misses_0 = arena.hits, arena.misses
    disjoint_cached = [
        Plan(prefix=rubric_a + _toks(1000, 32), suffixes=[_toks(9001, 4)], reads=(Read(None),)),
        Plan(prefix=rubric_b + _toks(2000, 32), suffixes=[_toks(9002, 4)], reads=(Read(None),)),
    ]
    assert e._run_tree(disjoint_cached, skip=set()) == {}
    assert arena.hits == hits_0 and arena.misses == misses_0
    assert len(calls) == 0

    # 2. Warm-new-docs burst: 3 requests sharing the SAME cached rubric_a with disjoint live tails
    #    must execute together in 1 _run_tree pass with save_nodes=[] (no duplicated per-doc saves).
    warm_new = [
        Plan(prefix=rubric_a + _toks(1000 + i * 100, 32), suffixes=[_toks(9100 + i * 10, 4)], reads=(Read(None),))
        for i in range(3)
    ]
    outs = e._run_tree(warm_new, skip=set())
    assert set(outs.keys()) == {0, 1, 2}
    assert len(calls) == 1
    tp, resumes, save_nodes = calls[0]
    assert tp.has_cached_span0 is True
    assert len(tp.page_table) == 4   # single shared 256-token (4-page) cached table
    assert len(resumes) == 3
    assert save_nodes == []


# SPDX-License-Identifier: Apache-2.0
