"""RadixBatcher._take_ordered() packs 8 shared-rubric contracts (42.9k raw / 14.2k packed) into 1 round."""
from __future__ import annotations

import concurrent.futures as cf
import types

import numpy as np

from flide.formats.base import Plan, Read
from flide.runtime.engine import Engine
from flide.runtime.online import Batcher, RadixBatcher, _Item
from flide.runtime.tree_plan import estimate_packed_tokens, precompute_prefix_hashes


def _toks(seed: int, n: int) -> list[int]:
    return np.random.default_rng(seed).integers(100, 30000, size=n, dtype=np.int32).tolist()


def _make_shared_rubric_plans(n_docs: int = 8):
    rubric = _toks(1, 4096)
    plans = []
    for i in range(n_docs):
        doc = rubric + _toks(100 + i, 1024)
        sufs = [_toks(500 + i * 10 + q, 48) for q in range(5)]
        p = Plan(doc, sufs, (Read(None),))
        p._radix_hashes = precompute_prefix_hashes(p.prefix)
        plans.append(p)
    return plans


def test_estimate_packed_tokens_deduplicates_shared_rubric():
    plans = _make_shared_rubric_plans(8)
    raw = sum(p.tokens for p in plans)
    packed = estimate_packed_tokens(plans)
    # 8 * (4096 + 1024 + 5*48) = 42,880 raw vs 4096 + 8 * (1024 + 240) = 14,208 packed!
    assert raw == 42880
    assert packed == 14208
    assert packed < 16384


def test_radix_batcher_packs_8_shared_rubric_docs_into_one_round():
    plans = _make_shared_rubric_plans(8)

    # Construct a lightweight RadixBatcher without spawning a GPU thread (exercise _take_ordered directly).
    rb = object.__new__(RadixBatcher)
    rb.max_round_tokens = 16384
    rb.window = 0.0
    rb.gather = 0.0
    rb._planning = 0
    rb._computed = 0
    rb._busy = 0.0
    rb._waiting = [_Item(plan=p, future=cf.Future(), t_in=float(i), cost=p.tokens) for i, p in enumerate(plans)]
    rb._pull = lambda timeout=None: None

    taken = rb._take_ordered(wait=False)
    assert len(taken) == 8, f"expected all 8 shared-rubric docs in 1 round, got {len(taken)}"
    assert len(rb._waiting) == 0

    # Contrast with legacy Batcher._take_ordered() which sums raw tokens and splits after 3 docs (3 * 5360 = 16080)!
    legacy = object.__new__(Batcher)
    legacy.max_round_tokens = 16384
    legacy.window = 0.0
    legacy.gather = 0.0
    legacy._planning = 0
    legacy._computed = 0
    legacy._busy = 0.0
    legacy._waiting = [_Item(plan=p, future=cf.Future(), t_in=float(i), cost=p.tokens) for i, p in enumerate(plans)]
    legacy._pull = lambda timeout=None: None

    legacy_taken = legacy._take_ordered(wait=False)
    assert len(legacy_taken) == 3
    assert len(legacy._waiting) == 5


def test_radix_batcher_cuts_a_cached_rubric_round_as_batcher():
    """With the rubric already in the session cache the round shares nothing beyond it and runs the session paths, so
    it is cut where Batcher cuts it (3 docs), and the next round's setup overlaps this one's GPU work."""
    plans = _make_shared_rubric_plans(8)
    rb = object.__new__(RadixBatcher)
    rb.max_round_tokens = 16384
    rb.window = 0.0
    rb.gather = 0.0
    rb._planning = 0
    rb._computed = 0
    rb._busy = 0.0
    rb._waiting = [_Item(plan=p, future=cf.Future(), t_in=float(i), cost=p.tokens - 4096) for i, p in enumerate(plans)]
    rb._pull = lambda timeout=None: None
    taken = rb._take_ordered(wait=False)
    assert len(taken) == 3, f"expected Batcher's 3 docs, got {len(taken)}"
    assert len(rb._waiting) == 5


def _rb_with_engine(plans, tree_tokens):
    rb = object.__new__(RadixBatcher)
    rb.max_round_tokens = 16384
    rb.window = 0.0
    rb.gather = 0.0
    rb._planning = 0
    rb._computed = 0
    rb._busy = 0.0
    rb.engine = types.SimpleNamespace(experimental_prefix_tree=True, _supports_tree_forward=True,
                                      tree_tokens=tree_tokens)
    rb._waiting = [_Item(plan=p, future=cf.Future(), t_in=float(i), cost=p.tokens) for i, p in enumerate(plans)]
    rb._pull = lambda timeout=None: None
    return rb


def test_tree_tokens_under_a_cap_the_round_fits_builds_no_plan():
    """`Engine.tree_tokens` with a cap the round fits in returns its requests' tokens from where the tree resumes them,
    at least what the tree runs, and builds no plan; under a smaller cap it builds the plan and returns its count."""
    eng = object.__new__(Engine)
    eng.sessions = types.SimpleNamespace(page_size=64)
    plans = _make_shared_rubric_plans(8)
    starts = [0, 0, 4096, 4096, 64 * 70, 100, 0, 4096]   # none, resumed at the rubric or past it, a start off a page
    exact = eng.tree_tokens(plans, starts)
    most = sum(p.tokens - (st if st % 64 == 0 else 0) for p, st in zip(plans, starts))
    assert exact <= most
    real, calls = eng._plan_tree_round, []
    eng._plan_tree_round = lambda *a, **k: calls.append(1) or real(*a, **k)
    assert eng.tree_tokens(plans, starts, cap=most) == most and not calls
    assert eng.tree_tokens(plans, starts, cap=most - 1) == exact and calls


def test_radix_batcher_cuts_a_shared_round_where_the_plan_fits():
    """A shared round larger than the budget whole is cut where the engine's own plan fits, the budget passed as the
    cap."""
    plans = _make_shared_rubric_plans(8)
    caps = []
    rb = _rb_with_engine(plans, lambda ps, starts, cap=None: caps.append(cap) or 5000 * len(ps))
    taken = rb._take_ordered(wait=False)
    assert caps and set(caps) == {16384} and len(taken) == 3 and len(rb._waiting) == 5

# SPDX-License-Identifier: Apache-2.0
