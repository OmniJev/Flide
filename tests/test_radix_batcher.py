"""RadixBatcher._take_ordered() packs 8 shared-rubric contracts (42.9k raw / 14.2k packed) into 1 round."""
from __future__ import annotations

import concurrent.futures as cf

import numpy as np

from flide.formats.base import Plan, Read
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


# SPDX-License-Identifier: Apache-2.0
