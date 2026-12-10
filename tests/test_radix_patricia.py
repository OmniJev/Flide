"""Patricia-compressed RadixKVArena: insertion, mid-edge splitting, lookup latency, and 128-bit collision fallback."""
from __future__ import annotations

import sys
import time

import numpy as np
import pytest

from flide.runtime.radix_arena import RadixKVArena, hash_blocks


def _toks(seed: int, n: int) -> list[int]:
    rng = np.random.default_rng(seed)
    return rng.integers(100, 30000, size=n, dtype=np.int32).tolist()


def test_patricia_insert_match_and_mid_edge_split():
    arena = RadixKVArena(budget_bytes=64 * 1024 * 1024, page_size=64, page_bytes=256)
    assert arena.store is None
    shared = _toks(1, 512)
    doc_a = shared + _toks(2, 512)
    doc_b = shared + _toks(3, 512)

    node_a = arena.insert_prefix(doc_a, mark_states={512: {"S": np.ones(4, dtype=np.float32)}})
    assert node_a is not None
    assert arena.splits == 0
    assert arena.stats()["nodes"] == 1

    orig_shared_pages = list(node_a.pages[:8])
    node_b = arena.insert_prefix(doc_b, mark_states={1024: {"S": np.ones(4, dtype=np.float32)}})
    assert node_b is not None
    assert arena.splits == 1
    assert arena.stats()["nodes"] == 3

    h_a = arena.match_and_pin(doc_a + [999])
    h_b = arena.match_and_pin(doc_b + [999])
    assert h_a.matched_tokens == 1024
    assert h_b.matched_tokens == 1024
    assert h_a.pages[:8] == orig_shared_pages
    assert h_b.pages[:8] == orig_shared_pages
    assert h_a.pages[8:] != h_b.pages[8:]
    arena.unpin_on_event(h_a)
    arena.unpin_on_event(h_b)


def test_split_while_pinned_has_zero_pin_leak():
    arena = RadixKVArena(budget_bytes=64 * 1024 * 1024, page_size=64, page_bytes=256)
    shared = _toks(11, 128)
    doc_a = shared + _toks(12, 128)
    doc_b = shared + _toks(13, 128)

    arena.insert_prefix(doc_a)
    h = arena.match_and_pin(doc_a + [1])
    assert h.matched_tokens == 256
    # Split doc_a mid-edge while h holds an active pin!
    assert arena.insert_prefix(doc_b) is not None
    assert arena.splits == 1
    arena.unpin_on_event(h)

    # Every node on the split chain (both mid and doc_a) MUST have pin_count == 0 now.
    mid = next(iter(arena.root.children.values()))
    assert mid.pin_count == 0
    for ch in mid.children.values():
        assert ch.pin_count == 0


def test_insert_prefix_never_evicts_own_parent_under_tight_budget():
    # Budget fits 2 pages (200 bytes): parent (1 page) + leaf (1 page) + unrelated victim (1 page).
    arena = RadixKVArena(budget_bytes=200, page_size=64, page_bytes=100)
    p1 = _toks(31, 64)
    p2 = p1 + _toks(32, 64)
    assert arena.insert_prefix(p1) is not None
    # Now 100 bytes used; adding 1 more page fits without evicting p1.
    assert arena.insert_prefix(p2) is not None
    assert arena.peek(p2 + [0]) == 128

    # Tight budget of 100 bytes (1 page): extending p1 with another page cannot fit beside p1,
    # so insert_prefix MUST return None cleanly without evicting p1 and orphaning the child!
    tight = RadixKVArena(budget_bytes=100, page_size=64, page_bytes=100)
    assert tight.insert_prefix(p1) is not None
    assert tight.insert_prefix(p2) is None
    assert tight.peek(p1 + [0]) == 64


def test_auto_budget_zero_resizes_cleanly():
    arena = RadixKVArena(budget_bytes=0, page_size=64, page_bytes=100)
    assert arena.max_pages == 0
    arena.budget = 400
    assert arena.max_pages == 4
    assert len(arena.free_pages) == 4
    assert arena.insert_prefix(_toks(41, 128)) is not None


def test_forced_128bit_hash_collision_rejected_on_lookup_and_mid_edge_insert():
    arena = RadixKVArena(budget_bytes=16 * 1024 * 1024, page_size=64, page_bytes=256)
    prefix_a = _toks(10, 256)
    prefix_b = _toks(20, 256)
    assert prefix_a[:64] != prefix_b[:64]

    h_a = hash_blocks(prefix_a, page_size=64)
    arena.insert_prefix(prefix_a, precomputed_hashes=h_a)

    handle = arena.match_and_pin(prefix_b + [42], precomputed_hashes=h_a)
    assert handle.matched_tokens == 0
    assert handle.pages == []
    assert arena.collision_rejects >= 1

    # Partial collision on block 1 after genuine match on block 0 stops strictly at block 0 (64 tokens).
    hybrid = prefix_a[:64] + prefix_b[64:]
    h_hybrid = [h_a[0], h_a[1], h_a[2], h_a[3]]
    handle2 = arena.match_and_pin(hybrid + [42], precomputed_hashes=h_hybrid)
    assert handle2.matched_tokens == 64
    assert len(handle2.pages) == 1
    arena.unpin_on_event(handle2)

    # Mid-edge collision on insert MUST NOT split or clobber prefix_a's existing edge!
    before_nodes = arena.stats()["nodes"]
    assert arena.insert_prefix(hybrid, precomputed_hashes=h_hybrid) is None
    assert arena.stats()["nodes"] == before_nodes
    assert arena.peek(prefix_a + [42]) == 256


def test_patricia_5k_lookup_is_sub_millisecond():
    arena = RadixKVArena(budget_bytes=64 * 1024 * 1024, page_size=64, page_bytes=256)
    prefix = _toks(99, 5120)
    hashes = hash_blocks(prefix, page_size=64)
    arena.insert_prefix(prefix, precomputed_hashes=hashes)
    # Match RadixBatcher's planner-thread pre-converted int32 array (zero per-lookup list conversion).
    query_arr = np.asarray(prefix + [7], dtype=np.int32)

    for _ in range(20):
        h = arena.match_and_pin(query_arr, precomputed_hashes=hashes)
        arena.unpin_on_event(h)

    t0 = time.perf_counter()
    iters = 500
    for _ in range(iters):
        h = arena.match_and_pin(query_arr, precomputed_hashes=hashes)
        assert h.matched_tokens == 5120
        arena.unpin_on_event(h)
    us_per_lookup = (time.perf_counter() - t0) * 1e6 / iters
    # Under coverage.py line tracing (sys.gettrace() != None), allow 1500 us; untraced runs at ~6-20 us.
    ceiling = 1500.0 if sys.gettrace() is not None else 250.0
    assert us_per_lookup < ceiling, f"Patricia lookup too slow: {us_per_lookup:.1f} us (limit {ceiling})"


# SPDX-License-Identifier: Apache-2.0
