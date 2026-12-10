"""RadixKVArena unified KV + GDN budgeting, O(1) leaf-only SLRU eviction, and CUDA-event-gated pinning."""
from __future__ import annotations

import numpy as np
import torch

from flide.runtime.radix_arena import RadixKVArena


def _toks(base: int, n: int) -> list[int]:
    return list(range(base, base + n))


class _FakeEvent:
    """Controllable stand-in for torch.cuda.Event verifying deferred page release."""

    def __init__(self, done: bool = False):
        self.done = done

    def query(self) -> bool:
        return self.done


def test_slru_probation_evicted_before_protected():
    # Budget for exactly 4 pages of 100 bytes each = 400 bytes (protected cap = 300 bytes).
    arena = RadixKVArena(budget_bytes=400, page_size=64, page_bytes=100)
    p1 = _toks(1000, 64)
    p2 = _toks(2000, 64)
    p3 = _toks(3000, 64)
    p4 = _toks(4000, 64)
    p5 = _toks(5000, 64)

    arena.insert_prefix(p1)
    arena.insert_prefix(p2)
    arena.insert_prefix(p3)
    arena.insert_prefix(p4)

    # Touch p1 to promote it to protected; p2 remains oldest in probation.
    h1 = arena.match_and_pin(p1 + [0])
    assert h1.matched_tokens == 64
    arena.unpin_on_event(h1)

    # Inserting p5 must evict p2 (oldest probation), NOT p1 (protected)!
    assert arena.insert_prefix(p5) is not None
    assert arena.evictions == 1
    assert arena.peek(p1 + [0]) == 64
    assert arena.peek(p2 + [0]) == 0


def test_ancestor_preserved_while_child_alive():
    # 3 pages total (300 bytes): shared root (1 page) + child_a (1 page) + child_b (1 page).
    arena = RadixKVArena(budget_bytes=300, page_size=64, page_bytes=100)
    root_toks = _toks(100, 64)
    a = root_toks + _toks(200, 64)
    b = root_toks + _toks(300, 64)
    c = _toks(900, 64)

    arena.insert_prefix(a)
    arena.insert_prefix(b)
    assert arena.used_kv_bytes == 300

    # Evicting 1 page for c must evict leaf a, keeping shared root alive for child b!
    assert arena.insert_prefix(c) is not None
    assert arena.peek(a + [0]) == 64   # root survives, leaf a gone
    assert arena.peek(b + [0]) == 128  # child b intact!
    assert arena.peek(c + [0]) == 64


def test_event_gated_pin_prevents_use_after_free():
    # Tight 2-page budget: p1 (1 page) + p2 (1 page).
    arena = RadixKVArena(budget_bytes=200, page_size=64, page_bytes=100)
    p1 = _toks(100, 64)
    p2 = _toks(200, 64)
    p3 = _toks(300, 64)
    p4 = _toks(400, 64)

    arena.insert_prefix(p1)
    arena.insert_prefix(p2)

    ev1 = _FakeEvent(done=False)
    ev2 = _FakeEvent(done=False)
    h1 = arena.match_and_pin(p1 + [0])
    h2 = arena.match_and_pin(p2 + [0])
    arena.unpin_on_event(h1, event=ev1)
    arena.unpin_on_event(h2, event=ev2)

    # Both leaves are still in flight (events incomplete) -> reserve_pages MUST refuse eviction (return None)!
    assert arena.insert_prefix(p3) is None
    assert arena.evictions == 0

    # Mark ev1 complete -> reap_events frees p1's pin -> p3 evicts p1 while p2 remains pinned!
    ev1.done = True
    assert arena.insert_prefix(p3) is not None
    assert arena.evictions == 1
    assert arena.peek(p2 + [0]) == 64
    assert arena.peek(p1 + [0]) == 0

    # Mark ev2 complete -> p4 can now evict p2.
    ev2.done = True
    assert arena.insert_prefix(p4) is not None
    assert arena.evictions == 2


def test_unified_kv_and_gdn_mark_byte_budget_and_bf16_compression():
    s_fp32 = torch.randn(4, 16, 16, dtype=torch.float32)   # 4096 bytes in fp32, 2048 bytes in bf16
    arena_fp32 = RadixKVArena(budget_bytes=6000, page_size=64, page_bytes=512, mark_dtype="fp32")
    arena_bf16 = RadixKVArena(budget_bytes=6000, page_size=64, page_bytes=512, mark_dtype="bf16")

    p1 = _toks(1000, 64)
    p2 = _toks(2000, 64)
    arena_fp32.insert_prefix(p1, mark_states={64: {"S": s_fp32}})
    arena_bf16.insert_prefix(p1, mark_states={64: {"S": s_fp32}})

    assert arena_fp32.used_mark_bytes == 4096
    assert arena_bf16.used_mark_bytes == 2048
    assert arena_fp32.used == 4096 + 512
    assert arena_bf16.used == 2048 + 512

    # Second prefix fits beside first under bf16 (2 * 2560 = 5120 <= 6000), but triggers eviction under fp32!
    arena_fp32.insert_prefix(p2, mark_states={64: {"S": s_fp32}})
    arena_bf16.insert_prefix(p2, mark_states={64: {"S": s_fp32}})
    assert arena_fp32.evictions == 1
    assert arena_bf16.evictions == 0

    # Resuming restores bf16 S back to fp32 cleanly.
    h = arena_bf16.match_and_pin(p1 + [0], require_mark=True)
    assert h.mark_state["S"].dtype == torch.float32
    arena_bf16.unpin_on_event(h)


# SPDX-License-Identifier: Apache-2.0
