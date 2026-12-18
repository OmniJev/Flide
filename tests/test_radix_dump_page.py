"""Index-0 dump page reservation and monotonic allocation starting at page 1."""
from __future__ import annotations

import torch

from flide.runtime.radix_arena import DUMP_PAGE, RadixKVArena


def test_dump_page_is_index_zero_and_never_allocated():
    layers = {
        0: ((2, 16), (2, 16)),
        3: ((2, 16), (2, 16)),
    }
    # Each row = 2 layers * (2*16 + 2*16) * 2 bytes (bf16) = 256 bytes; 1 page (64 rows) = 16384 bytes.
    page_bytes = 16384
    arena = RadixKVArena(
        budget_bytes=5 * page_bytes,
        page_size=64,
        layers=layers,
        device="cpu",
        dtype=torch.bfloat16,
    )
    assert DUMP_PAGE == 0
    assert arena.dump_row() == 0
    assert arena.max_pages == 5
    # Pools allocate (max_pages + 1) * 64 rows so page 0 is dump page and pages 1..5 are data pages.
    assert arena.K[0].shape == ((5 + 1) * 64, 2, 16)
    assert arena.V[3].shape == ((5 + 1) * 64, 2, 16)

    # Allocate all 5 pages: IDs must start at 1 (never 0) and grow monotonically 1..5.
    pages = arena.reserve_pages(5)
    assert pages == [1, 2, 3, 4, 5]
    assert 0 not in pages
    assert arena.free_pages == []

    # Writing padding into dump page rows [0:64) never aliases any allocated page [64:384).
    arena.K[0][:64].fill_(42.0)
    for pid in pages:
        lo, hi = pid * 64, (pid + 1) * 64
        assert torch.all(arena.K[0][lo:hi] == 0.0)


def test_insert_rejects_dump_page_zero():
    arena = RadixKVArena(budget_bytes=4096, page_size=64, page_bytes=256)
    try:
        arena.insert_prefix(list(range(64)), pages=[0])
    except ValueError as exc:
        assert "dump page" in str(exc)
    else:
        raise AssertionError("expected ValueError when passing dump page 0")

# SPDX-License-Identifier: Apache-2.0
