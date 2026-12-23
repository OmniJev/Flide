"""Saved backbone states: an entry of a prefix's states and keys (`Entry`), a request as the session graphs take it
(`SessionItem`), and the device store some backbones keep saved keys and values in (`KVArena`, `ArenaRows`). The session
cache (runtime/session.py), the backbones and the vLLM hookup (integrations/vllm_kv.py) share them."""
from __future__ import annotations

import math
from contextlib import contextmanager
from typing import Any, NamedTuple


def _bytes(x) -> int:
    if hasattr(x, "arena_bytes"):
        return x.arena_bytes
    if isinstance(x, dict):
        return sum(_bytes(v) for v in x.values())
    if isinstance(x, (list, tuple)):
        return sum(_bytes(v) for v in x)
    return x.numel() * x.element_size() if hasattr(x, "numel") else 0


BLOCK = 64          # tokens a prefix is hashed, cut and shared by: a chunk of Gated DeltaNet's recurrence
MARK_STRIDE = 256   # tokens between the positions the session cache saves states at, a whole number of blocks
PAGE = 64           # rows a KVArena hands out at a time
ROUND_ROWS = 65536  # rows of prefixes a round of the session cache lays out in all, saved ones included


class KVArena:
    """Saved keys and values of a backbone whose state is its attention keys alone (gemma4), in one block of device
    memory the session cache holds whole. Per layer kind ("full", "sliding") a pool of rows, one row holding one
    position's keys and values in every layer of that kind, handed out in pages of PAGE rows. An entry keeps row
    indices, so the CUDA graphs read and write saved positions in place, and nothing is allocated per request. One more
    page per pool takes the writes of padding."""

    def __init__(self, layers: dict, nbytes: int, device, dtype, shares: dict):
        """`layers`: layer index -> (kind, key row shape, value row shape); `shares`: kind -> fraction of `nbytes`."""
        import torch

        self.device = torch.device(device)
        self.kind = {i: k for i, (k, _, _) in layers.items()}
        elem = torch.empty(0, dtype=dtype).element_size()
        self.row_bytes: dict[str, int] = {}
        for k, ks, vs in layers.values():
            self.row_bytes[k] = self.row_bytes.get(k, 0) + (math.prod(ks) + math.prod(vs)) * elem
        self.pages = {k: max(0, int(nbytes * shares.get(k, 0.0)) // (b * PAGE)) for k, b in self.row_bytes.items()}
        self.K, self.V = {}, {}
        for i, (k, ks, vs) in layers.items():
            n = (self.pages[k] + 1) * PAGE
            self.K[i] = torch.zeros((n,) + tuple(ks), device=self.device, dtype=dtype)
            self.V[i] = torch.zeros((n,) + tuple(vs), device=self.device, dtype=dtype)
        self.free_pages = {k: list(range(n - 1, -1, -1)) for k, n in self.pages.items()}
        self.capacity = sum(n * PAGE * self.row_bytes[k] for k, n in self.pages.items())

    def dump(self, kind: str) -> int:
        """The first row of the pool's padding page."""
        return self.pages[kind] * PAGE

    def alloc(self, need: dict):
        """Rows for `need` (kind -> count) in position order, or None when a pool has too few free pages."""
        import numpy as np

        want = {k: -(-n // PAGE) for k, n in need.items()}
        if any(len(self.free_pages[k]) < p for k, p in want.items()):
            return None
        out = {}
        for k, n in need.items():
            pages = np.array([self.free_pages[k].pop() for _ in range(want[k])], np.int64)
            out[k] = (pages[:, None] * PAGE + np.arange(PAGE)).reshape(-1)[:n]
        return out

    def free(self, rows: dict) -> None:
        for k, r in rows.items():
            self.free_pages[k].extend(sorted(set((r // PAGE).tolist()), reverse=True))

    @contextmanager
    def filling(self, saves: list):
        """Around what reserves and fills the rows of `saves`, pairs of a save point and its ArenaRows (None without
        room), added to as they are reserved: when it fails, they all go back."""
        try:
            yield
        except BaseException:
            for _, rows in saves:
                if rows is not None:
                    rows.free()
            raise


class ArenaRows:
    """The rows of a KVArena an entry holds: per kind, row indices in the order of the positions they keep (a full
    layer's from position 0 to the save point, a sliding layer's the last `window` before it). Indexing by layer gives
    that layer's (K, V), as an entry's `kv` dict does."""

    def __init__(self, arena: KVArena, rows: dict):
        import torch

        self.arena = arena
        self.rows = rows
        with arena.filling([(None, self)]):   # the indices too may find no memory
            self.dev = {k: torch.from_numpy(r).to(arena.device) for k, r in rows.items()}
        self.arena_bytes = sum(len(r) * arena.row_bytes[k] for k, r in rows.items())

    def __getitem__(self, layer: int):
        a = self.arena
        idx = self.dev[a.kind[layer]]
        return a.K[layer].index_select(0, idx), a.V[layer].index_select(0, idx)

    def write(self, layer: int, K, V) -> None:
        a = self.arena
        idx = self.dev[a.kind[layer]]
        a.K[layer].index_copy_(0, idx, K)
        a.V[layer].index_copy_(0, idx, V)

    def free(self) -> None:
        if self.rows:
            self.arena.free(self.rows)
            self.rows, self.dev = {}, {}


class Views(dict):
    """Saved tensors by layer that are rows of a few blocks of one device allocation (the qwen3_5 session graphs save
    them so, with copies grouped by block): a dict as any entry's, its bytes counted once (`arena_bytes`, as the rows
    of a KVArena count theirs)."""

    def __init__(self, items, nbytes: int):
        super().__init__(items)
        self.arena_bytes = nbytes


class Entry:
    """A prefix and the backbone state at some of its positions: states[pos] holds what the backbone needs to
    continue from pos (for qwen3_5: "S" and "conv" per linear-attention layer); kv[layer] the full-attention keys
    and values of the whole prefix. `media`: the pictures and clips of the prefix (Plan.media_keys; those past
    its tokens do not matter), and `blocks` the prefix's block hashes where they are at hand (runtime/session.py)."""

    shared = False   # holds a start that several requests of a round had in common

    def __init__(self, tokens, states: dict, kv: dict, media: list | None = None, blocks: list | None = None):
        self.tokens = list(tokens)
        self.states = states
        self.kv = kv
        self.media = media or []
        self.blocks = blocks
        self.bytes = _bytes(states) + _bytes(kv)


class SessionItem(NamedTuple):
    """A request of a round of the session graphs (`run_sflat`). Its prefix runs from `start` on: from the state the
    cache holds there (`entry`), or, on graphs with `shared_starts`, from the state request `trunk` of the same round,
    an index before its own, reaches there. Its state is saved at `mark` and, on those graphs, at `earlier` before it;
    another request may start at either. A replay cuts a prefix in two places at most, those on the way to its start
    among them: a mark past that is not saved. `media`: its pictures and clips as (vision inputs, rotary positions of
    the prefix, offset of the branches' positions), on graphs with `session_media`."""
    prefix: list
    suffixes: list
    entry: Entry | None = None
    start: int = 0
    mark: int | None = None
    earlier: int | None = None
    trunk: int | None = None
    media: Any = None

# SPDX-License-Identifier: Apache-2.0
