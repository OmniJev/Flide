"""Session cache: saved backbone states at token positions of earlier prefixes.

An agent asks about a growing state step after step, so most of each prefix is the previous step's prefix.
After a forward, a job's state is saved at a few positions of its prefix (marks): the last stride multiple a
margin before its end, and the stride multiple before it. A later request whose prefix starts with the same tokens
resumes from the furthest saved position it matches and computes only the rest. Stride multiples are multiples of
Gated DeltaNet's 64-token chunks, so on qwen3_5 with the batch-invariant products a resumed request gets the same
bits as a fresh one (a cut elsewhere would move the chunk boundaries after it).

For qwen3_5 a saved state is exact: the Gated DeltaNet recurrent state in float32 and the convolution window
at the position, plus the full-attention keys and values before it. Nothing is approximated, so a resumed
request computes the same function as a fresh one (rounding differs as it does between any two packings).

Lookup hashes the prefix in blocks of 64 tokens, chained, once per request (`chain`, on the thread that plans it); a
hit is confirmed token by token. The placeholder tokens of any two pictures are the same, so a block that holds part of
one is hashed with that picture's key too (Plan.media_keys), and a hit's pictures are compared as its tokens are. No
state is saved inside a picture (`clear_of`): a request that resumes needs none of the pictures before it. An entry
saved by a request that resumed from another, over the same tokens and further, replaces that one: an agent's step
holds every key and value its previous step held, so one agent keeps one entry. A start several requests had in common
(`Entry.shared`) stays, for the next ones that have it, and what each adds to it is a new entry; when none of them is
long enough to look it up (`min_tokens`), it serves their round alone.

The cache has two segments. A new entry goes to *probation*, a share of the budget; a hit promotes it to
*protected*, and while protected is over its share the least recently used of it falls back to probation. Eviction
takes probation first. A request seen once therefore sits in probation and cannot push out a prefix that keeps
coming back, while a prefix seen twice hits while still in probation -- unlike admitting only a second sighting,
which would compute it twice.

An evicted entry leaves its save points behind for a while (ghosts). A request that misses but extends one of them
is a session the full cache cut off, an agent whose next step came after one-off requests had filled probation, so
its new entry goes to protected while protected has room, or in place of a protected entry left unused for over
STALE times as long as the session took to come back (a session that ended). Protected entries that keep coming
back are never displaced that way, so a cache too small for every session keeps most of them instead of cycling
through all of them.
"""
from __future__ import annotations

import argparse
from collections import OrderedDict

from .. import settings
from ..states import (BLOCK, MARK_STRIDE, PAGE, ArenaRows, Entry, KVArena,  # noqa: F401  (the session cache's entries)
                      _bytes)

PROTECTED = 0.75   # of the budget that entries a request has hit may hold; the rest is probation
GHOSTS = 4096      # save points of evicted entries remembered
STALE = 2          # a protected entry gives way to a returning session left unused this many times its return time


def reserve(nbytes: int, device, pin: int = 2 ** 21):
    """Have the CUDA caching allocator hold `nbytes` as one block, so cache entries are carved from it: the cache
    grows by an entry per request, and a fresh device allocation can stall for 100s of ms. Returns a tensor of `pin`
    bytes in that block, for the caller to keep: the allocator gives a block back to the device only when nothing in it
    is in use, and it gives back every one it can whenever a CUDA graph is captured."""
    import torch

    if nbytes < 4 * pin or torch.device(device).type != "cuda":
        return None
    block = torch.empty(nbytes, dtype=torch.uint8, device=device)
    start = block.data_ptr()
    del block
    pins = [torch.empty(pin, dtype=torch.uint8, device=device)]
    while not start <= pins[-1].data_ptr() < start + nbytes:   # the smaller free blocks there are fill up first
        pins.append(torch.empty(pin, dtype=torch.uint8, device=device))
    return pins[-1]


KEEP = 0.10   # of the device's memory that an "auto" cache leaves free, for requests larger than the warm-up's


def cache_size(text: str) -> float | str:
    """A --session-cache-gb value: a size in GiB, or "auto"."""
    if str(text).strip().lower() == "auto":
        return "auto"
    try:
        gib = float(text)
    except ValueError:
        gib = -1.0
    if not gib >= 0:
        raise argparse.ArgumentTypeError(f"--session-cache-gb takes 'auto' or a size in GiB, not {text!r}")
    return gib


def auto_bytes(free: int, total: int, reserved: int, allocated: int, peak: int, keep: float = KEEP) -> int:
    """Bytes an "auto" session cache takes: what the device has left once the weights, the graphs and the warm-up's
    peak work space are in (free on the device plus what the caching allocator holds unused, less that work space),
    less `keep` of the device's memory; 0 when that is under 512 MiB."""
    room = free + (reserved - allocated) - (peak - allocated) - int(keep * total)
    return room if room >= 2 ** 29 else 0


def _marks_of(media) -> dict[int, int]:
    """What the pictures and clips of a prefix (Plan.media_keys) add to its hashes: block -> a number of those that lie
    in it, where they start and end."""
    out: dict[int, int] = {}
    for lo, hi, key in media or ():
        for k in range(lo // BLOCK, (hi - 1) // BLOCK + 1):
            out[k] = hash((out.get(k, 0), lo, hi, key))
    return out


def _blocks(tokens, media=None) -> list[int]:
    """Chained hashes of a prefix, one more than its whole blocks: the k-th stands for its first k * BLOCK tokens and
    the pictures among them. Made of integers only, so every process computes the same."""
    out, h, marks = [0], 0, _marks_of(media)
    for k in range(len(tokens) // BLOCK):
        h = hash((h, marks.get(k, 0), tuple(tokens[k * BLOCK: (k + 1) * BLOCK])))
        out.append(h)
    return out


def chain(plan) -> list[int]:
    """The block hashes of a plan's prefix, made once and kept on it (Plan.chain)."""
    if plan.chain is None:
        plan.chain = _blocks(plan.prefix, plan.media_keys)
    return plan.chain


def hashed(plan):
    """`plan`, with its hashes (`chain`) when it has a prefix: the batcher and the front ends ask for them on the thread
    that plans the request, so the GPU thread hashes no tokens. A plan without one gets its prefix from the engine
    (formats.base.rooted), and its hashes with it."""
    if getattr(plan, "prefix", None):
        chain(plan)
    return plan


def prefix_key(plan) -> tuple:
    """What stands for a plan's whole prefix, pictures included (`chain` ends with its last whole block)."""
    return _Hashes(plan.prefix, plan.media_keys, chain(plan)).key(len(plan.prefix))


def clear_of(media, pos: int, end: int) -> int:
    """`pos`, a place to cut a prefix of `end` tokens, moved out of the picture or clip it falls in: to where that one
    ends when the prefix goes on after it, else to the last whole block before it. With the batch-invariant products
    always the latter: every cut then lies on a whole block, as those products need it."""
    for lo, hi, _ in reversed(media or ()):   # from the last on: a step back may land in the one before
        if lo < pos < hi:
            pos = hi if hi < end and not settings.batch_invariant else lo // BLOCK * BLOCK
    return pos


class _Hashes:
    """The index keys of a prefix: key(pos) identifies tokens[:pos] and the pictures that begin among them."""

    def __init__(self, tokens, media=None, blocks: list | None = None):
        self.tokens = tokens
        self.media = media or ()
        self.blocks = _blocks(tokens, media) if blocks is None else blocks

    @classmethod
    def of(cls, entry: Entry) -> "_Hashes":
        if entry.blocks is None:
            entry.blocks = _blocks(entry.tokens, entry.media)
        return cls(entry.tokens, entry.media, entry.blocks)

    def key(self, pos: int):
        k = pos // BLOCK   # the hash up to this block holds the pictures that begin before it: its own follow, up to pos
        begun = tuple((lo, hi, key) for lo, hi, key in self.media if k * BLOCK <= lo < pos)
        return pos, hash((self.blocks[k], begun, tuple(self.tokens[k * BLOCK: pos])))


def same_start(tokens, media, others, their_media, pos: int) -> bool:
    """Whether two prefixes agree on their first `pos` tokens and the pictures among them (Plan.media_keys). Block
    hashes (`chain`) only say where to look: they are short enough that two pictures can be made to have the same."""
    upto = lambda spans: [s for s in spans or () if s[0] < pos]   # noqa: E731
    return tokens[:pos] == others[:pos] and upto(media) == upto(their_media)


def _free(entry) -> None:
    """Give an entry's rows back to its store (entries that hold their own tensors have nothing to give)."""
    free = getattr(entry.kv, "free", None)
    if free is not None:
        free()


class SessionCache:
    def __init__(self, budget_bytes: int, min_tokens: int = 2048, stride: int = MARK_STRIDE, margin: int = 32):
        self.budget = budget_bytes
        self.min_tokens = min_tokens
        self.stride = stride
        self.margin = margin
        self.entries: OrderedDict[int, Entry] = OrderedDict()
        self.index: dict[tuple, int] = {}
        self.positions: dict[int, int] = {}
        self.used = 0
        self._next = 0
        self.hits = self.misses = self.saved_tokens = 0
        self.evictions = self.replaced = 0
        self.probation: set[int] = set()   # entries no request has hit yet
        self.pbytes = 0                    # bytes the probation entries hold
        self.store = None                  # a KVArena the entries keep their keys and values in (`attach`)
        self.pinned: set[int] = set()      # ids of entries a forward being set up reads: `reserve` leaves them
        self.held: list = []               # entries out of the cache that a forward reads: their rows go back at `unpin`
        self.clock = 0                     # lookups so far
        self.seen: dict[int, int] = {}     # entry id -> the lookup that last used it
        self.ghosts: OrderedDict[tuple, int] = OrderedDict()   # save point of an evicted entry -> when it was used
        self.gpos: dict[int, int] = {}     # positions of the ghosts, with counts
        self.returning = 0                 # misses that extended a ghost

    def attach(self, store) -> None:
        """Keep the saved keys and values in `store` (a KVArena): the budget becomes its capacity, and a save
        reserves its rows before the forward that writes them."""
        self.store = store
        self.budget = store.capacity

    def reserve(self, need: dict, keep=()):
        """Rows of the store for a state about to be saved (kind -> count), as ArenaRows, evicting what it needs room
        from (probation first, least recently used first) but no entry in `keep` or `pinned`; None when it does not
        fit even then."""
        skip = self.pinned | {id(e) for e in keep if e is not None}
        while True:
            rows = self.store.alloc(need)
            if rows is not None:
                return ArenaRows(self.store, rows)
            eid = self._victim(skip=skip)
            if eid is None:
                return None
            self._evict(eid)

    @property
    def hbudget(self) -> int:
        """Bytes the protected entries may hold, read from the budget when used: an engine with an automatic size
        sets the budget after it builds the cache."""
        return int(self.budget * PROTECTED)

    def mark(self, n_prefix: int, start: int = 0, media=None) -> int | None:
        """Where to save the state of a prefix of n tokens that starts computing at `start`: the last stride multiple
        a margin before its end, so an agent's next step (the same text with more after it) and a repeat of the same
        prefix with other questions both find it, clear of the prefix's pictures (`media`, Plan.media_keys). None for a
        prefix too short, and in a cache with no room at all (an "auto" one on a full card)."""
        if n_prefix < self.min_tokens or not self.budget:
            return None
        m = clear_of(media, (n_prefix - self.margin) // self.stride * self.stride, n_prefix)
        return m if start < m < n_prefix else None

    def marks(self, n_prefix: int, start: int = 0, media=None) -> tuple[int, ...]:
        """The last stride mark and the one before it. The last is where a request that only extends this prefix
        resumes from; the earlier one is what a request that shares the prefix but diverges before the last mark
        still matches -- a shared preamble with a different tail, which otherwise hits nothing and recomputes the
        whole trunk. Both are stride multiples, so the graph path's ladder could carry them too."""
        m = self.mark(n_prefix, start, media)
        if m is None:
            return ()
        previous = clear_of(media, m - self.stride, m)
        return (previous, m) if previous > start else (m,)

    def match(self, tokens, media = None, blocks: list | None = None) -> tuple[Entry | None, int]:
        """The entry and position to resume `tokens` (a prefix) from: the furthest saved position, at most one
        token before the end, whose tokens and pictures (`media`, Plan.media_keys) all match. `blocks`: the prefix's
        block hashes when they are made already (`chain`)."""
        self.clock += 1
        eid, pos = self._find(tokens, media, blocks)
        if eid is None:
            self.misses += 1
            return None, 0
        self.entries.move_to_end(eid)
        self.seen[eid] = self.clock
        self._promote(eid)
        self.hits += 1
        self.saved_tokens += pos
        return self.entries[eid], pos

    def peek(self, tokens, media = None, blocks: list | None = None) -> int:
        """The position `match` would resume `tokens` from (0 for none), without counting a lookup or using an entry."""
        return self._find(tokens, media, blocks)[1]

    def _find(self, tokens, media, blocks: list | None) -> tuple[int | None, int]:
        if len(tokens) < self.min_tokens or not self.entries:
            return None, 0
        hashes = _Hashes(tokens, media, blocks)
        for pos in sorted((p for p in self.positions if p < len(tokens)), reverse=True):
            eid = self.index.get(hashes.key(pos))
            if eid is not None and same_start(self.entries[eid].tokens, self.entries[eid].media, tokens, media, pos):
                return eid, pos
        return None, 0

    def insert(self, entry: Entry, parent: Entry | None = None) -> None:
        """Keep `entry`, evicting the least recently used ones it needs room from; `parent`, the entry the request
        that saved it resumed from, goes first when `entry` covers its tokens, unless it is a shared start.

        A new entry enters probation unless the request resumed from an entry of its own or `entry` is a shared start:
        that prefix has already been reused, so it goes to protected and one-off requests cannot push it out. A new
        entry that extends a ghost goes to protected too when `_admit` says so. Protected is capped at `PROTECTED` of
        the budget, and the least recently used of it falls back to probation when it is over. Eviction takes
        probation first."""
        if entry.bytes > self.budget or not entry.states:
            _free(entry)
            return
        if parent is not None and parent.shared:
            parent = None
        if parent is not None and len(parent.tokens) <= len(entry.tokens) \
                and same_start(entry.tokens, entry.media, parent.tokens, parent.media, len(parent.tokens)):
            eid = next((k for k, e in self.entries.items() if e is parent), None)
            if eid is not None:
                self._remove(eid)
                self.replaced += 1
        back = self._came_back(entry) if parent is None else None
        while self.used + entry.bytes > self.budget and self.entries:
            self._evict(self._victim())
        eid = self._next
        self._next += 1
        self.entries[eid] = entry
        self.used += entry.bytes
        self.seen[eid] = self.clock
        if back is not None:
            self.returning += 1
        if parent is None and not entry.shared and (back is None or not self._admit(eid, self.clock - back)):
            self.probation.add(eid)
            self.pbytes += entry.bytes
        else:
            self._demote_over_share(eid)
        hashes = _Hashes.of(entry)
        for pos in entry.states:
            self.index[hashes.key(pos)] = eid
            self.positions[pos] = self.positions.get(pos, 0) + 1

    def _admit(self, eid: int, interval: int) -> bool:
        """Whether entry `eid`, of a session that came back after `interval` lookups, goes to protected: when it fits
        protected's share, or when the least recently used protected entry has gone unused for over STALE times
        that long."""
        if self.used - self.pbytes <= self.hbudget:
            return True
        oldest = next((k for k in self.entries if k not in self.probation and k != eid), None)
        return oldest is not None and self.clock - self.seen.get(oldest, 0) > STALE * max(1, interval)

    def give_way(self, began: int) -> bool:
        """Evict for work that finds no other memory, down to a quarter of the budget under `began`, the bytes the cache
        held when the work began: what it saved itself counts too, so when it runs again it begins with less, and the fifth
        time at the latest with nothing. False when it began with nothing, or when the entries keep rows of a store, which
        holds its memory whatever is in it."""
        if self.store is not None or not began:
            return False
        rest = began - (self.budget + 3) // 4
        while self.entries and self.used > rest:
            self._evict(self._victim())
        return True

    def _evict(self, eid: int) -> None:
        """Remove an entry the budget needs room from, its save points kept as ghosts."""
        entry = self.entries[eid]
        hashes = _Hashes.of(entry)
        when = self.seen.get(eid, self.clock)
        for pos in entry.states:
            key = hashes.key(pos)
            if key not in self.ghosts:
                self.gpos[pos] = self.gpos.get(pos, 0) + 1
            self.ghosts[key] = when
            self.ghosts.move_to_end(key)
        while len(self.ghosts) > GHOSTS:
            key, _ = self.ghosts.popitem(last=False)
            self._forget(key[0])
        self._remove(eid)
        self.evictions += 1

    def _came_back(self, entry: Entry) -> int | None:
        """When an evicted entry whose save point `entry` extends was last used (the latest of several), its ghosts
        dropped; None when there is none."""
        if not self.ghosts:
            return None
        hashes = _Hashes.of(entry)
        back = None
        for pos in [p for p in self.gpos if p <= len(entry.tokens)]:
            when = self.ghosts.pop(hashes.key(pos), None)
            if when is not None:
                self._forget(pos)
                back = when if back is None else max(back, when)
        return back

    def _forget(self, pos: int) -> None:
        n = self.gpos.get(pos, 0) - 1
        if n > 0:
            self.gpos[pos] = n
        else:
            self.gpos.pop(pos, None)

    def _demote_over_share(self, keep: int | None = None) -> None:
        """While protected holds more than its share of the budget, its least recently used entry falls back to
        probation (`keep` is the entry just placed there)."""
        while self.used - self.pbytes > self.hbudget:
            oldest = next((k for k in self.entries if k not in self.probation and k != keep), None)
            if oldest is None:
                break
            self.probation.add(oldest)
            self.pbytes += self.entries[oldest].bytes

    def _victim(self, probation_only: bool = False, skip=frozenset()) -> int:
        """The entry to evict: the least recently used one in probation, else the least recently used overall;
        entries whose id is in `skip` stay."""
        for eid, e in self.entries.items():
            if eid in self.probation and id(e) not in skip:
                return eid
        if probation_only:
            return None
        return next((eid for eid, e in self.entries.items() if id(e) not in skip), None)

    def _promote(self, eid: int) -> None:
        """A hit moves an entry from probation to protected, and protected gives back what it holds over its share."""
        if eid not in self.probation:
            return
        entry = self.entries[eid]
        self.probation.discard(eid)
        self.pbytes -= entry.bytes
        self._demote_over_share(eid)

    def _let_go(self, entry) -> None:
        """Give an entry's rows back to the store, or, while a forward still reads it (pinned), once it is done."""
        if id(entry) in self.pinned:
            self.held.append(entry)
        else:
            _free(entry)

    def unpin(self) -> None:
        """The forward that pinned entries is done with them: the pins go, and so do the rows of the entries out of the
        cache that it read: one that left while pinned (a replaced parent, an eviction), one saved for it alone."""
        self.pinned.clear()
        for entry in self.held:
            _free(entry)
        self.held.clear()

    def _remove(self, eid: int) -> None:
        entry = self.entries.pop(eid)
        self.seen.pop(eid, None)
        self._let_go(entry)
        self.used -= entry.bytes
        if eid in self.probation:
            self.probation.discard(eid)
            self.pbytes -= entry.bytes
        hashes = _Hashes.of(entry)
        for pos in entry.states:
            key = hashes.key(pos)
            if self.index.get(key) == eid:
                del self.index[key]
            n = self.positions.get(pos, 0) - 1
            if n > 0:
                self.positions[pos] = n
            else:
                self.positions.pop(pos, None)

    def clear(self) -> None:
        """Drop every entry (requests that already matched one keep their reference; with a store its rows go back to
        it once nothing reads them)."""
        for e in self.entries.values():
            self._let_go(e)
        self.entries.clear()
        self.index.clear()
        self.positions.clear()
        self.probation.clear()
        self.seen.clear()
        self.ghosts.clear()
        self.gpos.clear()
        self.used = 0
        self.pbytes = 0

    def stats(self) -> dict:
        return {"entries": len(self.entries), "bytes": self.used, "probation": len(self.probation),
                "protected": len(self.entries) - len(self.probation), "hits": self.hits, "misses": self.misses,
                "saved_tokens": self.saved_tokens, "evictions": self.evictions, "replaced": self.replaced,
                "returning": self.returning}


class Streams:
    """Live streams (formats.base.Stream) by key: each one's start (the tokens it was opened with), every token it
    holds, and the backbone state before its last token (an Entry), where its next part resumes, computing that token
    again. When the held states pass `budget` bytes the streams fed least recently go first. A stream that ended or
    went is remembered for a while (`GHOSTS` keys), so a part that comes after is refused rather than taken for a new
    stream's first."""

    def __init__(self, budget: int):
        self.budget = budget
        self.held: OrderedDict = OrderedDict()   # key -> (start, tokens, entry)
        self.gone: OrderedDict = OrderedDict()   # key -> why it went
        self.used = 0

    def get(self, key: str):
        """(start, tokens, entry) of a held stream, None for a new key; ValueError for one that went."""
        if key in self.gone:
            raise ValueError(f"stream {key!r} {self.gone[key]}; open a new one")
        held = self.held.get(key)
        if held is not None:
            self.held.move_to_end(key)
        return held

    def put(self, key: str, start: list, tokens: list, entry) -> None:
        self._drop(key, None)
        self.held[key] = (start, tokens, entry)
        self.used += entry.bytes
        while self.used > self.budget and len(self.held) > 1:
            self._drop(next(iter(self.held)), f"went to make room (the held streams passed {self.budget} bytes)")

    def end(self, key: str) -> None:
        self._drop(key, "ended")

    def _drop(self, key: str, why: str | None) -> None:
        held = self.held.pop(key, None)
        if held is not None:
            self.used -= held[2].bytes
        if why is not None:
            self.gone[key] = why
            while len(self.gone) > GHOSTS:
                self.gone.popitem(last=False)

    def clear(self) -> None:
        """Let every held stream go (/flush_cache): a later part of one is refused, not taken for a new stream's first."""
        for key in list(self.held):
            self._drop(key, "was let go by /flush_cache")

    def stats(self) -> dict:
        return {"streams": len(self.held), "bytes": self.used}

# SPDX-License-Identifier: Apache-2.0
