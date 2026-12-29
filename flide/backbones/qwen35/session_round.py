"""A round of session requests (states.SessionItem) laid out for the session flat graph of length T (graphs.py): host
work in numpy alone, so it is checked without a GPU.

The stream holds the prefixes in three levels, then the branches, then padding:

    [segment 1 of every request | segment 2 | segment 3 | every branch | padding]

A request's prefix is cut where its state is saved: segment 1 runs to its earlier save point, segment 2 to its last one,
segment 3 is the rest. Gated DeltaNet runs one level after the other, each segment from the state an earlier one left,
the first from a saved state or from zero.

Requests of a round that share a start compute it once. One of them runs it, with a cut where it ends; each of the
others (`trunk`) has no segment for it: its first one lies a level further down, starts from the state at that cut and
finds its convolution's predecessors in the other request's last tokens.

Full attention reads a request's whole prefix from the request's own region of a context buffer: the saved keys and
values, then those its segments compute. A shared start is copied there inside the graph from the region of the request
that ran it (`copies`, kernels/context.py), so the attention kernels see one range of prefix keys however the prefix came
about.
"""
from __future__ import annotations

import numpy as np

from ... import settings
from ...kernels.context import ROWS
from ...states import BLOCK, ROUND_ROWS, SessionItem

SESSION_REQUESTS = 16      # requests per replay
SESSION_CTX = ROUND_ROWS   # rows of the context buffer: one replay lays out what a round may
COPIES = SESSION_CTX // ROWS + 3 * SESSION_REQUESTS   # runs of rows copied in it (kernels/context.py)
# flat graphs: stream lengths; from 2048 tokens up the padding at the end is at most 1/16 of the round (every token
# of padding costs as much as a real one in the matrix products)
FLAT_LADDER = (tuple(range(128, 512, 64)) + tuple(range(512, 2048, 128)) + tuple(range(2048, 4096, 128))
               + tuple(range(4096, 8192, 256)) + tuple(range(8192, 16385, 512)))


def session_dims(T: int) -> tuple[int, int, int]:
    """Session flat graph of length T: prefix slots (three levels of SESSION_REQUESTS), branch slots, chunk-list
    length."""
    chunks = T // 32 + 16
    return 3 * SESSION_REQUESTS, chunks, chunks + SESSION_REQUESTS


def session_fields(T: int) -> list[tuple[str, int]]:
    """The int32 inputs of the session flat graph of length T, by name and size, in the order they are staged."""
    R = SESSION_REQUESTS
    P, B, C = session_dims(T)
    S = P + B
    return [("ids", T), ("pos", T), ("pos3", 3 * T), ("job", T), ("branch", T), ("ranges", 4 * T), ("src", 3 * T),
            ("cu", S + 1), ("offsets", S + 1), ("h0", S - R), ("chunks", 2 * C), ("reads", S), ("ctx", T),
            ("resume", R), ("snap", R), ("snapconv", 4 * R), ("snap2", R), ("snapconv2", 4 * R),
            ("copies", 3 * COPIES)]


def chunk_list(lens, offsets, chunks) -> None:
    """The chunk list of slots of `lens` tokens (kernels/gdn.py): (slot, chunk) for every chunk, then chunks of the last
    slot, which is empty; `offsets` [slots + 1] gets each slot's first chunk."""
    nch = -(-lens // BLOCK)
    offsets[0] = 0
    offsets[1:] = np.cumsum(nch)
    total = int(offsets[-1])
    slot = np.repeat(np.arange(len(lens)), nch)
    chunks[:total, 0] = slot
    chunks[:total, 1] = np.arange(total) - offsets[:-1][slot]
    chunks[total:, 0] = len(lens) - 1
    chunks[total:, 1] = 0


class SessionRound:
    """Where every token of a round goes. A request with one branch runs it with its prefix as one sequence (`seq`; with
    the batch-invariant products a branch stays a branch, as when it has siblings), so `branches[j]` is then empty;
    `cuts[j]` are the bounds (start, end 1, end 2, end) of its segments, `ctx[j]` the first row of its region of the
    context buffer. ValueError for a request that starts where no other ends a segment."""

    def __init__(self, items):
        self.items = [it if isinstance(it, SessionItem) else SessionItem(*it) for it in items]
        self.branches, self.cuts, self.ctx = [], [], []
        self.ctx_rows = 0
        for j, it in enumerate(self.items):
            one = len(it.suffixes) == 1 and not settings.batch_invariant
            end = len(it.prefix) + (len(it.suffixes[0]) if one else 0)
            self.branches.append([] if one else it.suffixes)
            self.ctx.append(self.ctx_rows)
            self.ctx_rows += end
            last = it.mark if it.mark and it.mark > it.start else end
            if it.trunk is None:
                self.cuts.append((it.start, it.earlier or last, last, end))
            elif self._slot_at(it.trunk, it.start) < SESSION_REQUESTS:   # it starts from a first segment's end
                self.cuts.append((it.start, it.start, last, end))
            else:
                self.cuts.append((it.start, it.start, it.start, end))

    def seq(self, j: int) -> list:
        """The tokens request j runs as one sequence: its prefix, and behind it the one branch it has."""
        it = self.items[j]
        return it.prefix if self.branches[j] or not it.suffixes else it.prefix + it.suffixes[0]

    def _slot_at(self, j: int, pos: int) -> int:
        """The slot whose final state is request j's at `pos`: its segment that ends there."""
        for level, (lo, hi) in enumerate(zip(self.cuts[j], self.cuts[j][1:])):
            if lo < hi == pos:
                return level * SESSION_REQUESTS + j
        raise ValueError(f"request {j} of the round ends no segment at {pos}: its segments are cut at {self.cuts[j]}")

    def saves(self, j: int) -> tuple[int | None, int | None]:
        """(last, earlier) save point of request j, None for one it does not have."""
        it, (start, one, two, _) = self.items[j], self.cuts[j]
        last = it.mark if it.mark and it.mark == two and two > start else None
        return last, one if last and start < one < two else None

    def fits(self) -> int | None:
        """Length of the graph the round fits, or None."""
        if not self.items or len(self.items) > SESSION_REQUESTS or self.ctx_rows >= SESSION_CTX:
            return None
        lens = [hi - lo for c in self.cuts for lo, hi in zip(c, c[1:])] + [len(b) for bs in self.branches for b in bs]
        tokens, chunks, nb = sum(lens), sum(-(-n // BLOCK) for n in lens), sum(map(len, self.branches))
        for T in FLAT_LADDER:
            _, B, C = session_dims(T)
            # a branch slot for the padding and one empty slot for the padded chunk list
            if T >= tokens and nb + 2 <= B and chunks + -(-(T - tokens) // BLOCK) <= C:
                return T
        return None

    def row(self, j: int, q: int, T: int) -> int:
        """Stream row of token q of request j's sequence; before its start, the row its predecessor has in the request
        it shares that start with, or T + a row of the saved convolution windows; -1 before the first token."""
        start = self.cuts[j][0]
        if q < 0:
            return -1
        if q < start:
            it = self.items[j]
            if it.trunk is not None:
                return self.row(it.trunk, q, T)
            return T + 3 * j + (start - q - 1) if it.entry is not None and start - q <= 3 else -1
        level = next(k for k in range(3) if q < self.cuts[j][k + 1])
        return self.at[level][j] + q - self.cuts[j][level]

    def rows(self, j: int):
        """Stream rows of the tokens of its sequence request j runs itself, in order."""
        return np.concatenate([np.arange(at[j], at[j] + hi - lo)
                               for at, lo, hi in zip(self.at, self.cuts[j], self.cuts[j][1:])])

    def _copies(self, copies) -> None:
        """The row copies that complete every context region: a request's shared start from the regions of those that ran
        it, each part from the one that ran it itself (so no copy waits for another)."""
        n = 0
        for j, it in enumerate(self.items):
            up, hi = it.trunk, it.start
            while up is not None:
                above = self.items[up]
                lo = above.start if above.trunk is not None else 0
                at = np.arange(lo, hi, ROWS)
                copies[:, n: n + len(at)] = self.ctx[up] + at, self.ctx[j] + at, np.minimum(ROWS, hi - at)
                n += len(at)
                up, hi = above.trunk, lo
        copies[:, n:] = 0

    def _turn(self, j: int, lo: int, hi: int):
        """Rotary positions [3, hi - lo] of tokens lo to hi of request j's sequence, or [hi - lo] for text."""
        media = self.items[j].media
        ar = np.arange(lo, hi)
        if media is None:
            return ar
        _, rope, offset = media
        P = len(self.items[j].prefix)
        out = np.repeat((ar + offset)[None], 3, 0)
        k = max(0, min(hi, P) - lo)
        out[:, :k] = np.asarray(rope).reshape(3, P)[:, lo: lo + k]
        return out

    def fill(self, T: int, col: dict, spots=None) -> None:
        """Write the round into the graph's inputs `col` (name -> int32 array, `session_fields`): per token its id,
        position, rotary position, request and branch, key ranges (its prefix in the context buffer, its branch in the
        stream), context row and the three predecessors its convolution reads; per slot its length, chunks and the slot
        its state comes from; the reads, the last token of every branch (`spots[j]`: positions of request j's sequence
        in place of its last token, or None); the save points (-1 at the slots that save nothing); the copies of shared
        starts."""
        R = SESSION_REQUESTS
        P, B, C = session_dims(T)
        ids, pos, job, br, ctx, reads = (col[k] for k in ("ids", "pos", "job", "branch", "ctx", "reads"))
        pos3, r, src = col["pos3"].reshape(3, T), col["ranges"].reshape(4, T), col["src"].reshape(3, T)
        h0 = col["h0"]
        lens = np.zeros(P + B, np.int64)
        n = len(self.items)
        self.at, at = [], 0
        for level in range(3):
            size = [c[level + 1] - c[level] for c in self.cuts]
            self.at.append((at + np.cumsum([0] + size))[:n].tolist())
            lens[level * R: level * R + n] = size
            at += sum(size)

        def tokens(j, row, toks, first, turn):
            """Rows of tokens at positions `first` on of request j; the predecessors of the first three are looked up."""
            s = slice(row, row + len(toks))
            here = np.arange(row, row + len(toks))
            ids[s] = toks
            pos[s] = np.arange(first, first + len(toks))
            pos3[:, s] = turn
            job[s] = j
            for d in (1, 2, 3):
                src[d - 1, s] = here - d
                for i in range(min(d, len(toks))):
                    src[d - 1, row + i] = self.row(j, first + i - d, T)
            return s, here

        seqs = [self.seq(j) for j in range(n)]
        for level in range(3):
            for j, c in enumerate(self.cuts):
                lo, hi = c[level], c[level + 1]
                if lo == hi:
                    continue
                s, _ = tokens(j, self.at[level][j], seqs[j][lo:hi], lo, self._turn(j, lo, hi))
                br[s] = -1
                r[0, s] = self.ctx[j]
                r[1, s] = self.ctx[j] + np.arange(lo + 1, hi + 1)
                r[2:, s] = 0
                ctx[s] = np.arange(self.ctx[j] + lo, self.ctx[j] + hi)
        nread = b = 0
        for j, branches in enumerate(self.branches):
            end = self.cuts[j][3]
            if not branches:
                for q in spots[j] if spots and spots[j] is not None else (end - 1,):
                    reads[nread] = self.row(j, q, T)
                    nread += 1
            for toks in branches:
                media = self.items[j].media
                turn = np.arange(end, end + len(toks)) + (media[2] if media is not None else 0)
                s, here = tokens(j, at, toks, end, turn)
                br[s] = b
                r[0, s] = self.ctx[j]
                r[1, s] = self.ctx[j] + end
                r[2, s] = at
                r[3, s] = here + 1
                ctx[s] = SESSION_CTX - 1
                lens[P + b] = len(toks)
                h0[2 * R + b] = self._slot_at(j, end)
                reads[nread] = here[-1]
                nread += 1
                at += len(toks)
                b += 1
        if at < T:   # padding: its own sequence, each token its own job attending only to itself
            s, here = slice(at, T), np.arange(at, T)
            for column in (ids, pos, pos3, r[:2]):
                column[..., s] = 0
            job[s], br[s], ctx[s], src[:, s] = -1 - here, -2, SESSION_CTX - 1, -1
            r[2, s], r[3, s] = here, here + 1
            lens[P + b] = T - at
            h0[2 * R + b] = 0
            b += 1
        h0[2 * R + b:] = 0
        reads[nread:] = 0

        h0[: 2 * R] = np.concatenate([np.arange(R), np.arange(R)])
        zero = T + 3 * R   # the row of zeros behind the saved convolution windows
        # -1 at a save slot no request uses: the graph saves nothing there (kernels/saves.py)
        for name, fill in (("resume", R), ("snap", -1), ("snap2", -1), ("snapconv", -1), ("snapconv2", -1)):
            col[name][:] = fill
        for j, it in enumerate(self.items):
            start, one, two, end = self.cuts[j]
            if one < two and start == one:   # segments 2 and 3 start from the last segment that has tokens
                h0[j] = self._slot_at(it.trunk, start)
            if two < end:
                h0[R + j] = self._slot_at(j, two) if start < two else self._slot_at(it.trunk, start)
            if it.entry is not None:
                col["resume"][j] = j
            for mark, snap, conv in zip(self.saves(j), ("snap", "snap2"), ("snapconv", "snapconv2")):
                if mark is not None:
                    col[snap][j] = self._slot_at(j, mark)
                    back = [self.row(j, mark - d, T) for d in (1, 2, 3, 4)]
                    col[conv][4 * j: 4 * j + 4] = [q if q >= 0 else zero for q in back]
        col["cu"][0] = 0
        col["cu"][1:] = np.cumsum(lens)
        chunk_list(lens, col["offsets"], col["chunks"].reshape(C, 2))
        self._copies(col["copies"].reshape(3, COPIES))

# SPDX-License-Identifier: Apache-2.0
