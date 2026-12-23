"""A stand-in for the session flat graphs in whole numbers, on the CPU. A replay is followed exactly as the graph runs it
(session_round.py's inputs: recurrence slot by slot, convolution through the predecessor index, keys in the context
buffer, copies of shared starts, key ranges), with a hash in place of every sum, so a token's number is its request's
history and nothing else: two runs agree on it only when they agree on every token before it, in order."""
from __future__ import annotations

import numpy as np

from flide.backbones.qwen35.session_round import (COPIES, SESSION_CTX, SESSION_REQUESTS, SessionRound, session_dims,
                                                       session_fields)
from flide.states import BLOCK


def step(state: int, tok: int, back) -> int:
    """The recurrence's state after a token whose convolution reads the three tokens `back` before it."""
    return hash((state, tok, *back))


def alone(tokens) -> list[int]:
    """States before each token of a sequence run by itself from its start, and after the last."""
    out = [0]
    for q, t in enumerate(tokens):
        out.append(step(out[-1], t, [tokens[q - d] if q >= d else -1 for d in (1, 2, 3)]))
    return out


def saved(tokens, pos: int) -> dict:
    """What a state saved at `pos` holds: the state, the last tokens before it, newest first, and the keys."""
    s = alone(tokens[:pos])
    return {"S": s[pos], "conv": [tokens[pos - d] if pos >= d else -1 for d in (1, 2, 3)], "kv": s[1: pos + 1]}


def replay(items) -> tuple[list, list, SessionRound]:
    """One round: (the numbers at every read, in order; per request {save point: (state, last four tokens, keys up to
    it)}; the round). Every query's keys are checked on the way: its prefix, then its branch up to itself."""
    rnd = SessionRound(items)
    T = rnd.fits()
    assert T is not None
    R = SESSION_REQUESTS
    P, B, C = session_dims(T)
    col = {k: np.full(n, -7, np.int64) for k, n in session_fields(T)}
    rnd.fill(T, col)
    ids, src = col["ids"], col["src"].reshape(3, T)
    r, cu = col["ranges"].reshape(4, T), col["cu"]
    windows = {T + 3 * j + d: it.entry.states[it.start]["conv"][d]
               for j, it in enumerate(rnd.items) if it.entry is not None for d in range(3)}
    tok = lambda q: -1 if q < 0 else int(ids[q]) if q < T else windows[q]   # noqa: E731
    # the recurrence: level by level, a slot from the state its index names
    last, number = np.zeros(P + B, object), np.zeros(T, object)
    listed = {(int(s), int(c)) for s, c in col["chunks"].reshape(C, 2)[: int(col["offsets"][-1])]}
    for slot in range(P + B):
        lo, hi = int(cu[slot]), int(cu[slot + 1])
        if lo == hi:
            continue
        assert {(slot, c) for c in range(-(-(hi - lo) // BLOCK))} <= listed
        if slot < R:
            j = int(col["resume"][slot])
            state = 0 if j == R else rnd.items[j].entry.states[rnd.items[j].start]["S"]
        else:
            up = int(col["h0"][slot - R])
            assert up < (slot // R * R if slot < P else P), "a slot starts from one of an earlier level"
            assert cu[up] < cu[up + 1] or ids[lo] == 0, "a slot starts from one that ran"
            state = last[up]
        for t in range(lo, hi):
            state = number[t] = step(state, int(ids[t]), [tok(int(src[d, t])) for d in range(3)])
        last[slot] = state
    # the keys: saved ones, those the round computes, the copies of shared starts
    ctx = np.zeros(SESSION_CTX, object)
    for j, it in enumerate(rnd.items):
        if it.entry is not None:
            ctx[rnd.ctx[j]: rnd.ctx[j] + it.start] = it.entry.kv[: it.start]
    ctx[col["ctx"].astype(np.int64)] = number
    copies = col["copies"].reshape(3, COPIES)
    wrote, read = set(), set()
    for a, b, n in copies.T[copies[2] > 0]:
        read.update(range(a, a + n))
        wrote.update(range(b, b + n))
        ctx[b: b + n] = ctx[a: a + n]
    assert not wrote & read, "no copy waits for another"
    seqs = [alone(rnd.seq(j)) for j in range(len(rnd.items))]
    for t in range(T):
        j, pos = int(col["job"][t]), int(col["pos"][t])
        keys = [*ctx[r[0, t]: r[1, t]], *number[r[2, t]: r[3, t]]]
        if j < 0:   # padding sees itself
            assert keys == [number[t]]
            continue
        prefix = seqs[j][1:]
        if col["branch"][t] < 0:
            want = prefix[: pos + 1]
        else:
            full = len(prefix)
            want = prefix + list(number[t - (pos - full): t + 1])
        assert keys == want, f"token {pos} of request {j} sees other keys than it does alone"
    n = sum(max(1, len(b)) for b in rnd.branches)
    saves = []
    for j, it in enumerate(rnd.items):
        got = {}
        for mark, snap, conv in zip(rnd.saves(j), ("snap", "snap2"), ("snapconv", "snapconv2")):
            if mark is not None:
                rows = col[conv][4 * j: 4 * j + 4]
                got[mark] = (last[int(col[snap][j])], [-1 if q == T + 3 * R else tok(int(q)) for q in rows],
                             list(ctx[rnd.ctx[j]: rnd.ctx[j] + len(it.prefix)]))
        saves.append(got)
    return [number[int(q)] for q in col["reads"][:n]], saves, rnd

# SPDX-License-Identifier: Apache-2.0
