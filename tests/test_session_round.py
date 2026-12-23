"""Session flat rounds on the CPU, in whole numbers (session_model.py): whatever requests share a replay, and wherever
each starts, every read and every saved state is what the request gets alone."""
import random
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from session_model import alone, replay, saved  # noqa: E402

from flide import settings  # noqa: E402
from flide.backbones.qwen35.session_round import SESSION_REQUESTS, SessionRound  # noqa: E402
from flide.runtime.session import SessionCache  # noqa: E402
from flide.states import Entry, SessionItem  # noqa: E402

CACHE = SessionCache(1 << 30, min_tokens=256)


def entry(tokens, pos):
    got = saved(tokens, pos)
    return Entry(tokens[:pos], {pos: {"S": got["S"], "conv": got["conv"]}}, got["kv"])


def expect(items):
    """What each request gets alone: the number at the last token of every branch."""
    return [alone(it.prefix + s)[-1] for it in items for s in it.suffixes]


def check(items):
    reads, saves, rnd = replay(items)
    assert reads == expect(rnd.items)
    for j, (it, got) in enumerate(zip(rnd.items, saves)):
        states = alone(it.prefix)
        assert set(got) == {m for m in rnd.saves(j) if m is not None}
        for mark, (state, last, keys) in got.items():
            assert state == states[mark]
            assert last == [it.prefix[mark - d] if mark >= d else -1 for d in (1, 2, 3, 4)]
            assert keys == states[1:]
    return saves, rnd


def words(rng, n):
    return [rng.randrange(1, 50000) for _ in range(n)]


def branches(rng):
    return [words(rng, rng.randrange(1, 80)) for _ in range(rng.choice([1, 1, 2, 5]))]


@pytest.mark.parametrize("invariant", [False, True])
@pytest.mark.parametrize("seed", range(6))
def test_rounds_of_strangers(monkeypatch, seed, invariant):
    monkeypatch.setattr(settings, "batch_invariant", invariant)
    rng = random.Random(seed)
    items = []
    for _ in range(rng.randrange(1, 9)):
        prefix = words(rng, rng.randrange(260, 1500))
        start = rng.choice([0, 0, 64 * rng.randrange(1, len(prefix) // 64), rng.randrange(4, len(prefix) - 1)])
        marks = CACHE.marks(len(prefix), start)
        items.append(SessionItem(prefix, branches(rng), entry(prefix, start) if start else None, start,
                                 marks[-1] if marks else None, marks[0] if len(marks) > 1 else None))
    check(items)


@pytest.mark.parametrize("invariant", [False, True])
@pytest.mark.parametrize("seed", range(8))
def test_rounds_that_share_starts(monkeypatch, seed, invariant):
    """A rubric all of them read, a document some of them read after it, cuts on and off whole blocks, the carrier fresh
    or resumed: two levels of requests that start where another is."""
    monkeypatch.setattr(settings, "batch_invariant", invariant)
    rng = random.Random(100 + seed)
    first, second = (rng.randrange(600, 1400), rng.randrange(200, 700)) if seed % 2 else (640, 320)
    rubric, doc = words(rng, first), words(rng, second)
    n1, n2 = first, first + second
    start = rng.choice([0, 128, n1 - 5])
    held = entry(rubric, start) if start else None
    tail = lambda: words(rng, rng.randrange(1, 400))   # noqa: E731
    root = rubric + doc + tail()
    items = [SessionItem(root, branches(rng), held, start, n2, n1)]           # cut where the others start
    items.append(SessionItem(rubric + tail(), branches(rng), None, n1, None, None, 0))
    own = rubric + tail() + words(rng, 300)
    items.append(SessionItem(own, branches(rng), None, n1, CACHE.mark(len(own), n1), None, 0))
    items.append(SessionItem(rubric + doc + tail(), branches(rng), None, n2, None, None, 0))   # a level further down
    mid = rubric + words(rng, 90)
    items.append(SessionItem(mid + tail(), branches(rng), None, n1, len(mid), None, 0))        # itself a carrier
    items.append(SessionItem(mid + tail(), branches(rng), None, len(mid), None, None, 4))
    items.append(SessionItem(words(rng, 300), branches(rng), None, 0, 256))                    # a stranger beside them
    _, rnd = check(items)
    assert [len(rnd.rows(j)) for j in range(len(items))] == [len(rnd.seq(j)) - it.start for j, it in enumerate(items)]


def test_a_shared_start_runs_once():
    rng = random.Random(1)
    rubric = words(rng, 4096)
    items = [SessionItem(rubric + words(rng, 100), [[1], [2]], None, 0, 4096)]
    items += [SessionItem(rubric + words(rng, 100), [[1], [2]], None, 4096, None, None, 0) for _ in range(9)]
    assert SessionRound(items).fits() == 5120    # 4096 + 10 * 102 tokens; ten times the rubric fits no graph
    assert SessionRound([it._replace(start=0, trunk=None) for it in items]).fits() is None


def test_a_start_nobody_ends_at_is_refused():
    rng = random.Random(2)
    a = words(rng, 900)
    with pytest.raises(ValueError, match="ends no segment at 512"):
        SessionRound([SessionItem(a, [[1]], None, 0, 768), SessionItem(a, [[1]], None, 512, None, None, 0)])


def test_what_does_not_fit():
    rng = random.Random(3)
    one = SessionItem(words(rng, 300), [[1], [2]])
    assert SessionRound([one] * SESSION_REQUESTS).fits() == 4864 and SessionRound([one] * (SESSION_REQUESTS + 1)).fits() is None
    long = words(rng, 20000)
    assert SessionRound([SessionItem(long, [[1], [2]])]).fits() is None
    warm = SessionItem(long, [[1], [2]], entry(long, 19968), 19968)
    assert SessionRound([warm] * 3).fits() == 128 and SessionRound([warm] * 4).fits() is None   # the context buffer


def test_reads_inside_the_sequence_and_rotary_positions():
    """A live stream's part is read at positions of its own; pictures bring rotary positions, the branches after them."""
    rng = random.Random(4)
    from flide.backbones.qwen35.session_round import session_fields

    prefix = words(rng, 500)
    rope = np.arange(1500).reshape(3, 500) * 7
    items = [SessionItem(prefix, [[1, 2, 3], [4, 5]], entry(prefix, 256), 256, 400, None, None, (None, rope, -30)),
             SessionItem(prefix, [[6, 7, 8]], None, 0, None, None, None, (None, rope, -30)),
             SessionItem(words(rng, 90), [])]
    rnd = SessionRound(items)
    T = rnd.fits()
    col = {k: np.zeros(n, np.int64) for k, n in session_fields(T)}
    rnd.fill(T, col, spots=[None, None, [3, 70]])
    pos3 = col["pos3"].reshape(3, T)
    for j, it in enumerate(items[:2]):
        rows = rnd.rows(j)
        q = np.arange(it.start, it.start + len(rows))
        want = np.where(q < 500, rope[:, np.minimum(q, 499)], q - 30)
        assert (pos3[:, rows] == want).all()
    branch = np.flatnonzero((col["job"] == 0) & (col["branch"] >= 0))
    assert pos3[:, branch].tolist() == [[470, 471, 472, 470, 471]] * 3
    assert col["ids"][col["reads"][3:5]].tolist() == [items[2].prefix[3], items[2].prefix[70]]

# SPDX-License-Identifier: Apache-2.0
