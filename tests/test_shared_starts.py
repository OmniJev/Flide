"""Requests of one round that start alike compute the start once, and every answer is the one a request gets alone: the
engine's rounds and the session cache as they are, over a stand-in for the graphs in whole numbers (session_model.py),
on the CPU."""
import concurrent.futures as cf
import itertools
import random
import sys
import threading
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from session_model import alone, replay  # noqa: E402

from flide import settings  # noqa: E402
from flide.backbones.gemma4 import graphs as gemma4  # noqa: E402
from flide.backbones.qwen2.graphs import Qwen2Graphs  # noqa: E402
from flide.backbones.qwen2.session_graphs import SessionGraphs  # noqa: E402
from flide.backbones.qwen35.graphs import RequestGraphs  # noqa: E402
from flide.backbones.qwen35.session_round import SessionRound  # noqa: E402
from flide.formats.base import Plan, Read, Stream  # noqa: E402
from flide.runtime import engine as E  # noqa: E402
from flide.runtime.merge import MERGE_MIN_TOKENS, shared_tokens  # noqa: E402
from flide.runtime.online import Batcher, _Item, _Pending  # noqa: E402
from flide.runtime.session import SessionCache, chain  # noqa: E402
from flide.states import BLOCK  # noqa: E402


class Graphs:
    """The session graphs' interface over session_model.replay; `shared_starts` off as Gemma 4's and Qwen3's have it."""

    session_media = True

    def __init__(self, shared_starts=True):
        self.shared_starts = shared_starts
        self.rounds = []

    def sflat_shape(self, items):
        return SessionRound(items).fits()

    def run_sflat(self, items):
        if not self.shared_starts:
            assert all(it.trunk is None and it.earlier is None for it in items)
        reads, saves, rnd = replay(items)
        self.rounds.append(rnd)
        snaps = []
        for got in saves:
            states = {m: {"S": s, "conv": last[:3]} for m, (s, last, _) in sorted(got.items())}
            snaps.append([(max(got), (states, got[max(got)][2]))] if got else [])
        return np.array(reads, object), snaps


def engine(graphs, min_tokens=256):
    e = E.Engine.__new__(E.Engine)
    e._lock, e._slots = threading.RLock(), None
    e.sessions = SessionCache(1 << 30, min_tokens=min_tokens)
    e.backbone = SimpleNamespace(request_graphs=lambda: graphs, vision_positions=lambda ids, v: (np.zeros((3, len(ids))), 0))
    e.heads = {}
    return e


def words(rng, n):
    return [rng.randrange(1, 50000) for _ in range(n)]


def plan(prefix, rng, n=None, **kw):
    return Plan(prefix, [words(rng, rng.randrange(1, 40)) for _ in range(n or rng.choice([1, 2, 4]))], (Read(None),), **kw)


def run(e, plans, skip=()):
    """The round through the engine, every answer checked against the request alone: the stream rows of each replay."""
    got = e._run_sflat(plans, skip, e._shared_starts(plans, skip))
    for i, h in got.items():
        assert list(h) == [alone(plans[i].prefix + s)[-1] for s in plans[i].suffixes], f"plan {i}"
    graphs = e._graphs()
    rows = [[len(r.rows(j)) for j in range(len(r.items))] for r in graphs.rounds]
    graphs.rounds.clear()
    return got, rows


def test_a_burst_runs_its_rubric_once():
    rng = random.Random(0)
    e, rubric = engine(Graphs()), words(rng, 1000)
    plans = [plan(rubric + words(rng, 200 + 10 * k), rng) for k in range(8)]
    got, rows = run(e, plans)
    assert len(got) == 8 and len(rows) == 1, "one replay for all of them"
    cut = 1000 // BLOCK * BLOCK
    assert sum(r < len(p.prefix) for r, p in zip(rows[0], plans)) == 7      # seven start past the rubric
    assert e.sessions.hits == 7 and e.sessions.saved_tokens == 7 * cut
    assert len(e.sessions.entries) == 8                                     # and each saved a state of its own
    _, again = run(e, plans)
    assert len(again) == 1 and max(again[0]) < 340, "asked again, each resumes from its own"
    fresh = plan(rubric + words(rng, 500), rng)
    _, rows = run(e, [fresh])
    assert e.sessions.peek(fresh.prefix) > cut and rows[0][0] <= 1500 - cut + 40, "a later request finds the shared start"


def test_graphs_that_cannot_share_inside_a_replay_take_two():
    """The first request runs and saves, the others resume together from what it saved, not one replay each."""
    rng = random.Random(1)
    e, rubric = engine(Graphs(shared_starts=False)), words(rng, 1000)
    plans = [plan(rubric + words(rng, 200), rng) for _ in range(8)]
    got, rows = run(e, plans)
    assert len(got) == 8 and [len(r) for r in rows] == [1, 7]
    assert all(r < 300 for r in rows[1])


def test_more_requests_than_a_replay_holds():
    rng = random.Random(2)
    e, rubric = engine(Graphs()), words(rng, 1500)
    plans = [plan(rubric + words(rng, 100), rng) for _ in range(40)]
    got, rows = run(e, plans)
    assert len(got) == 40 and [len(r) for r in rows] == [16, 16, 8]
    assert sum(map(sum, rows)) < 1500 + 40 * 250, "the rubric ran once for three replays"


def test_documents_under_one_rubric():
    """Four documents, four requests on each, one rubric: the rubric once, each document once."""
    rng = random.Random(3)
    e, rubric = engine(Graphs()), words(rng, 1024)
    docs = [words(rng, 1024) for _ in range(4)]
    plans = [plan(rubric + docs[k % 4] + words(rng, 60), rng, 2) for k in range(16)]
    up, cuts = e._shared_starts(plans)
    assert cuts == {0: [1024, 2048], 1: [2048], 2: [2048], 3: [2048]}
    assert {i: up[i] for i in range(1, 6)} == {1: (0, 1024), 2: (0, 1024), 3: (0, 1024), 4: (0, 2048), 5: (1, 2048)}
    got, rows = run(e, plans)
    assert len(got) == 16 and len(rows) == 1
    assert sum(rows[0]) <= 1024 + 4 * 1024 + 16 * 100
    assert engine(Graphs(shared_starts=False))._shared_starts(plans)[1] == {0: [1024]}, "one level where states go by the cache"


@pytest.mark.parametrize("min_tokens", [256, 2048])
def test_a_request_that_ends_soon_after_the_cut(min_tokens):
    """Its own save point would lie before the cut, which holds that much and more: the cut alone is made, so requests
    that start there still have a cut to give and a save point of their own."""
    rng = random.Random(8)
    e, rubric, doc = engine(Graphs(), min_tokens), words(rng, 1024), words(rng, 1024)
    short = plan(rubric + words(rng, 20), rng)
    round1 = [short, *(plan(rubric + doc + words(rng, 50), rng) for _ in range(2))]
    assert e._shared_starts(round1)[1] == {0: [1024], 1: [2048]}
    got, rows = run(e, round1)
    assert len(got) == 3 and [len(r) for r in rows] == [3]
    one = plan(rubric + doc[:600], rng)
    e, by_itself = engine(Graphs()), engine(Graphs())
    run(e, [short, one])
    run(by_itself, [one])
    assert e.sessions.peek(one.prefix) == by_itself.sessions.peek(one.prefix) == 1536


@pytest.mark.parametrize("tail, replays", [(100, 1), (900, 2)])
def test_save_points_past_two_cuts(tail, replays):
    """Two cuts leave a request of the replay no save point of its own: past a long tail it takes the next replay."""
    rng = random.Random(9)
    e, rubric, docs = engine(Graphs()), words(rng, 1024), [words(rng, 1024) for _ in range(2)]
    plans = [plan(rubric + docs[k % 2] + words(rng, tail), rng, 1) for k in range(8)]
    _, rows = run(e, plans)
    assert len(rows) == replays and sum(map(sum, rows)) < 3 * 1024 + 8 * (tail + 40), "every start ran once"
    held = [e.sessions.peek(p.prefix) for p in plans]
    assert held == [2048] + [2816 if tail == 900 else 2048] * 7


@pytest.mark.parametrize("shared_starts, replays", [(True, [3, 6]), (False, [3, 6])])
def test_requests_that_wait_take_one_more_replay(shared_starts, replays):
    """Several rubrics in a round: what can run fills the first replay, all that waits goes into the next."""
    rng = random.Random(12)
    e, plans = engine(Graphs(shared_starts)), []
    for _ in range(3):   # a rubric, and a document two requests go on from for long
        rubric, doc = words(rng, 576), words(rng, 512)
        plans += [plan(rubric + words(rng, 20), rng, 1), *(plan(rubric + doc + words(rng, 900), rng, 1) for _ in range(2))]
    got, rows = run(e, plans)
    assert len(got) == 9 and [len(r) for r in rows] == replays


def test_the_shortest_carries():
    rng = random.Random(10)
    e, rubric = engine(Graphs()), words(rng, 1024)
    plans = [plan(rubric + words(rng, n), rng) for n in (900, 100, 500)]
    assert e._shared_starts(plans) == ({0: (1, 1024), 2: (1, 1024)}, {1: [1024]})


def test_what_the_cache_holds_is_not_shared_again():
    rng = random.Random(4)
    e, rubric = engine(Graphs()), words(rng, 2000)
    run(e, [plan(rubric + words(rng, 300), rng)])
    plans = [plan(rubric + words(rng, 300), rng) for _ in range(3)]
    held = e.sessions.peek(plans[0].prefix)
    assert held == 1792 and e._shared_starts(plans) == ({}, {}), "the 192 tokens past it are too few to share"
    _, rows = run(e, plans)
    assert max(rows[0]) <= 2300 - held + 40
    more = rubric + words(rng, 900)
    deep = [plan(more + words(rng, 100), rng) for _ in range(3)]
    up, cuts = e._shared_starts(deep)
    assert cuts == {0: [2900 // BLOCK * BLOCK]} and set(up) == {1, 2}
    run(e, deep)


@pytest.mark.parametrize("invariant", [False, True])
def test_a_shared_picture_is_cut_at_its_end(monkeypatch, invariant):
    monkeypatch.setattr(settings, "batch_invariant", invariant)
    rng = random.Random(5)
    e, head = engine(Graphs()), words(rng, 700)
    body = head + [7] * 330 + [8] * 3
    same, other = [(700, 1030, 11)], [(700, 1030, 12)]
    ask = lambda keys: Plan(body + words(rng, 90), [[1, 2], [3]], (Read(None),), vision={}, media_keys=keys)   # noqa: E731
    plans = [ask(same), ask(same), ask(other), ask(other)]
    # the text before the pictures, which all four share; then, two by two, the picture (its tower runs once), up to its
    # end, which only the batch-invariant products cannot cut at
    assert e._shared_starts(plans) == (({1: (0, 640), 2: (0, 640), 3: (0, 640)}, {0: [640]}) if invariant else
                                       ({1: (0, 1030), 2: (0, 640), 3: (2, 1030)}, {0: [640, 1030], 2: [1030]}))
    keyless = [Plan(p.prefix, p.suffixes, p.reads, vision={}) for p in plans]
    assert e._shared_starts(keyless) == ({}, {}), "pictures nobody can tell apart are never shared"
    long = [Plan(words(random.Random(k), 1) + p.prefix[1:], p.suffixes, p.reads, vision={}, media_keys=p.media_keys)
            for k, p in zip((0, 0, 1), plans)]
    assert e._shared_starts(long)[0] == {1: (0, 640 if invariant else 1030)}, "never cut in two"


def test_who_shares_with_whom():
    rng = random.Random(6)
    e = engine(Graphs())
    base = list(range(1000))
    own = lambda n=300: words(rng, n)   # noqa: E731
    cut = 1000 // BLOCK * BLOCK
    three = [plan(base + own(), rng) for _ in range(3)]
    assert e._shared_starts(three) == ({1: (0, cut), 2: (0, cut)}, {0: [cut]})
    assert e._shared_starts(three, skip={1}) == ({2: (0, cut)}, {0: [cut]})
    short = [plan(base[: MERGE_MIN_TOKENS - 1] + own(), rng) for _ in range(3)]
    assert e._shared_starts(short) == ({}, {}), "a start under MERGE_MIN_TOKENS is not worth a cut"
    up, cuts = e._shared_starts([plan(base[:640], rng), plan(base + own(), rng)])
    assert cuts == {0: [576]} and up == {1: (0, 576)}, "a prefix that is all shared keeps a block of its own"
    none = engine(Graphs())
    none.sessions = None
    assert none._shared_starts(three) == ({}, {}) and none._run_sflat(three, ()) == {}


def test_a_start_is_the_same_by_its_tokens_and_pictures():
    """Two prefixes whose block hashes came out alike share nothing: the hashes only say where to look."""
    rng = random.Random(23)
    start = words(rng, 1000)
    other, picture = words(rng, 1000), lambda key: [(100, 400, key)]   # noqa: E731
    for a, b in ((dict(prefix=start), dict(prefix=other)),
                 (dict(prefix=start, media_keys=picture(1)), dict(prefix=start, media_keys=picture(2)))):
        two = [plan(d["prefix"] + words(rng, 50), rng, media_keys=d.get("media_keys")) for d in (a, a, b, b)]
        for p in two:
            p.chain = chain(two[0])[:16]
        up, cuts = engine(Graphs())._shared_starts(two)
        assert set(up.items()) <= {(1, (0, 960)), (3, (2, 960))}, (up, cuts)
        cache = SessionCache(1 << 30, min_tokens=256)
        cache.insert(E.Entry(two[0].prefix, {960: {}}, {}, two[0].media_keys, two[0].chain))
        assert [cache.peek(p.prefix, p.media_keys, p.chain) for p in two] == [960, 960, 0, 0]


@pytest.mark.parametrize("own_states", [True, False], ids=["entries", "store"])
def test_a_shared_start_stays_in_the_cache(own_states):
    """Round after round of new documents finds the rubric they share, whatever the ones before saved past it, with states
    in the entries (Qwen3.5) as with rows of a store (Qwen3, Gemma 4). It is protected, the one-off documents are not."""
    rng = random.Random(31)
    e, rubric = engine(Graphs(own_states)), words(rng, 1344)
    e.sessions.store = None if own_states else object()
    for k in range(3):
        plans = [plan(rubric + words(rng, 300 + 8 * j), rng, 1) for j in range(8)]
        assert {e.sessions.peek(p.prefix) for p in plans} == {1344 if k else 0}
        run(e, plans)
    s = e.sessions
    assert [entry.shared for eid, entry in s.entries.items() if eid not in s.probation] == [True]
    assert len(s.probation) == 23 and not any(s.entries[eid].shared for eid in s.probation)


def test_new_pictures_after_a_rubric_find_it_round_after_round():
    """The rubric ends inside a block, where each request's own picture begins: it is saved at the last whole block before
    them, once, and found by requests whose pictures nobody has seen."""
    rng, keys = random.Random(37), itertools.count()
    e, rubric = engine(Graphs()), words(rng, 1000)
    for k in range(3):
        plans = [Plan(rubric + [7] * 300 + words(rng, 60), [[1, 2]], (Read(None),), vision={},
                      media_keys=[(1000, 1300, next(keys))]) for _ in range(8)]
        assert {e.sessions.peek(p.prefix, p.media_keys) for p in plans} == {960 if k else 0}
        run(e, plans)
    assert sum(entry.shared for entry in e.sessions.entries.values()) == 1


@pytest.mark.parametrize("own_states", [True, False], ids=["entries", "store"])
def test_a_start_too_short_to_look_up_serves_its_round_alone(own_states):
    """Requests under the floor share a rubric round after round: each round runs it once and gives back what it saved
    of it, so nothing pushes other states out. With one request long enough to look it up it stays."""
    freed = []

    class Rows(list):
        def free(self):
            freed.append(len(self))

    class Store(Graphs):
        def run_sflat(self, items):
            h, snaps = super().run_sflat(items)
            return h, [[(m, (states, Rows(kv))) for m, (states, kv) in snap] for snap in snaps]

    rng = random.Random(41)
    e, rubric = engine(Store(own_states), 2048), words(rng, 600)
    e.sessions.store = None if own_states else object()
    short = lambda: [plan(rubric + words(rng, 300), rng, 1) for _ in range(4)]   # noqa: E731
    for k in range(3):
        got, rows = run(e, short())
        assert len(got) == 4 and sum(map(sum, rows)) < 600 + 4 * 400, "the rubric ran once"
        assert not e.sessions.entries and len(freed) == k + 1
    run(e, [*short(), plan(rubric + words(rng, 3000), rng, 1)])
    assert sorted(entry.shared for entry in e.sessions.entries.values()) == [False, True] and len(freed) == 3
    assert e.sessions.peek(rubric + words(rng, 3000)) == 576


def test_a_head_that_finds_no_memory_loses_no_saved_state():
    """What a replay saved is in the cache before a head runs on its outputs: rows of a store always have an owner."""
    def head(h):
        raise torch.OutOfMemoryError("no memory")

    rng = random.Random(43)
    e = engine(Graphs())
    e.heads = {"h": head}
    plans = [Plan(words(rng, 700), [[1]], (Read("h"),)) for _ in range(3)]
    with pytest.raises(torch.OutOfMemoryError):
        e._run_sflat(plans, (), e._shared_starts(plans))
    assert [e.sessions.peek(p.prefix) for p in plans] == [512] * 3


def qwen2_graphs():
    g, sessions = Qwen2Graphs.__new__(Qwen2Graphs), SessionGraphs.__new__(SessionGraphs)
    g.sessions, sessions.graphs = sessions, g
    return g


def gemma4_graphs():
    g = gemma4.GemmaGraphs.__new__(gemma4.GemmaGraphs)
    g.store, g.window, g.ladder, g.best, g.bmax = object(), 512, gemma4.LADDER, None, 64
    return g


@pytest.mark.parametrize("graphs,invariant_too", [(lambda: RequestGraphs.__new__(RequestGraphs), True), (qwen2_graphs, True),
                                                  (gemma4_graphs, False)], ids=["qwen35", "qwen2", "gemma4"])
def test_every_familys_session_graphs_share_starts(monkeypatch, graphs, invariant_too):
    """The families' own graphs, not the stand-in, say that a request of theirs shares starts."""
    rng = random.Random(29)
    e, p = engine(graphs()), plan(words(rng, 1000), rng)
    assert e.shares_starts(p)
    monkeypatch.setattr(settings, "batch_invariant", True)
    assert e.shares_starts(p) == invariant_too


def test_a_round_counts_a_shared_start_once():
    """What the batcher adds to a round for each request."""
    rng = random.Random(7)
    rubric, seen = words(rng, 2000), set()
    a, b, c = (plan(rubric + words(rng, 100), rng) for _ in range(3))
    counts = []
    for p, held in ((a, 0), (b, 0), (c, 1536)):
        counts.append(shared_tokens(p, held, seen))
        seen.update(chain(p))
    assert counts == [0, 1984, 0], "nothing yet; the rubric; the cache holds all but 448 tokens of it"
    assert shared_tokens(a, 0, seen) == 2100 // BLOCK * BLOCK


def first_round(e, plans) -> int:
    """How many of `plans`, all waiting, the batcher takes into its first round."""
    b = Batcher.__new__(Batcher)
    b.engine, b.q, b.max_round_tokens = e, _Pending(), 16384
    b.window = b.gather = b._planning = b._computed = b._busy = 0
    b._waiting = []
    for p in plans:
        b.q.put(_Item(p, cf.Future()))
    return len(b._take_ordered(False))


def test_a_round_fills_by_what_the_engine_shares():
    """Requests the session graphs do not take (attention both ways, pictures without keys), parts of live streams, and
    all of them where the graphs do not run count whole."""
    rng = random.Random(11)
    rubric, off = words(rng, 4000), Graphs()
    off.sflat_shape = lambda items: None

    def takes(graphs=Graphs(), **kw):
        return first_round(engine(graphs), [plan(rubric + words(rng, 50), rng, 1, **kw) for _ in range(16)])

    assert takes() == 16
    assert takes(attention="blocks") == takes(vision={}) == takes(stream=Stream("key")) == takes(off) == 4


def test_a_round_fills_by_what_it_computes():
    """What the cache holds of a request takes none of a round's tokens: sixteen agents of 4,000 run in one, of 8,000 in
    two, as their rows fill a replay's context. Requests with the same prefix lay it out once."""
    rng = random.Random(13)
    for n, cold, warm in ((4000, 4, 16), (8000, 2, 8)):
        e, states = engine(Graphs()), [words(rng, n) for _ in range(16)]
        steps = lambda: [plan(s + words(rng, 50), rng, 1) for s in states]   # noqa: E731,B023
        assert first_round(e, steps()) == cold
        for s in states:
            at = (n - 32) // 256 * 256
            e.sessions.insert(E.Entry(s[:at], {at: {}}, {}))
        assert first_round(e, steps()) == warm
    assert first_round(e, [plan(states[0], rng, 1) for _ in range(40)]) == 40


def test_a_round_lays_out_every_prefix_of_its_own():
    """Prefixes that part in their last part block, by a few tokens or by a picture there, take their rows each, so that a
    round is one replay; the same prefix takes them once."""
    rng = random.Random(47)
    e, rubric = engine(Graphs(), 2048), words(rng, 4000)   # 62 blocks and 32 tokens
    plans = [plan(rubric + words(rng, 20), rng, 1) for _ in range(40)]
    assert first_round(e, plans) == 16 and len(run(e, plans[:16])[1]) == 1
    picture = lambda key: plan(rubric + [7] * 20, rng, 1, vision={}, media_keys=[(4000, 4020, key)])   # noqa: E731
    assert first_round(engine(Graphs(), 2048), [picture(k) for k in range(40)]) == 16
    assert first_round(engine(Graphs(), 2048), [picture(1) for _ in range(40)]) == 40


class Server(Graphs):
    """The stand-in as a server's rounds ask for it: what does not fit it says so, a picture finds no memory, and a replay
    says that it `runs` and waits for `go`."""

    media = True

    def __init__(self):
        super().__init__()
        self.runs, self.go = threading.Event(), threading.Event()

    def fits(self, prefix, branches):
        return False

    def run_sflat(self, items):
        self.runs.set()
        assert self.go.wait(10)
        if self.sflat_shape(items) is None:
            return None
        if any(it.media is not None for it in items):
            raise torch.OutOfMemoryError("no memory")
        return super().run_sflat(items)


@pytest.fixture
def server(monkeypatch):
    """An engine whose rounds run over the stand-in, a saved state counting a byte a token."""
    entry = E.Engine._entry

    def sized(*args):
        got = entry(*args)
        got.bytes = len(got.tokens)
        return got

    monkeypatch.setattr(E.Engine, "_entry", sized)
    e = engine(Server())
    e.eager_tokens = e.alone_tokens = e.platform = e.streams = None
    e.budget, e.backbone.device, e._host = 65536, "cpu", lambda y, head: y
    e.format = SimpleNamespace(for_thread=lambda: SimpleNamespace(prepare=lambda: None))
    return e


def test_a_request_that_never_fits_leaves_the_others_their_answers(server):
    """Sixteen agents and a picture in one round, which saves the agents' states each time it runs and then finds no memory
    for the picture: it ends all the same, and the picture's error is its own."""
    rng, graphs = random.Random(53), server._graphs()
    server.sessions.budget = 4096
    batcher = Batcher(server, planners=1, max_round_tokens=16384)
    first = batcher.forward(plan(words(rng, 300), rng, 1))
    assert graphs.runs.wait(10)   # on the GPU, so that the others wait together
    agents = [plan(words(rng, 300), rng, 1) for _ in range(16)]
    picture = Plan(words(rng, 30) + [7] * 8100 + words(rng, 30), [[1]], (Read(None),), vision={}, media_keys=[(30, 8130, 5)])
    futures = [batcher.forward(p) for p in (*agents, picture)]
    graphs.go.set()
    for p, future in zip(agents, futures):
        assert future.result(timeout=10)[0] == [[[alone(p.prefix + p.suffixes[0])[-1]]]]
    with pytest.raises(torch.OutOfMemoryError):
        futures[-1].result(timeout=10)
    assert first.result(timeout=10) and batcher.forward(plan(words(rng, 300), rng, 1)).result(timeout=10)


@pytest.mark.parametrize("work", ["cost", "round"])
def test_a_flush_runs_between_two_rounds(server, work):
    """Asked for from another thread in the middle of a lookup, for a request's cost or for its round, it waits until the
    engine is done, and the lookup finds what it was about to."""
    rng, flushes = random.Random(59), []
    server._graphs().go.set()
    p = plan(words(rng, 1000), rng, 1)
    server.forward([p], "batch")
    find = server.sessions._find

    def flush_and_find(*args):
        flushes.append(threading.Thread(target=server.flush_caches))
        flushes[-1].start()
        flushes[-1].join(0.05)   # enough for one that does not wait
        return find(*args)

    server.sessions._find = flush_and_find
    if work == "cost":
        assert server.cost(p) == p.tokens - 768
    else:
        assert server.forward([p], "batch")[0] == [[[[alone(p.prefix + p.suffixes[0])[-1]]]]] and server.sessions.hits == 1
    server.sessions._find = find
    for flush in flushes:
        flush.join(5)
    assert flushes and not server.sessions.entries

# SPDX-License-Identifier: Apache-2.0
