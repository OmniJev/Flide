"""Live streams (formats.base.Plan.stream) on the CPU: a backbone whose state at a token folds in every token before it,
in order, with media rows from embed_media, and saves and resumes that state at marks, as the real ones do. A stream fed
a part at a time reads what the whole stream read at once reads, each part computing its own tokens and the one before
them; the engine holds the streams by key, refuses parts it cannot continue, and other plans run as before."""
import threading

import pytest
import torch

from flide import backbones, formats
from flide.backbones.base import Backbone
from flide.backbones.pack import Job, pack
from flide.formats.base import Format, Plan, Read, Stream
from flide.formats.schema import SystemOneRequest
from flide.runtime.engine import Engine
from flide.runtime.session import SessionCache, Streams
from flide.states import Entry

MARK = 9   # the token read after each clip row


@backbones.register
class LiveFold(Backbone):
    """A prefix token's state is the one before it times 1.0001 plus its input (its id, or a media row's value); a
    branch token's folds on from its prefix's last state. `calls` records each forward's (first prefix position,
    prefix rows) per job."""

    model_types = ("live_fold",)
    chunked_prefill = True
    branch_media = True
    calls: list = []

    @classmethod
    def load(cls, model_dir, device="cuda:0", dtype="bfloat16", **options):
        b = cls()
        b.device, b.dtype, b.num_layers = torch.device(device), torch.float32, 2
        return b

    def embed_media(self, values):
        return torch.tensor([x for v in values for x in v["clip"]], dtype=torch.float64)[:, None]

    def forward(self, batch, pad_to=None):
        e = [float(x) for x in batch.input_ids.tolist()]
        if batch.media_rows is not None:
            for r, x in zip(batch.media_rows.tolist(), self.embed_media(batch.media)[:, 0].tolist()):
                e[r] = x
        pos, job, br = (x.tolist() for x in (batch.positions, batch.job, batch.branch))
        resumed = {j: float(entry.states[start]["s"]) for j, entry, start in batch.resumes}
        state, last, h = {}, {}, [0.0] * len(e)
        for r in range(len(e)):
            j = job[r]
            if br[r] == -1:
                s = state.get(j, resumed.get(j, 0.0)) * 1.0001 + e[r]
                state[j] = last[j] = h[r] = s
                if pos[r] + 1 in batch.marks.get(j, ()):
                    batch.saved.setdefault(j, {"states": {}, "kv": {}})["states"][pos[r] + 1] = {
                        "s": torch.tensor([s], dtype=torch.float64)}
            else:
                key = ("branch", br[r])
                h[r] = state[key] = state.get(key, last.get(j, resumed.get(j, 0.0))) * 1.0001 + e[r]
        rows = [[p for p, jj, b in zip(pos, job, br) if jj == j and b == -1] for j in range(batch.n_jobs)]
        type(self).calls.append([(min(r, default=None), len(r)) for r in rows])
        return {layer: torch.tensor([[h[r], h[r]] for r in rows.tolist()]) for layer, rows in batch.reads.items()}


@formats.register("live_family")
class LiveFamily(Format):
    """The state's tokens as the start; `clips` (floats) one placeholder row each, read at the mark after it. With
    `stream_id` the request is a live stream's part; `end` its last."""

    name = "live_family"

    def __init__(self, model_dir, **options):
        pass

    def load_heads(self, backbone):
        return {"h": lambda h: h[:, :1]}

    def plan(self, request, **options):
        clips = request.clips
        n = len(clips)
        key = getattr(request, "stream_id", None)
        live = None if key is None else Stream(key, end=bool(getattr(request, "end", False)),
                                               limit=getattr(request, "limit", 0))
        return Plan(list(request.state), [[0, MARK] * n], (Read("h", positions=tuple(2 * k + 1 - 2 * n
                                                                                   for k in range(n))),),
                    branch_media=[(tuple((2 * k, 1) for k in range(n)), {"clip": list(clips)})], stream=live)

    def finish(self, request, plan, outputs, **options):
        return outputs, {}


def ask(clips, key=None, start=(3, 1, 4, 1, 5), **extra):
    body = {"state": list(start), "questions": {"q": {"type": "noul", "instructions": "x"}}, "clips": list(clips)}
    if key is not None:
        body["stream_id"] = key
    return SystemOneRequest.model_validate({**body, **extra})


@pytest.fixture(scope="module")
def model(tmp_path_factory):
    d = tmp_path_factory.mktemp("model")
    (d / "config.json").write_text('{"model_type": "live_fold", "hidden_size": 2, "num_hidden_layers": 2}')
    return str(d)


def engine(model, **options):
    return Engine(model, format="live_family", device="cpu", capture=False, **options)


def reads(out):
    return [row[0] for row in out[0][0]]


CLIPS = [0.25, -1.5, 2.0, 0.75, -0.5, 1.25]


def test_parts_read_what_the_whole_stream_reads(model):
    eng = engine(model)
    whole = reads(eng.run_plans([eng.format.plan(ask(CLIPS))])[0][0])
    LiveFold.calls = []
    got, held = [], []
    for part, end in ((CLIPS[:2], False), (CLIPS[2:3], False), (CLIPS[3:], True)):
        out = eng.run_plans([eng.format.plan(ask(part, "s", end=end))])[0][0]
        got += reads(out)
        held.append(out[1])
    assert got == whole
    assert held == [5, 9, 11]   # the start's 5 tokens, then two per clip
    # the first part from the start; each later one from the token before its own (computed again)
    assert LiveFold.calls == [[(0, 9)], [(8, 3)], [(10, 7)]]
    assert eng.streams.stats() == {"streams": 0, "bytes": 0}


def test_streams_are_kept_apart_and_refused_when_they_cannot_go_on(model):
    eng = engine(model)
    a = reads(eng.run_plans([eng.format.plan(ask(CLIPS[:1], "a"))])[0][0])
    b = reads(eng.run_plans([eng.format.plan(ask(CLIPS[3:4], "b"))])[0][0])
    assert a != b
    a2 = reads(eng.run_plans([eng.format.plan(ask(CLIPS[1:2], "a", end=True))])[0][0])
    assert a + a2 == reads(eng.run_plans([eng.format.plan(ask(CLIPS[:2]))])[0][0])
    with pytest.raises(ValueError, match="'a' ended"):
        eng.run_plans([eng.format.plan(ask(CLIPS[2:3], "a"))])
    with pytest.raises(ValueError, match="start must be the one"):
        eng.run_plans([eng.format.plan(ask(CLIPS[4:5], "b", start=(2, 7)))])
    with pytest.raises(ValueError, match="past its 8"):
        eng.run_plans([eng.format.plan(ask(CLIPS[:2], "c", limit=8))])


def test_the_least_recently_fed_stream_goes_to_make_room(model):
    eng = engine(model, stream_cache_gb=8 / 2 ** 30)   # one state of 8 bytes
    eng.run_plans([eng.format.plan(ask(CLIPS[:1], "old"))])
    eng.run_plans([eng.format.plan(ask(CLIPS[:1], "new"))])
    assert eng.streams.stats() == {"streams": 1, "bytes": 8}
    with pytest.raises(ValueError, match="'old' went to make room"):
        eng.run_plans([eng.format.plan(ask(CLIPS[1:2], "old"))])
    eng.run_plans([eng.format.plan(ask(CLIPS[1:2], "new"))])


def test_a_round_runs_parts_in_order_beside_other_plans(model):
    eng = engine(model)
    plain = eng.format.plan(ask(CLIPS[:3]))
    alone = eng.run_plans([plain])[0][0]
    whole = reads(eng.run_plans([eng.format.plan(ask(CLIPS[:2]))])[0][0])
    for mode in ("batch", "graphs", "alone", "packed"):
        key = f"r{mode}"
        plans = [eng.format.plan(ask(CLIPS[:1], key)), plain, eng.format.plan(ask(CLIPS[1:2], key, end=True)),
                 eng.format.plan(ask(CLIPS[:3]))]   # the same start as the parts: merged with `plain` alone
        outs, paths = eng.forward(plans, mode)
        assert reads(outs[0]) + reads(outs[2]) == whole
        assert outs[1] == alone and outs[3] == alone
        assert paths[0] == paths[2] == "packed"
    # a part the engine refuses fails its own request, not the round's
    plans = [eng.format.plan(ask(CLIPS[:1], "rbatch")), plain]
    outs, _ = eng.forward_collect(eng.forward_launch(plans, "batch"))
    assert isinstance(outs[0], ValueError) and outs[1] == alone
    with pytest.raises(ValueError, match="ended"):
        eng.forward(plans, "batch")


def test_the_server_answers_parts_and_fails_only_a_refused_one(model):
    from flide.runtime.online import Batcher

    eng = engine(model)
    whole = reads(eng.run_plans([eng.format.plan(ask(CLIPS[:3]))])[0][0])
    plain = eng.format.plan(ask(CLIPS[:3]))
    batcher = Batcher(eng, planners=1)
    got = []
    for part, end in ((CLIPS[:1], False), (CLIPS[1:3], True)):
        plan = batcher.plan(ask(part, "srv", end=end)).result(timeout=30)
        out, meta = batcher.forward(plan).result(timeout=30)
        got += reads(out)
        assert meta["path"] == "packed"
    assert got == whole
    refused = batcher.forward(batcher.plan(ask(CLIPS[:1], "srv")).result(timeout=30))
    other = batcher.forward(batcher.plan(ask(CLIPS[:3])).result(timeout=30))
    with pytest.raises(ValueError, match="'srv' ended"):
        refused.result(timeout=30)
    assert reads(other.result(timeout=30)[0]) == reads(eng.run_plans([plain])[0][0])


def test_parts_handed_in_at_once_run_in_order(model):
    """Parts of one stream that reach the batcher before the one ahead of them is answered (from several front ends)
    wait for it, even where the batcher orders a round shortest first (as with a session cache)."""
    from flide.runtime.online import Batcher

    eng = engine(model)
    whole = reads(eng.run_plans([eng.format.plan(ask(CLIPS))])[0][0])
    batcher = Batcher(eng, planners=1)
    batcher.ordered = True
    batcher.forward(batcher.plan(ask(CLIPS[:3])).result(timeout=30)).result(timeout=30)   # the next round is ordered
    batcher._computed, batcher._busy = 1, 1.0   # a token a second: a round goes by cost, the short parts first
    batcher.window = 0.2   # the parts land in one round
    parts = ((CLIPS[:4], False), (CLIPS[4:5], False), (CLIPS[5:], True))   # the long part first
    plans = [batcher.plan(ask(part, "many", end=end)).result(timeout=30) for part, end in parts]
    futures = [batcher.forward(plan) for plan in plans]
    got = [r for f in futures for r in reads(f.result(timeout=30)[0])]
    assert got == whole


def test_a_part_after_a_cancelled_one_still_waits_for_the_one_before(model):
    """A part cancelled while it waits for the one ahead of it (its client went away) leaves the part after it waiting
    for that one too: the stream reads as if the cancelled part had never come."""
    from flide.runtime.online import Batcher

    eng = engine(model)
    whole = reads(eng.run_plans([eng.format.plan(ask(CLIPS[:4] + CLIPS[5:]))])[0][0])
    batcher = Batcher(eng, planners=1)
    batcher.ordered = True
    batcher.forward(batcher.plan(ask(CLIPS[:3])).result(timeout=30)).result(timeout=30)
    batcher._computed, batcher._busy = 1, 1.0
    batcher.window = 0.2
    parts = ((CLIPS[:4], False), (CLIPS[4:5], False), (CLIPS[5:], True))
    plans = [batcher.plan(ask(part, "gone", end=end)).result(timeout=30) for part, end in parts]
    first = batcher.forward(plans[0])
    assert batcher.forward(plans[1]).cancel()
    last = batcher.forward(plans[2])
    got = [r for f in (first, last) for r in reads(f.result(timeout=30)[0])]
    assert got == whole


@pytest.fixture
def short_of_memory(monkeypatch):
    """LiveFold with no memory for a clip of 666, and none for one of 555 while a session cache in the list it gives holds
    anything; one of 777 says that it runs, by the first event it gives, and waits for the second."""
    caches, runs, go, forward = [], threading.Event(), threading.Event(), LiveFold.forward

    def short(self, batch, pad_to=None):
        clips = [x for m in batch.media or () for x in m["clip"]]
        if 777 in clips:
            runs.set()
            assert go.wait(10)
        if 666 in clips or 555 in clips and any(c.entries for c in caches):
            raise torch.OutOfMemoryError("no memory")
        return forward(self, batch, pad_to)

    monkeypatch.setattr(LiveFold, "forward", short)
    return caches, runs, go


def full_cache():
    """A session cache of four states of 8 bytes, full."""
    cache = SessionCache(32, min_tokens=4)
    for k in range(4):
        cache.insert(Entry([k] * 8, {8: {"s": torch.zeros(1, dtype=torch.float64)}}, {}))
    return cache


def test_a_part_that_ran_is_answered_whatever_its_round_does(model, short_of_memory):
    """The rest of its round fails: the part has its answer and its stream holds it once, and each of the others runs once
    more in a round of its own, so only the one that cannot run fails."""
    from flide.runtime.online import Batcher

    eng, (_, runs, go) = engine(model), short_of_memory
    whole = reads(eng.run_plans([eng.format.plan(ask(CLIPS[:2]))])[0][0])
    batcher = Batcher(eng, planners=1)
    first, part, big, other, last = (batcher.plan(r).result(timeout=30) for r in (
        ask([777]), ask(CLIPS[:1], "s"), ask([666]), ask(CLIPS[:2]), ask(CLIPS[1:2], "s", end=True)))
    futures = [batcher.forward(first)]
    assert runs.wait(10)   # on the GPU, so that the others wait together
    futures += [batcher.forward(p) for p in (part, big, other)]
    go.set()
    got = [f.exception(timeout=30) for f in futures]
    assert [type(e) for e in got] == [type(None), type(None), torch.OutOfMemoryError, type(None)]
    assert futures[1].result()[1]["round"] == 3 and reads(futures[3].result()[0]) == whole
    assert reads(futures[1].result()[0]) + reads(batcher.forward(last).result(timeout=30)[0]) == whole


def test_a_part_runs_once_however_often_its_round_does(model, short_of_memory):
    """The rest of a round runs again as the session cache gives way, and the part beside it does not."""
    eng, (caches, *_) = engine(model), short_of_memory
    eng.sessions = full_cache()
    caches.append(eng.sessions)
    LiveFold.calls = []
    outs, _ = eng.forward([eng.format.plan(ask(CLIPS[:1], "s")), eng.format.plan(ask([555]))], "batch")
    assert not eng.sessions.entries and LiveFold.calls == [[(0, 7)], [(0, 5)]]
    assert eng.streams.get("s")[1] == [3, 1, 4, 1, 5, 0, MARK] and outs[0][1] == 5


@pytest.mark.parametrize("graphs", [False, True])
def test_the_session_cache_gives_way_to_a_part(model, short_of_memory, graphs):
    """A part that finds no memory runs again as the cache gives way, on either path, and its stream holds it once; one that
    finds none with the cache empty is refused, and the stream goes on without it."""
    ref, eng, (caches, *_) = engine(model), engine(model), short_of_memory
    want = reads(ref.run_plans([ref.format.plan(ask([555, *CLIPS[:1]]))])[0][0])
    if graphs:
        fake = RoundGraphs(eng.backbone)
        run_live = fake.run_live

        def short(parts):
            if any(c.entries for c in caches):
                raise torch.OutOfMemoryError("no memory")
            return run_live(parts)

        fake.run_live = short
        eng.backbone.request_graphs = lambda: fake
    eng.sessions = full_cache()
    caches.append(eng.sessions)
    outs, paths = eng.forward([eng.format.plan(ask([555], "s"))], "batch")
    assert paths == ["graph" if graphs else "packed"] and not eng.sessions.entries
    eng.backbone.request_graphs = lambda: None
    refused, _ = eng.forward_collect(eng.forward_launch([eng.format.plan(ask([666], "s"))], "batch"))
    assert isinstance(refused[0], torch.OutOfMemoryError)
    more, _ = eng.forward([eng.format.plan(ask(CLIPS[:1], "s", end=True))], "batch")
    assert reads(outs[0]) + reads(more[0]) == want and more[0][1] == 7


def test_one_plan_at_a_time_and_backbones_without_saved_states(model, monkeypatch):
    eng = engine(model)
    out, path = eng._run_one(eng.format.plan(ask(CLIPS[:2], "one")))
    assert path == "packed" and out[1] == 5
    monkeypatch.setattr(LiveFold, "chunked_prefill", False)
    with pytest.raises(ValueError, match="does not run live streams"):
        engine(model).run_plans([eng.format.plan(ask(CLIPS[:1], "x"))])


class RoundGraphs:
    """Graphs that run a round of live parts in one replay (`live_shape`, `run_live`), LiveFold's fold from each part's
    resumed state, in a graph of 16 or 32 tokens; `rounds` records every replay's parts as (start, tokens run)."""

    def __init__(self, bb):
        self.bb, self.rounds = bb, []

    def live_shape(self, parts):
        n = sum(len(p[0]) - p[1] for p in parts)
        return 16 if n <= 16 else 32 if n <= 32 else None

    def run_live(self, parts):
        self.rounds.append([(p[1], len(p[0]) - p[1]) for p in parts])
        out = []
        for tokens, start, entry, mark, media, at in parts:
            e = [float(x) for x in tokens]
            if media is not None:
                rows = [a + t for a, n in media[0] for t in range(n)]
                for r, x in zip(rows, self.bb.embed_media([media[1]])[:, 0].tolist()):
                    e[r] = x
            s = float(entry.states[start]["s"]) if entry is not None else 0.0
            h, saved = {}, None
            for r in range(start, len(tokens)):
                s = h[r] = s * 1.0001 + e[r]
                if r + 1 == mark:
                    saved = ({mark: {"s": torch.tensor([s], dtype=torch.float64)}}, {})
            out.append((torch.tensor([[h[q], h[q]] for q in at]), saved))
        return out


def test_parts_of_streams_run_together_each_beside_its_own_graph_length(model):
    """Parts of different streams in one round share a replay, only with parts that alone would take the same graph;
    a stream's later part waits for the round after; every stream reads what it reads fed alone, packed."""
    ref = engine(model)
    feeds = {"a": [(CLIPS[:1], False), (CLIPS[1:2], True)], "b": [(CLIPS[2:3], False), (CLIPS[3:4], True)],
             "c": [(CLIPS[:5], False), (CLIPS[5:], True)]}
    alone = {k: [reads(ref.run_plans([ref.format.plan(ask(c, "x" + k, end=e))])[0][0]) for c, e in f]
             for k, f in feeds.items()}
    eng = engine(model)
    fake = RoundGraphs(eng.backbone)
    eng.backbone.request_graphs = lambda: fake
    plans = [eng.format.plan(ask(c, k, end=e)) for i in range(2) for k, f in feeds.items() for c, e in f[i:i + 1]]
    outs, paths = eng.forward(plans, "graphs")
    assert [reads(o) for o in outs[:3]] == [alone[k][0] for k in "abc"]
    assert [reads(o) for o in outs[3:]] == [alone[k][1] for k in "abc"]
    # each first part alone takes 16 tokens: a's and b's 7 share one, c's 15 fill one; the second parts share one
    assert fake.rounds == [[(0, 7), (0, 7)], [(0, 15)], [(6, 3), (6, 3), (14, 3)]]
    assert paths == ["graph"] * 6 and eng.live_paths == {"graph": 6, "packed": 0}
    # two parts of one stream in one call: one round each, in order
    fake.rounds = []
    outs, _ = eng.forward([eng.format.plan(ask(c, "d", end=e)) for c, e in feeds["a"]], "graphs")
    assert [reads(o) for o in outs] == alone["a"] and fake.rounds == [[(0, 7)], [(6, 3)]]
    # a part the graphs do not take runs packed, and reads the same
    fake.live_shape = lambda parts: None
    out, path = eng._run_one(eng.format.plan(ask(CLIPS[:1], "e")))
    assert reads(out) == alone["a"][0] and path == "packed"


def test_pack_places_prefix_media_and_checks_it():
    job = Job([5, 6, 0, 9, 0, 9], [[9]], [(Read(None),)], prefix_media=(((2, 1), (4, 1)), {"clip": [1.0, 2.0]}))
    batch = pack([job], "cpu")
    assert batch.media_rows.tolist() == [2, 4] and batch.media == [{"clip": [1.0, 2.0]}]
    entry = Entry([5, 6, 0], {3: {"s": torch.zeros(1)}}, {})
    resumed = Job([5, 6, 0, 9, 0, 9], [[9]], [(Read(None),)], start=3, resume=entry,
                  prefix_media=(((4, 1),), {"clip": [2.0]}))
    assert pack([resumed], "cpu").media_rows.tolist() == [1]   # stream rows start at the resume
    for spans in (((2, 1),), ((5, 2),), ((4, 0),)):
        with pytest.raises(ValueError, match="prefix media outside"):
            pack([Job([5, 6, 0, 9, 0, 9], [[9]], [(Read(None),)], start=3, resume=entry,
                      prefix_media=(spans, {"clip": [1.0, 1.0]}))], "cpu")


def test_streams_hold_by_key():
    s = Streams(budget=16)
    e = Entry([1], {1: {"s": torch.zeros(1, dtype=torch.float64)}}, {})
    assert s.get("a") is None
    s.put("a", [1], [1, 2], e)
    s.put("a", [1], [1, 2, 3], e)   # a new state replaces the stream's last
    assert s.get("a") == ([1], [1, 2, 3], e) and s.stats() == {"streams": 1, "bytes": 8}
    s.put("b", [1], [1], e)
    s.put("c", [1], [1], e)
    assert s.get("b") is not None and s.stats()["streams"] == 2
    with pytest.raises(ValueError, match="'a' went to make room"):
        s.get("a")
    s.end("b")
    with pytest.raises(ValueError, match="'b' ended"):
        s.get("b")

# SPDX-License-Identifier: Apache-2.0
