"""Chunked prefill (Engine prefill_chunk) on the CPU: a backbone whose hidden state at a token folds in every token
before it, in order, and saves and resumes that state at marks, as the real ones do. A long prefix runs one chunk per
forward up to its last chunk boundary, each forward resuming from the state the one before saved, then the plan's own
forward from that boundary; the reads are the ones a whole prefill gives, and nothing else is chunked."""
import pytest
import torch

from flide import backbones, formats
from flide.backbones.base import Backbone
from flide.formats.base import Format, Plan, Read
from flide.formats.schema import SystemOneRequest
from flide.runtime.engine import Engine

HIDDEN = 2


@backbones.register
class FoldBackbone(Backbone):
    """A prefix token's state is the one before it times 1.0001 plus its id (so the order counts); a branch token's
    folds on from its prefix's last state. `calls` records each forward's (first prefix position, prefix rows, marks)."""

    model_types = ("chunk_fold",)
    chunked_prefill = True
    calls: list = []

    @classmethod
    def load(cls, model_dir, device="cuda:0", dtype="bfloat16", **options):
        b = cls()
        b.device, b.dtype, b.num_layers = torch.device(device), torch.float32, 2
        return b

    def forward(self, batch, pad_to=None):
        ids, pos, job, br = (x.tolist() for x in (batch.input_ids, batch.positions, batch.job, batch.branch))
        resumed = {j: entry.states[start]["s"] for j, entry, start in batch.resumes}
        state, last, h = {}, {}, [0.0] * len(ids)
        for r in range(len(ids)):
            j = job[r]
            if br[r] == -1:
                s = state.get(j, resumed.get(j, 0.0)) * 1.0001 + ids[r]
                state[j] = last[j] = h[r] = s
                if pos[r] + 1 in batch.marks.get(j, ()):   # the state at a mark: every token before it folded in
                    batch.saved.setdefault(j, {"states": {}, "kv": {}})["states"][pos[r] + 1] = {"s": s}
            else:
                key = ("branch", br[r])
                h[r] = state[key] = state.get(key, last.get(j, resumed.get(j, 0.0))) * 1.0001 + ids[r]
        first = {j: min(p for p, jj, b in zip(pos, job, br) if jj == j and b == -1) for j in set(job) if -1 in
                 [b for jj, b in zip(job, br) if jj == j]}
        type(self).calls.append([(first.get(j), sum(1 for jj, b in zip(job, br) if jj == j and b == -1),
                                  tuple(batch.marks.get(j, ()))) for j in range(batch.n_jobs)])
        return {layer: torch.tensor([[h[r]] * HIDDEN for r in rows.tolist()]) for layer, rows in batch.reads.items()}


@formats.register("chunk_family")
class ChunkFamily(Format):
    """The state's tokens as the prefix, each question's as a branch read at its last token; `prefix_read` also reads a
    position inside the prefix (a plan the session states cannot take)."""

    name = "chunk_family"

    def __init__(self, model_dir, **options):
        pass

    def load_heads(self, backbone):
        return {"h": lambda h: h[:, :1]}

    def plan(self, request, **options):
        suffixes = [[int(t) for t in q.instructions.split()] for q in request.questions.values()]
        reads = (Read("h"), Read("h", positions=(3, -1))) if options.get("prefix_read") else (Read("h"),)
        return Plan(list(request.state), suffixes, reads)

    def finish(self, request, plan, outputs, **options):
        return {}, {}


def request(n, *questions):
    return SystemOneRequest.model_validate(
        {"state": [(7 * i) % 50 + 1 for i in range(n)],
         "questions": {f"q{i}": {"type": "noul", "instructions": " ".join(map(str, q))} for i, q in enumerate(questions)}})


@pytest.fixture(scope="module")
def model(tmp_path_factory):
    d = tmp_path_factory.mktemp("model")
    (d / "config.json").write_text('{"model_type": "chunk_fold", "hidden_size": 2, "num_hidden_layers": 2}')
    return str(d)


def run(model, chunk, n, *questions, **plan_options):
    eng = Engine(model, format="chunk_family", device="cpu", capture=False, prefill_chunk=chunk)
    FoldBackbone.calls = []
    out, _ = eng.run_plans([eng.format.plan(request(n, *questions), **plan_options)])
    return out, FoldBackbone.calls


@pytest.mark.parametrize("n", [65, 128, 129, 200, 256])
def test_chunks_read_what_a_whole_prefill_reads(model, n):
    whole, calls = run(model, 0, n, [3, 4], [5])
    assert calls == [[(0, n, ())]]
    chunked, calls = run(model, 64, n, [3, 4], [5])
    assert chunked == whole
    last = (n - 1) // 64 * 64
    steps = [[(b, 65, (b + 64,))] for b in range(0, last, 64)]   # each chunk and the token at its end, saved there
    assert calls == steps + [[(last, n - last, ())]]


def test_short_prefixes_and_prefix_reads_run_whole(model):
    _, calls = run(model, 64, 64, [3])
    assert calls == [[(0, 64, ())]]
    _, calls = run(model, 64, 200, [3, 4], prefix_read=True)
    assert calls == [[(0, 200, ())]]


def test_a_backbone_that_does_not_say_so_runs_whole(model, monkeypatch):
    monkeypatch.setattr(FoldBackbone, "chunked_prefill", False)
    _, calls = run(model, 64, 200, [3])
    assert calls == [[(0, 200, ())]]
    assert Backbone.chunked_prefill is False


@pytest.mark.parametrize("chunk", [-64, 32, 100])
def test_chunk_is_a_multiple_of_64(model, chunk):
    with pytest.raises(ValueError, match="multiple of 64"):
        Engine(model, format="chunk_family", device="cpu", capture=False, prefill_chunk=chunk)


def test_long_prefixes_run_one_at_a_time(model):
    """Each long prefix's chunks run right before its own forward (one prefix's chunk states held at a time), after
    the plans that run whole; the stats count every token the chunks ran too."""
    eng = Engine(model, format="chunk_family", device="cpu", capture=False, prefill_chunk=64)
    FoldBackbone.calls = []
    plans = [eng.format.plan(request(n, [3, 4])) for n in (150, 40, 140)]
    out, stats = eng.run_plans(plans)
    assert FoldBackbone.calls == [[(0, 40, ())],
                                  [(0, 65, (64,))], [(64, 65, (128,))], [(128, 22, ())],
                                  [(0, 65, (64,))], [(64, 65, (128,))], [(128, 12, ())]]
    assert stats["tokens"] == 40 + 2 + 4 * (65 + 1) + 22 + 2 + 12 + 2   # a chunk: its rows and its one-token branch
    assert stats["micro_batches"] == 3
    whole = Engine(model, format="chunk_family", device="cpu", capture=False)
    assert out == whole.run_plans(plans)[0]


def test_session_marks_stay_in_the_plans_own_forward(model):
    """With the session cache on, the save points of a long prefix stay in its own forward (the last chunk boundary
    moves back before them), so the cache keeps the prefix and a request that extends it resumes there."""
    eng = Engine(model, format="chunk_family", device="cpu", capture=False, prefill_chunk=64, session_cache_gb=0.01,
                 session_min_tokens=64)
    FoldBackbone.calls = []
    first = eng.format.plan(request(300, [3, 4]))
    out, _ = eng.run_plans([first])
    assert FoldBackbone.calls == [[(0, 65, (64,))], [(64, 65, (128,))], [(128, 65, (192,))], [(192, 108, (256,))]]
    assert eng.sessions.stats()["entries"] == 1
    FoldBackbone.calls = []
    again = eng.format.plan(request(300, [5]))
    out2, _ = eng.run_plans([again])
    assert FoldBackbone.calls[0][0][0] == 256   # resumed from the saved prefix
    whole = Engine(model, format="chunk_family", device="cpu", capture=False)
    assert out == whole.run_plans([first])[0] and out2 == whole.run_plans([again])[0]


def test_a_prefix_state_goes_before_the_next_prefix_runs(model, monkeypatch):
    """When the next long prefix starts its chunks, no state of the one before is still held."""
    import gc
    import weakref

    eng = Engine(model, format="chunk_family", device="cpu", capture=False, prefill_chunk=64)
    refs, alive = [], []
    run = Engine._prefill

    def spy(self, p, session):
        gc.collect()
        alive.append(sum(r() is not None for r in refs))
        s, ran = run(self, p, session)
        refs.append(weakref.ref(s["resume"]))
        return s, ran

    monkeypatch.setattr(Engine, "_prefill", spy)
    eng.run_plans([eng.format.plan(request(n, [3, 4])) for n in (150, 200, 140, 260)])
    assert alive == [0, 0, 0, 0]

# SPDX-License-Identifier: Apache-2.0
