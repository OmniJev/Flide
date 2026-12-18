"""Row chunks (Engine prefill_chunk on a backbone with `chunked_rows`, as LFM2 and LFM3) on the CPU: the engine hands
the chunk to the backbone, which runs every prefix whole and its per-token work `prefill_rows` rows at a time
(backbones.base.by_rows); the answers are the ones of a whole forward."""
import pytest
import torch

from flide import backbones, formats
from flide.backbones.base import Backbone, by_rows
from flide.formats.base import Format, Plan, Read
from flide.formats.schema import SystemOneRequest
from flide.runtime.engine import Engine

HIDDEN = 3


@backbones.register
class RowBackbone(Backbone):
    """Each token's hidden state is a row-wise function of its id and position, computed through by_rows; `calls`
    records each forward's (stream rows, rows per chunk)."""

    model_types = ("rows_fold",)
    chunked_rows = True
    calls: list = []

    @classmethod
    def load(cls, model_dir, device="cuda:0", dtype="bfloat16", **options):
        b = cls()
        b.device, b.dtype, b.num_layers = torch.device(device), torch.float64, 2
        return b

    def forward(self, batch, pad_to=None):
        x = torch.stack([batch.input_ids.double(), batch.positions.double()], 1)
        sizes = []

        def f(r):
            sizes.append(r.shape[0])
            return torch.stack([r[:, 0] * 3 + r[:, 1], r[:, 0] - r[:, 1], r[:, 0] * r[:, 1]], 1)

        h = by_rows(f, x, self.prefill_rows, HIDDEN)
        type(self).calls.append((x.shape[0], sizes))
        return {layer: h[rows] for layer, rows in batch.reads.items()}


@formats.register("rows_family")
class RowsFamily(Format):
    """The state's tokens as the prefix, each question's as a branch read at its last token."""

    name = "rows_family"

    def __init__(self, model_dir, **options):
        pass

    def load_heads(self, backbone):
        return {"h": lambda h: h}

    def plan(self, request, **options):
        suffixes = [[int(t) for t in q.instructions.split()] for q in request.questions.values()]
        return Plan(list(request.state), suffixes, (Read("h"),))

    def finish(self, request, plan, outputs, **options):
        return {}, {}


def request(n, *questions):
    return SystemOneRequest.model_validate(
        {"state": [(7 * i) % 50 + 1 for i in range(n)],
         "questions": {f"q{i}": {"type": "noul", "instructions": " ".join(map(str, q))} for i, q in enumerate(questions)}})


@pytest.fixture(scope="module")
def model(tmp_path_factory):
    d = tmp_path_factory.mktemp("model")
    (d / "config.json").write_text('{"model_type": "rows_fold", "hidden_size": 3, "num_hidden_layers": 2}')
    return str(d)


def run(model, chunk, n, *questions):
    eng = Engine(model, format="rows_family", device="cpu", capture=False, prefill_chunk=chunk)
    RowBackbone.calls = []
    out, _ = eng.run_plans([eng.format.plan(request(n, *questions))])
    return eng, out, RowBackbone.calls


@pytest.mark.parametrize("T,rows", [(1, 0), (5, 0), (64, 64), (65, 64), (200, 64), (128, 64), (300, 128)])
def test_by_rows_is_the_whole_call(T, rows):
    x = torch.arange(T * 2, dtype=torch.float64).reshape(T, 2)
    sizes = []

    def f(r):
        sizes.append(r.shape[0])
        return torch.cat([r * 2, r.sum(1, keepdim=True)], 1)

    assert torch.equal(by_rows(f, x, rows, 3), f(x))
    sizes.pop()   # the whole call above
    assert sizes == ([T] if not rows or T <= rows else [min(rows, T - a) for a in range(0, T, rows)])


def test_the_engine_hands_the_chunk_to_the_backbone(model):
    eng, _, _ = run(model, 64, 10, [3])
    assert eng.backbone.prefill_rows == 64
    eng, _, _ = run(model, 0, 10, [3])
    assert eng.backbone.prefill_rows == 0
    assert Backbone.chunked_rows is False and Backbone.prefill_rows == 0


@pytest.mark.parametrize("n", [40, 64, 65, 200, 257])
def test_a_prefix_runs_whole_and_answers_as_whole(model, n):
    _, whole, calls = run(model, 0, n, [3, 4], [5])
    T = n + 3
    assert calls == [(T, [T])]
    _, chunked, calls = run(model, 64, n, [3, 4], [5])
    assert calls == [(T, [T] if T <= 64 else [min(64, T - a) for a in range(0, T, 64)])]   # one forward, rows in chunks
    assert chunked == whole

# SPDX-License-Identifier: Apache-2.0
