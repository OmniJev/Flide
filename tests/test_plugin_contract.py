"""The interface a model family (Format: load_heads, plan, follow_up, finish) and a backbone (Backbone: load, forward)
from another package implement, run end to end by the engine on the CPU. A release that changes what the engine asks
of them, or what it hands them, fails here first."""
import pytest
import torch

from flide import backbones, formats
from flide.backbones.base import Backbone
from flide.formats.base import Format, Plan, Read
from flide.formats.schema import SystemOneRequest
from flide.runtime.engine import Engine
from flide.runtime.pack import Job, pack

HIDDEN = 4


@backbones.register
class TableBackbone(Backbone):
    """A token's hidden state is its row of a table, plus 1000 a layer before the last: a read is checkable by hand."""

    model_types = ("contract_table",)
    session_states = False
    loaded = {}

    @classmethod
    def load(cls, model_dir, device="cuda:0", dtype="bfloat16", **options):
        b = cls()
        b.device, b.dtype, b.num_layers = torch.device(device), torch.float32, 2
        b.table = torch.arange(64 * HIDDEN, dtype=torch.float32, device=b.device).reshape(64, HIDDEN)
        cls.loaded = {"dtype": dtype, "options": options}
        return b

    def forward(self, batch, pad_to=None):
        return {layer: self.table[batch.input_ids[rows]] + (0 if layer is None else 1000 * layer)
                for layer, rows in batch.reads.items()}


@formats.register("contract_family")
class TableFamily(Format):
    """The state's tokens as the prefix and each question's as a suffix; per branch, the first value of the last token
    after the last layer and two values of the last two tokens after layer 1; a second round when asked."""

    name = "contract_family"
    dtype = "float16"

    def __init__(self, model_dir, **options):
        self.options = options

    def load_heads(self, backbone):
        return {"first": lambda h: h[:, :1], "pair": lambda h: h[:, :2]}

    def plan(self, request, **options):
        suffixes = [[int(t) for t in q.instructions.split()] for q in request.questions.values()]
        return Plan(list(request.state), suffixes, (Read("first"), Read("pair", layer=1, positions=(-2, -1))))

    def follow_up(self, request, plan, outputs, **options):
        if options.get("again") and plan.data is None:
            return Plan(plan.prefix, plan.suffixes, plan.reads, data="again")
        return None

    def finish(self, request, plan, outputs, **options):
        answers = {name: {"last": o[0][0], "pairs": o[1]} for name, o in zip(request.questions, outputs)}
        return answers, {"rounds": 2 if plan.data else 1}


def request(state, *questions):
    return SystemOneRequest.model_validate(
        {"state": state, "questions": {f"q{i}": {"type": "noul", "instructions": " ".join(map(str, q))}
                                       for i, q in enumerate(questions)}})


@pytest.fixture(scope="module")
def engine(tmp_path_factory):
    d = tmp_path_factory.mktemp("model")
    (d / "config.json").write_text('{"model_type": "contract_table", "hidden_size": 4, "num_hidden_layers": 2}')
    return Engine(str(d), format="contract_family", device="cpu", capture=False, backbone_options={"probe": 1},
                  shards=3)


def last(t):
    return float(t * HIDDEN)


def pair(t):
    return [float(t * HIDDEN) + 1000, float(t * HIDDEN + 1) + 1000]


def test_loaded_as_asked(engine):
    assert isinstance(engine.backbone, TableBackbone)
    assert TableBackbone.loaded["dtype"] == "float16"   # the family's own dtype, none named
    assert TableBackbone.loaded["options"].get("probe") == 1
    assert engine.format.options == {"shards": 3}


def test_reads_reach_their_heads(engine):
    plans = [engine.format.plan(request([1, 2, 3], [4, 5], [6, 7])), engine.format.plan(request([8, 9], [10, 11, 12]))]
    out, stats = engine.run_plans(plans)
    assert stats["tokens"] == 3 + 2 + 2 + 2 + 3
    assert out[0] == [[[[last(5)]], [pair(4), pair(5)]], [[[last(7)]], [pair(6), pair(7)]]]
    assert out[1] == [[[[last(12)]], [pair(11), pair(12)]]]


def test_a_plan_alone_reads_what_it_reads_in_a_batch(engine):
    plans = [engine.format.plan(request([1, 2, 3], [4, 5], [6, 7])), engine.format.plan(request([8, 9], [10, 11, 12]))]
    together, _ = engine.run_plans(plans)
    for p, t in zip(plans, together):
        alone, _ = engine.run_plans([p])
        assert alone[0] == t


def test_decide_plans_follows_up_and_finishes(engine):
    answers, meta = engine.decide(request([1, 2, 3], [4, 5]))
    assert answers == {"q0": {"last": [last(5)], "pairs": [pair(4), pair(5)]}}
    assert meta["rounds"] == 1 and set(meta["timing"]) == {"plan_s", "forward_s", "total_s"}
    again, meta = engine.decide(request([1, 2, 3], [4, 5]), again=True)
    assert again == answers and meta["rounds"] == 2


def test_the_graphs_and_the_packed_path_read_the_same_positions():
    """A read position counts from the end of the branch, or from the start of its sequence: the prefix, then the branch."""
    prefix, suffixes = [10, 11, 12], [[20, 21, 22, 23], [30, 31, 32]]
    reads = [(Read(None, positions=(3, -1)),), (Read(None, positions=(4, -2)),)]
    plan, stream = Plan(prefix, suffixes, reads), pack([Job(prefix, suffixes, reads)], "cpu")
    packed = stream.input_ids[stream.reads[None]].tolist()
    assert packed == [20, 23, 31, 31]
    assert [s[p] for s, at in zip(suffixes, Engine._branch_spots(plan)) for p in at] == packed
    alone = Plan(prefix, suffixes[:1], reads[:1])
    assert [(prefix + suffixes[0])[p] for p in Engine._spots(alone)] == packed[:2]
    assert Engine._branch_spots(Plan(prefix, suffixes, (Read(None, positions=(2, -1)),))) is None   # one in the prefix

# SPDX-License-Identifier: Apache-2.0
