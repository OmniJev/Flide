"""LoRA adapters a family brings for some of its plans (Format.adapters, Plan.adapter), and requests whose parts run with
several (Plan.also): whatever shares a round, each part gets the numbers it gets alone, with its own adapter in the slots,
the base model's when it names none. On the CPU."""
import dataclasses
from types import SimpleNamespace

import pytest
import torch

from flide import backbones, formats, lora
from flide.backbones.base import Backbone
from flide.formats.base import Format, Plan, Read
from flide.formats.schema import SystemOneRequest
from flide.runtime.engine import Engine

PROJ = "layers.0.mlp.up_proj.weight"
TABLE = torch.randn(32, 4, generator=torch.Generator().manual_seed(1))
W = torch.randn(4, 4, generator=torch.Generator().manual_seed(2))
LORA = {name: tuple(torch.randn(*s, generator=torch.Generator().manual_seed(k)) for s in ((r, 4), (4, r)))
        for k, (name, r) in enumerate((("one", 1), ("two", 3)), 3)}
SCALE = 0.5


@backbones.register
class OneProjection(Backbone):
    model_types = ("adapter_projection",)
    session_states = False
    graphs = None

    def request_graphs(self):
        return self.graphs

    @classmethod
    def load(cls, model_dir, device="cpu", dtype="bfloat16", **options):
        b = cls()
        b.device, b.dtype, b.num_layers = torch.device(device), torch.float32, 1
        b.model, layer = torch.nn.Module(), torch.nn.Module()
        layer.mlp = torch.nn.Module()
        layer.mlp.up_proj = torch.nn.Linear(4, 4, bias=False)
        layer.mlp.up_proj.weight.data.copy_(W)
        b.model.layers = torch.nn.ModuleList([layer])
        b.model.visual = torch.nn.Module()
        b.model.visual.proj = torch.nn.Linear(4, 4, bias=False)
        adapters = lora.load(model_dir, device)
        if adapters is not None:
            adapters.attach(b.model)
        return b

    def forward(self, batch, pad_to=None):
        h = self.model.layers[0].mlp.up_proj(TABLE[batch.input_ids])
        return {layer: h[rows] for layer, rows in batch.reads.items()}


@formats.register("adapter_family")
class AdapterFamily(Format):
    """A question names its adapter in its instructions; each is a part of the request's plan."""

    name = "adapter_family"

    def __init__(self, model_dir):
        pass

    def adapters(self, device):
        return {n: lora.Adapter.of({PROJ: pair}, SCALE) for n, pair in LORA.items()}

    def load_heads(self, backbone):
        return {}

    def plan(self, request, **_):
        first, *also = [Plan([1, 2], [[int(x) for x in request.state]], (Read(None),), adapter=q.instructions)
                        for q in request.questions.values()]
        return dataclasses.replace(first, data=list(request.questions), also=also)

    def finish(self, request, plan, outputs, **_):
        return {name: out[0][0] for name, out in zip(plan.data, outputs)}, {}


@pytest.fixture(scope="module")
def engine(tmp_path_factory):
    d = tmp_path_factory.mktemp("model")
    (d / "config.json").write_text(CONFIG)
    return Engine(str(d), format="adapter_family", device="cpu", capture=False)


def want(token: int, adapter: str | None) -> torch.Tensor:
    x = TABLE[token]
    y = x @ W.T
    if adapter is not None:
        A, B = LORA[adapter]
        y = y + SCALE * (x @ A.T) @ B.T
    return y


def plans(*adapters):
    return [Plan([1, 2], [[3 + i], [9 + i, 10 + i]], (Read(None),), adapter=a) for i, a in enumerate(adapters)]


ORDER = ("two", None, "one", "two", None, "one", "one")


@pytest.mark.parametrize("way", ["run_plans", "forward", "one by one"])
def test_each_plan_gets_its_own_adapter(engine, way):
    todo = plans(*ORDER)
    if way == "run_plans":
        out, stats = engine.run_plans(todo)
        assert stats["tokens"] == sum(p.tokens for p in todo) and stats["micro_batches"] == 3   # one an adapter
    elif way == "forward":
        out, paths = engine.forward(todo, "batch")
        assert paths == ["packed"] * len(todo)
    else:
        out = [engine._run_one(p)[0] for p in todo]
    for i, (a, got) in enumerate(zip(ORDER, out)):
        for read, token in zip(got, (3 + i, 10 + i)):
            torch.testing.assert_close(torch.tensor(read[0][0]), want(token, a), rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("way", ["run_plans", "forward", "one by one"])
def test_a_plan_brings_parts_with_other_adapters(engine, way):
    """Its outputs are its branches, then its parts' in order, whatever the order their adapters run in."""
    a, b, c, d, e = plans("two", "one", None, "two", "one")
    todo = [dataclasses.replace(a, also=[b, c]), d, dataclasses.replace(c, also=[a, e])]
    assert [p.tokens for p in todo] == [15, 5, 15]
    if way == "run_plans":
        out, stats = engine.run_plans(todo)
        assert stats["tokens"] == 35
    elif way == "forward":
        out, paths = engine.forward(todo, "batch")
        assert paths == ["packed"] * 3
    else:
        out = [engine._run_one(p)[0] for p in todo]
    asked = [(0, "two"), (1, "one"), (2, None)], [(3, "two")], [(2, None), (0, "two"), (4, "one")]
    for got, parts in zip(out, asked):
        assert len(got) == 2 * len(parts)
        for k, (i, adapter) in enumerate(parts):
            for (read,), token in zip(got[2 * k: 2 * k + 2], (3 + i, 10 + i)):
                torch.testing.assert_close(torch.tensor(read[0]), want(token, adapter), rtol=1e-5, atol=1e-5)


def test_an_adapters_round_that_fails_leaves_the_others_their_answers(engine, monkeypatch):
    """Its plans, and those that bring a part to it, get the error as their output; `forward` raises it."""
    forward = OneProjection.forward

    def short(self, batch, pad_to=None):
        if 31 in batch.input_ids:
            raise torch.OutOfMemoryError("no memory")
        return forward(self, batch, pad_to)

    monkeypatch.setattr(OneProjection, "forward", short)
    a, b, c, d = plans("two", "one", None, "two")
    bad = Plan([1, 2], [[31]], (Read(None),), adapter="one")
    todo = [a, dataclasses.replace(c, also=[bad]), b, d, dataclasses.replace(bad, also=[c])]
    outs, paths = engine.forward_collect(engine.forward_launch(todo, "batch"))
    assert [isinstance(out, torch.OutOfMemoryError) for out in outs] == [False, True, True, False, True]
    assert paths == ["packed"] * 5
    for i in (0, 3):
        torch.testing.assert_close(torch.tensor(outs[i][0][0][0]), want(3 + i, "two"), rtol=1e-5, atol=1e-5)
    with pytest.raises(torch.OutOfMemoryError):
        engine.forward(todo, "batch")


def test_a_request_with_several_adapters_answers_in_one_round(engine):
    req = SystemOneRequest.model_validate({"state": [5], "questions": {
        n: {"type": "noul", "instructions": a} for n, a in (("a", "one"), ("b", None), ("c", "two"))}})
    answers, _ = engine.decide(req)
    assert list(answers) == ["a", "b", "c"]
    for n, a in (("a", "one"), ("b", None), ("c", "two")):
        torch.testing.assert_close(torch.tensor(answers[n]), want(5, a), rtol=1e-5, atol=1e-5)


def test_the_base_answers_keep_the_same_bits(engine):
    before = engine.run_plans(plans(None))[0]
    engine.run_plans(plans("one", "two"))
    assert engine.run_plans(plans(None))[0] == before


CONFIG = '{"model_type": "adapter_projection", "hidden_size": 4, "num_hidden_layers": 1}'


def test_the_products_are_left_out_only_where_no_graph_mixes_the_two(tmp_path, monkeypatch):
    """The base model's rounds leave the adapters' products out without graphs, and on graphs that keep the two kinds
    apart, which hear of each turn. On others, and with an adapter on a module some other graph may hold (a vision
    tower's), they always run."""
    (tmp_path / "config.json").write_text(CONFIG)
    heard = []
    for graphs, module, leaves in ((None, PROJ, True), (SimpleNamespace(adapted=heard.append), PROJ, True),
                                   (SimpleNamespace(), PROJ, False), (None, "visual.proj.weight", False),
                                   (SimpleNamespace(adapted=heard.append), "visual.proj.weight", False)):
        monkeypatch.setattr(OneProjection, "graphs", graphs)
        monkeypatch.setattr(AdapterFamily, "adapters", lambda self, device: {"one": lora.Adapter.of({module: LORA["one"]})})
        slots = Engine(str(tmp_path), format="adapter_family", device="cpu", capture=False)._slots
        assert (slots.leaves, slots.switch.on) == (leaves, not leaves)
        slots.use("one")
        slots.use(None)
        A, B = slots.modules[module].lora
        assert slots.switch.on is not leaves and bool(B.any()) is leaves
    assert heard == [False, True, False]


class Recorder:
    """Stands in for a backbone's graphs: which are captured, and whether with the adapters' products."""

    flat_max, read_rows = 999, False

    def __init__(self):
        self.on, self.seen = None, []

    def adapted(self, on):
        self.on = on

    def leave_rows(self):
        self.read_rows = True

    def capture_flat(self, max_tokens=None):
        self.seen.append(("flat", self.on, max_tokens))

    def capture_rows(self, max_tokens=None):
        self.seen.append(("rows", self.on, max_tokens))


@pytest.mark.parametrize("rows", [False, True])
@pytest.mark.parametrize("own", [False, True])
def test_every_kind_of_graph_the_rounds_run_is_captured(tmp_path, monkeypatch, own, rows):
    """The base model's, then the adapters' with their products; those of a family that reads many tokens of a sequence
    too, only with an adapter when it brings its own. The engine of one adapter among several asks for the same."""
    (tmp_path / "config.json").write_text(CONFIG)
    monkeypatch.setattr(OneProjection, "graphs", Recorder())
    monkeypatch.setattr(AdapterFamily, "read_rows", rows)
    more = {}
    if not own:   # serve --lora
        monkeypatch.setattr(AdapterFamily, "adapters", lambda self, device: {})
        more = {"adapters": lora.Union({"x": lora.Adapter.of({PROJ: LORA["one"]})})}
    engine = Engine(str(tmp_path), format="adapter_family", device="cpu", capture=False, **more)
    graphs = engine.backbone.graphs
    want = [("flat", False), *([("rows", False)] if rows and not own else []), ("flat", True), *([("rows", True)] if rows else [])]
    engine._slots.use(engine._slots.names()[-1])   # whatever ran last: a calibration for int8 leaves an adapter there
    engine._capture_flat(64)
    assert graphs.seen == [(*w, 64) for w in want] and graphs.on is False
    graphs.seen.clear()
    assert engine.capture_rounds() == 999 and graphs.seen == [(*w, None) for w in want]


def test_an_engine_on_anothers_backbone_takes_its_lock(tmp_path, monkeypatch):
    """serve --lora: the adapters take turns in the slots, so none is copied there in the middle of another engine's
    round."""
    (tmp_path / "config.json").write_text(CONFIG)
    monkeypatch.setattr(AdapterFamily, "adapters", lambda self, device: {})
    union = lora.Union({"x": lora.Adapter.of({PROJ: LORA["one"]}, SCALE)})
    base = Engine(str(tmp_path), format="adapter_family", device="cpu", capture=False, adapters=union)
    mine = Engine(str(tmp_path), format="adapter_family", device="cpu", share=base, adapter="x")
    assert mine._lock is base._lock
    for engine, adapter in ((mine, "one"), (base, None), (mine, "one")):
        (out,), _ = engine.forward(plans(None), "batch")
        torch.testing.assert_close(torch.tensor(out[0][0][0]), want(3, adapter), rtol=1e-5, atol=1e-5)


def test_an_engine_without_adapters_captures_its_flat_graphs_once(tmp_path, monkeypatch):
    (tmp_path / "config.json").write_text(CONFIG)
    monkeypatch.setattr(OneProjection, "graphs", Recorder())
    monkeypatch.setattr(AdapterFamily, "adapters", lambda self, device: {})
    engine = Engine(str(tmp_path), format="adapter_family", device="cpu", capture=False)
    assert engine.capture_rounds() == 999 and engine.backbone.graphs.seen == [("flat", None, None)]
    monkeypatch.setattr(OneProjection, "graphs", None)
    assert engine.capture_rounds() is None


def test_a_checkpoint_with_its_own_adapters_takes_no_others(tmp_path):
    (tmp_path / "config.json").write_text(CONFIG)
    other = lora.Union({"x": lora.Adapter.of({PROJ: LORA["one"]})})
    with pytest.raises(ValueError, match="LoRA adapters of its own"):
        Engine(str(tmp_path), format="adapter_family", device="cpu", capture=False, adapters=other)

# SPDX-License-Identifier: Apache-2.0
