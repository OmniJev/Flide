"""Several LoRA adapters on one base (serve --lora): the union's zero slots, one adapter copied in at a time, against
each adapter attached alone (no GPU needed)."""
import json

import pytest
import torch
from safetensors.torch import save_file

from flide import lora


class Tiny(torch.nn.Module):
    def __init__(self, seed=0):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        self.model = torch.nn.Module()
        layer = torch.nn.Module()
        layer.self_attn = torch.nn.Module()
        for name, out in (("q_proj", 8), ("k_proj", 4), ("v_proj", 4)):
            setattr(layer.self_attn, name, torch.nn.Linear(8, out, bias=False))
        layer.mlp = torch.nn.Module()
        layer.mlp.down_proj = torch.nn.Linear(8, 8, bias=False)
        self.model.layers = torch.nn.ModuleList([layer])
        with torch.no_grad():
            for p in self.parameters():
                p.copy_(torch.randn(p.shape, generator=g))

    def projections(self):
        a = self.model.layers[0].self_attn
        return {"q": a.q_proj, "k": a.k_proj, "v": a.v_proj, "down": self.model.layers[0].mlp.down_proj}


def adapter(tmp_path, name, ranks, seed, alpha=16):
    """A peft adapter directory (its files under lora/, as lora.view lays them out) with LoRAs of these ranks."""
    g = torch.Generator().manual_seed(seed)
    shapes = {"q": ("self_attn.q_proj", 8), "k": ("self_attn.k_proj", 4), "v": ("self_attn.v_proj", 4),
              "down": ("mlp.down_proj", 8)}
    tensors = {}
    for part, r in ranks.items():
        mod, out = shapes[part]
        key = f"base_model.model.model.layers.0.{mod}"
        tensors[f"{key}.lora_A.weight"] = torch.randn(r, 8, generator=g)
        tensors[f"{key}.lora_B.weight"] = torch.randn(out, r, generator=g)
    d = tmp_path / name / lora.SUB
    d.mkdir(parents=True)
    (d / lora.CONFIG).write_text(json.dumps({"lora_alpha": alpha, "r": max(ranks.values()),
                                             "base_model_name_or_path": "base"}))
    save_file(tensors, str(d / lora.WEIGHTS))
    return lora.Adapter(str(tmp_path / name), "cpu")


def outputs(model, x):
    return {k: m(x) for k, m in model.projections().items()}


@pytest.fixture
def two(tmp_path):
    return {"A": adapter(tmp_path, "A", {"q": 2, "v": 2}, 1), "B": adapter(tmp_path, "B", {"q": 4, "down": 2}, 2)}


def test_each_adapter_matches_it_attached_alone(tmp_path, two):
    x = torch.randn(5, 8, generator=torch.Generator().manual_seed(9))
    served = Tiny()
    union = lora.Union(two)
    union.attach(served)
    slots = lora.Slots(union)
    base = outputs(Tiny(), x)
    for name in ("A", "B"):
        alone = Tiny()
        adapter(tmp_path, f"{name}2", {"A": {"q": 2, "v": 2}, "B": {"q": 4, "down": 2}}[name],
                {"A": 1, "B": 2}[name]).attach(alone)
        want = outputs(alone, x)
        slots.use(name)
        got = outputs(served, x)
        for k in want:
            if name == "B" or k != "q":   # B gives q the largest rank: its slot holds B's LoRA unpadded
                assert torch.equal(got[k], want[k]), (name, k)
            else:   # A's rank-2 LoRA in q's rank-4 slot: the padding adds zeros
                torch.testing.assert_close(got[k], want[k], rtol=1e-6, atol=1e-6)
    slots.use(None)
    for k, y in outputs(served, x).items():
        assert torch.equal(y, base[k]), k


def test_slots_reach_every_fused_copy(two):
    served = Tiny()
    union = lora.Union(two)
    union.attach(served)
    p = served.projections()
    first = lora.attached(torch.cat([p["q"].weight, p["k"].weight, p["v"].weight]), [p["q"], p["k"], p["v"]])
    qkv = lora.attached(torch.cat([p["q"].weight, p["k"].weight, p["v"].weight]), [p["q"], p["k"], p["v"]])
    slots = lora.Slots(union)
    slots.use("A")
    A, B = slots.tensors["A"]["layers.0.self_attn.q_proj.weight"]
    assert torch.equal(qkv.A[:2], A) and not qkv.A[2:4].any()   # q's slot: rank 4, A gives it 2
    assert torch.equal(qkv.B[:8, :2], B)
    slots.use("B")
    A, B = slots.tensors["B"]["layers.0.self_attn.q_proj.weight"]
    assert torch.equal(qkv.A[:4], A) and not qkv.A[4:].any()   # B leaves v without a LoRA
    assert torch.equal(qkv.B[:8, :4], B) and not qkv.B[8:].any()
    assert torch.equal(first.A, qkv.A) and torch.equal(first.B, qkv.B)   # a backbone that fuses twice: both copies
    slots.use(None)
    assert not qkv.A.any() and not qkv.B.any() and not first.A.any()


def test_an_adapter_that_changes_the_base_is_refused(tmp_path):
    a = adapter(tmp_path, "A", {"q": 2}, 1)
    a.full["layers.0.mlp.down_proj.weight"] = torch.zeros(8, 8)
    with pytest.raises(ValueError, match="change the base model itself"):
        lora.Union({"A": a})


def test_models_load_with_the_union_inside_serving(tmp_path, two):
    union = lora.Union(two)
    with lora.serving(union):
        assert lora.load(str(tmp_path / "anything"), "cpu") is union
    assert lora.load(str(tmp_path / "anything"), "cpu") is None


def test_slots_go_where_the_model_is_when_a_weight_was_read_quantized(two):
    """A projection read as float8 or int8 keeps its 16-bit weight on the meta device: its slots go on the device of the
    model's other parameters."""
    model = Tiny()
    q = model.model.layers[0].self_attn.q_proj
    q.weight = torch.nn.Parameter(torch.empty(q.weight.shape, device="meta"), requires_grad=False)
    lora.Union(two).attach(model)
    assert [t.device.type for t in q.lora] == ["cpu", "cpu"]

# SPDX-License-Identifier: Apache-2.0
