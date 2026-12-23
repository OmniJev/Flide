"""The `flide.platforms` entry points, on the CPU: a device's platform found by the name before its colon and
loaded only when that device is chosen; the startup check, the thread's device, the runtime settings and the backbone
coming from it; the kernel bundles, the launcher and the CUDA checks left out."""
import types
from importlib import metadata

import pytest
import torch

from flide import platforms
from flide.formats.base import Format
from flide.runtime import engine as engine_mod
from flide.runtime import env


class FakeEntryPoint:
    def __init__(self, name, module, value="fake_platform.module"):
        self.name, self.module, self.value, self.loads = name, module, value, 0

    def load(self):
        self.loads += 1
        return self.module


def fake_platform(calls):
    m = types.ModuleType("fake_platform")
    m.check_device = lambda device: calls.append(("check_device", device))
    m.set_device = lambda device: calls.append(("set_device", device))
    m.validate_runtime = lambda **kw: calls.append(("validate_runtime", kw))

    def load_backbone(model_dir, **kw):
        calls.append(("load_backbone", model_dir, kw))
        return types.SimpleNamespace(device=torch.device("cpu"), dtype=torch.float32, num_layers=2)

    m.load_backbone = load_backbone
    return m


@pytest.fixture
def registry(monkeypatch):
    eps = []
    monkeypatch.setattr(metadata, "entry_points", lambda *, group=None: eps if group == platforms.GROUP else [])
    monkeypatch.setattr(platforms, "_loaded", {})
    return eps


def test_builtin_and_unregistered_devices_have_no_platform(registry):
    ep = FakeEntryPoint("demo", fake_platform([]))
    registry.append(ep)
    assert platforms.get("cuda:1") is None and platforms.get("mlx") is None
    assert platforms.get("xpu:0") is None   # runs as a torch device, as before
    assert ep.loads == 0   # loaded only when its own device is chosen
    assert platforms.get("demo:1") is ep.module and platforms.get("demo") is ep.module
    assert ep.loads == 1


def test_a_platform_lacking_a_function_or_named_twice_is_refused(registry):
    m = fake_platform([])
    del m.load_backbone
    registry.append(FakeEntryPoint("half", m))
    with pytest.raises(RuntimeError, match="load_backbone"):
        platforms.get("half:0")
    registry[:] = [FakeEntryPoint("two", fake_platform([]), "a.p"), FakeEntryPoint("two", fake_platform([]), "b.p")]
    with pytest.raises(RuntimeError, match="a.p, b.p"):
        platforms.get("two:0")


def test_check_device_asks_the_platform(registry):
    calls = []
    registry.append(FakeEntryPoint("demo", fake_platform(calls)))
    env.check_device("demo:3")
    assert calls == [("check_device", "demo:3")]


def test_engine_loads_through_the_platform(registry, monkeypatch, tmp_path):
    calls = []
    registry.append(FakeEntryPoint("demo", fake_platform(calls)))

    def never(*a, **k):
        raise AssertionError("not on a platform's device")

    for mod, attr in ((engine_mod.kcache, "seed"), (engine_mod.kcache, "tune"), (engine_mod.kcache, "progress"),
                      (engine_mod.launcher, "install"), (engine_mod, "check_cuda")):
        monkeypatch.setattr(mod, attr, never)

    class Family(Format):
        name, dtype, backbones, merge_lora = "fake", None, (), False
        backbone_options = {"tp": 2, "quantize": "int8"}

        def __init__(self, model_dir, **options):
            self.attention = "causal"

        @staticmethod
        def run_dir(model_dir):
            return model_dir

        def load_heads(self, backbone):
            return {}

    config = types.SimpleNamespace(model_type="fake_type")
    monkeypatch.setattr(engine_mod, "resolve_model", lambda m: str(tmp_path))
    monkeypatch.setattr(engine_mod, "model_config", lambda d: config)
    monkeypatch.setattr(engine_mod.formats, "detect", lambda d, c, f: Family)
    monkeypatch.setattr(engine_mod, "refuse_length_rope", lambda c: None)
    eng = engine_mod.Engine("m", device="demo:1", capture=False, session_cache_gb=0.0, prefill_chunk=128)
    assert [c[0] for c in calls] == ["check_device", "set_device", "validate_runtime", "load_backbone"]
    assert calls[0][1] == "demo:1"   # an Engine made in Python checks its device, as the command line does
    assert calls[2][1] == {"batch_invariant": False, "adapters": None, "prefill_chunk": 128, "session_cache_gb": 0.0,
                           "share": None}
    _, model_dir, kw = calls[3]
    assert model_dir == str(tmp_path) and kw["config"] is config and kw["family"] is Family
    assert (kw["device"], kw["dtype"], kw["tp_size"]) == ("demo:1", "bfloat16", 2)
    assert kw["options"] == {"quantize": "int8"}   # the platform quantizes, from its options
    assert eng.device == "demo:1" and eng.platform is registry[0].module


if __name__ == "__main__":
    import sys

    sys.exit(pytest.main([__file__, "-q"]))

# SPDX-License-Identifier: Apache-2.0
