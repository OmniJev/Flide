"""What a backbone plugin for another accelerator relies on, on the CPU: packing imports no Triton, the engine waits
for and frees memory on the device's own accelerator and copies head outputs to the host before reading them there,
and tensor parallelism on such a device comes from the launcher its plugin registers."""
import subprocess
import sys
import types
from importlib import metadata

import numpy as np
import pytest
import torch

from flide import ranges, settings
from flide.runtime import env, tp
from flide.runtime.engine import Engine


def test_packing_imports_no_triton():
    code = ("import sys; sys.modules['triton'] = None\n"
            "import flide.backbones.pack, flide.runtime.tp\n"
            "from flide.ranges import runs\n"
            "print(runs([[0, 0, 4], [3, 3, 9], [0, 0, 0], [0, 0, 0]]))")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert out.returncode == 0, out.stderr
    assert out.stdout.strip() == "2"


@pytest.mark.parametrize("invariant", [False, True])
def test_runs_matches_groups(invariant, monkeypatch):
    monkeypatch.setattr(settings, "batch_invariant", invariant)
    rng = np.random.default_rng(0)
    lo1 = rng.integers(0, 3, 64)
    lo2 = rng.integers(0, 3, 64)
    r = np.stack([lo1, lo1 + rng.integers(0, 2, 64), lo2, lo2 + rng.integers(0, 2, 64)])
    if invariant:
        g = np.where(r[0] < r[1], r[0] * 2 ** 32 + np.where(r[2] < r[3], r[2] + 1, 0), -1)
    else:
        g = np.where(r[0] < r[1], 2 * r[0] + (r[2] < r[3]), -1)
    want = 1 + sum(int(a != b) for a, b in zip(g[1:], g[:-1]))
    assert ranges.runs(r) == want
    assert ranges.runs(r.T, by_row=True) == want
    assert ranges.runs(np.zeros((4, 0), dtype=np.int64)) == 0


def test_kernel_module_keeps_runs():
    pytest.importorskip("triton")
    from flide.kernels import attention

    assert attention.runs is ranges.runs


def test_device_helpers(monkeypatch):
    assert env.accelerator("cpu") is None
    env.synchronize("cpu")
    env.empty_cache("cpu")
    calls = []
    fake = types.SimpleNamespace(synchronize=lambda: calls.append("sync"), empty_cache=lambda: calls.append("free"))
    monkeypatch.setattr(torch, "get_device_module", lambda kind: fake if kind == "meta" else None)
    env.synchronize("meta")
    env.empty_cache(torch.device("meta"))
    assert calls == ["sync", "free"]
    monkeypatch.setattr(torch, "get_device_module", lambda kind: types.SimpleNamespace())
    env.synchronize("meta")   # an accelerator module without these does nothing


def test_copies_wait_off_cuda():
    assert env.async_copies("cuda:0") and env.async_copies(torch.device("cuda", 1))
    assert not env.async_copies("cpu") and not env.async_copies("meta")
    assert env.copies_done("cpu") is None and env.copies_done(torch.device("meta")) is None


class _Out:
    def __init__(self):
        self.copies = []

    def float(self):
        return self

    def to(self, device, non_blocking=False):
        self.copies.append((device, non_blocking))
        return self


@pytest.mark.parametrize("kind,waits", [("cuda", False), ("cpu", True), ("meta", True)])
def test_host_copy_waits_off_cuda(kind, waits):
    eng = types.SimpleNamespace(backbone=types.SimpleNamespace(device=torch.device(kind)), _kept=lambda head: False)
    y = _Out()
    Engine._host(eng, y, None)
    assert y.copies == [("cpu", not waits)]


def test_tensor_parallel_from_plugin(monkeypatch):
    got = {}

    def launcher(*args):
        got["args"] = args
        return "backbone"

    eps = [types.SimpleNamespace(name="cpu", load=lambda: launcher)]
    monkeypatch.setattr(metadata, "entry_points", lambda *, group=None: eps if group == tp.GROUP else [])
    assert tp.launch("qwen3_5", "/m", "cpu", "bfloat16", 2, {"a": 1}) == "backbone"
    assert got["args"] == ("qwen3_5", "/m", "cpu", "bfloat16", 2, {"a": 1})
    monkeypatch.setattr(metadata, "entry_points", lambda *, group=None: [])
    with pytest.raises(ValueError, match=tp.GROUP):
        tp.launch("qwen3_5", "/m", "meta", "bfloat16", 2, {})

# SPDX-License-Identifier: Apache-2.0
