"""CPU tests for non-CUDA `flide.tp` entry-point dispatch."""
from importlib import metadata
import types

import pytest

from flide.runtime import tp


def test_launch_dispatches_to_matching_flide_tp_entrypoint(monkeypatch):
    captured = {}

    def _fake_launcher(model_type, model_dir, device, dtype, size, options):
        captured["args"] = (model_type, model_dir, device, dtype, size, options)
        return "fake-tp-backbone"

    fake_ep = types.SimpleNamespace(name="cpu", load=lambda: _fake_launcher)
    monkeypatch.setattr(metadata, "entry_points", lambda *, group=None: [fake_ep] if group == "flide.tp" else [])

    out = tp.launch("qwen3_5", "/tmp/model", "cpu", "bfloat16", 2, {"opt": 1})
    assert out == "fake-tp-backbone"
    assert captured["args"] == ("qwen3_5", "/tmp/model", "cpu", "bfloat16", 2, {"opt": 1})


def test_launch_raises_when_non_cuda_entrypoint_missing(monkeypatch):
    monkeypatch.setattr(metadata, "entry_points", lambda *, group=None: [])
    with pytest.raises(ValueError, match="flide.tp"):
        tp.launch("qwen3_5", "/tmp/model", "cpu", "bfloat16", 2, {})

# SPDX-License-Identifier: Apache-2.0
