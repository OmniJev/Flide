import importlib
from unittest.mock import MagicMock, Mock

import pytest
import torch

from flide import settings
from flide.kernels import gpu
from flide.kernels.fp8 import Fp8Weight


@pytest.mark.parametrize("value,expected", [(None, True), ("0", False), ("1", True)])
def test_switch(monkeypatch, value, expected):
    if value is None:
        monkeypatch.delenv("FLIDE_FP8_FAST_ACCUM", raising=False)
    else:
        monkeypatch.setenv("FLIDE_FP8_FAST_ACCUM", value)
    try:
        assert importlib.reload(settings).fp8_fast_accum is expected
    finally:
        monkeypatch.undo()
        importlib.reload(settings)


@pytest.mark.parametrize("enabled,ada,expected", [
    (False, True, False), (True, True, True), (True, False, False),
])
def test_dispatch(monkeypatch, enabled, ada, expected):
    monkeypatch.setattr(settings, "fp8_fast_accum", enabled)
    monkeypatch.setattr(gpu, "sm89", lambda device=None: ada)
    op = Mock()
    monkeypatch.setattr(torch, "_scaled_mm", op)
    w = Fp8Weight(MagicMock(is_cuda=True, shape=(16, 32)), torch.ones(16), None, torch.bfloat16)
    w.scaled(Mock(), Mock())
    assert op.call_args.kwargs["use_fast_accum"] is expected
    assert w.split(8)[0].fast_accum is expected


@pytest.mark.parametrize("cap,amd,expected", [
    ((8, 9), False, True), ((8, 6), False, False), ((9, 0), False, False), ((12, 0), False, False), ((8, 9), True, False),
])
def test_sm89(monkeypatch, cap, amd, expected):
    monkeypatch.setattr(gpu, "_cap", lambda device=None: cap)
    monkeypatch.setattr(gpu, "AMD", amd)
    assert gpu.sm89() is expected


def test_cpu_weight(monkeypatch):
    monkeypatch.setattr(settings, "fp8_fast_accum", True)
    assert Fp8Weight(torch.zeros(16, 32), torch.ones(16), None, torch.bfloat16).fast_accum is False


def test_invariant(monkeypatch):
    from flide.kernels import fp8_invariant

    monkeypatch.setattr(settings, "batch_invariant", True)
    op = Mock()
    monkeypatch.setattr(fp8_invariant, "mm_scaled", op)
    w = Fp8Weight(torch.zeros(16, 32), torch.ones(16), None, torch.bfloat16)
    w.fast_accum = True
    assert w.scaled(Mock(), Mock()) is op.return_value


@pytest.mark.skipif(not torch.cuda.is_available() or not gpu.sm89(), reason="Ada only")
@pytest.mark.parametrize("enabled", [False, True])
def test_exact_product(monkeypatch, enabled):
    monkeypatch.setattr(settings, "fp8_fast_accum", enabled)
    x = torch.eye(128, device="cuda", dtype=torch.bfloat16)
    w = Fp8Weight.from_weight(x)
    assert w.fast_accum is enabled
    assert torch.equal(w(x), x)

# SPDX-License-Identifier: Apache-2.0
