from unittest.mock import MagicMock, Mock

import pytest
import torch

from flide import settings
from flide.kernels.fp8 import Fp8Weight


@pytest.mark.parametrize("enabled,name,expected", [
    (False, "NVIDIA L4", False), (True, "NVIDIA L4", True), (True, "NVIDIA L40", False),
])
def test_dispatch(monkeypatch, enabled, name, expected):
    monkeypatch.setattr(settings, "l4_fast_accum", enabled)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda device: name)
    op = Mock()
    monkeypatch.setattr(torch, "_scaled_mm", op)
    w = Fp8Weight(MagicMock(is_cuda=True, shape=(16, 32)), torch.ones(16), None, torch.bfloat16)
    w.scaled(Mock(), Mock())
    assert op.call_args.kwargs["use_fast_accum"] is expected
    assert w.split(8)[0].fast_accum is expected


def test_invariant(monkeypatch):
    from flide.kernels import fp8_invariant

    monkeypatch.setattr(settings, "batch_invariant", True)
    op = Mock()
    monkeypatch.setattr(fp8_invariant, "mm_scaled", op)
    w = Fp8Weight(torch.zeros(16, 32), torch.ones(16), None, torch.bfloat16)
    w.fast_accum = True
    assert w.scaled(Mock(), Mock()) is op.return_value


@pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.get_device_name() != "NVIDIA L4", reason="L4 only")
@pytest.mark.parametrize("enabled", [False, True])
def test_exact_product(monkeypatch, enabled):
    monkeypatch.setattr(settings, "l4_fast_accum", enabled)
    x = torch.eye(128, device="cuda", dtype=torch.bfloat16)
    w = Fp8Weight.from_weight(x)
    assert w.fast_accum is enabled
    assert torch.equal(w(x), x)
