"""CPU tests for non-CUDA runtime guards (Triton-free runs() and Engine._host blocking D2H)."""
import types

import numpy as np
import torch

from flide import settings
from flide.runtime.engine import Engine
from flide.runtime.ranges import runs


def test_runs_handles_both_batch_invariant_modes():
    ranges = np.array([
        [0, 1, 0, 0],
        [0, 2, 0, 0],
        [0, 2, 2, 3],
        [0, 2, 2, 4],
        [0, 2, 4, 5],
    ], dtype=np.int32)
    prev = settings.batch_invariant
    try:
        settings.batch_invariant = False
        assert runs(ranges, by_row=True) == 2
        assert runs(ranges.T, by_row=False) == 2
        assert runs(np.zeros((0, 4), dtype=np.int32), by_row=True) == 0

        settings.batch_invariant = True
        assert runs(ranges, by_row=True) == 3
    finally:
        settings.batch_invariant = prev


def test_engine_host_copy_uses_blocking_transfer_for_non_cuda():
    seen = []

    class _RecordingTensor:
        def float(self):
            return self

        def to(self, device, non_blocking=False):
            seen.append((device, non_blocking))
            return torch.zeros(1)

    eng = object.__new__(Engine)
    eng.heads = {}
    eng.backbone = types.SimpleNamespace(device=torch.device("cpu"))
    eng._host(_RecordingTensor(), head=None)
    assert seen == [("cpu", False)]

    seen.clear()
    eng.backbone = types.SimpleNamespace(device=torch.device("cuda:0"))
    eng._host(_RecordingTensor(), head=None)
    assert seen == [("cpu", True)]

# SPDX-License-Identifier: Apache-2.0
