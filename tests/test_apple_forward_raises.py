"""On the Mac backend, `forward` raises a plan's error the way the CUDA engine does, and `forward_launch` keeps it in
the plan's place so the batcher answers that request alone.

    python -m pytest tests/test_apple_forward_raises.py
"""
import pytest

pytest.importorskip("mlx.core")

from flide.apple.engine import Engine  # noqa: E402


def test_forward_raises_a_failed_plan():
    e = Engine.__new__(Engine)

    def run(plan):
        raise ValueError("bad plan")

    e._run = run
    assert isinstance(e.forward_launch([object()])[0][0], ValueError)
    with pytest.raises(ValueError, match="bad plan"):
        e.forward([object()])

# SPDX-License-Identifier: Apache-2.0
