"""Layer order and tap boundaries for repeated blocks in the MLX engine."""

import pytest

pytest.importorskip("mlx.core")
from flide.apple.stream import Midloop, _layer_order


loop = Midloop(2, [(1, 2), (4, 4)])


def test_order_and_truncation():
    F, T = False, True
    first = [(0, F, F)] + [(1, T, F), (2, F, T)] * 2 + [(3, F, F)]
    assert _layer_order(6, {None: []}, loop) == first + [(4, T, T)] * 2 + [(5, F, F)]
    assert _layer_order(6, {1: [], 4: []}, loop) == first
    assert _layer_order(6, {0: []}, loop) == []
    assert _layer_order(6, {2: []}, None) == [(0, F, F), (1, F, F)]


def test_tap_after_repeated_block():
    F, T = False, True
    first = [(0, F, F)] + [(1, T, F), (2, F, T)] * 2
    assert _layer_order(6, {3: []}, loop) == first
    assert _layer_order(6, {5: []}, loop) == first + [(3, F, F)] + [(4, T, T)] * 2


@pytest.mark.parametrize("tap", [2])
def test_tap_in_repeated_layer(tap):
    with pytest.raises(ValueError, match="a read inside the block"):
        _layer_order(6, {tap: [], None: []}, loop)

# SPDX-License-Identifier: Apache-2.0

# SPDX-License-Identifier: Apache-2.0
