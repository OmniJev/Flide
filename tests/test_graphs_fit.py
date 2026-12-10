"""Qwen3.5 and Qwen4 run without CUDA graphs, and say so once, when a Gated DeltaNet layer's key heads are not 128
channels wide: the graphs' convolution L2-normalizes heads of one 128-channel block itself, the eager path any width."""
import logging
from types import SimpleNamespace

import pytest
import torch

from flide.backbones.qwen35.decoder import Qwen35
from flide.backbones.qwen4.decoder import Qwen4


def _model(kind, width):
    gdn = SimpleNamespace(linear_attn=SimpleNamespace(head_k_dim=width))
    bb = SimpleNamespace(layers=[gdn, SimpleNamespace(), gdn], cuda_graphs=True, device=torch.device("cuda", 0),
                         layer_types=["linear_attention", "full_attention", "linear_attention"])
    bb._graphs_fit = lambda: kind._graphs_fit(bb)
    return bb


@pytest.mark.parametrize("kind", [Qwen35, Qwen4])
def test_other_key_widths_run_without_graphs(kind, caplog):
    bb = _model(kind, 64)
    with caplog.at_level(logging.WARNING, logger="flide.graphs"):
        assert kind.request_graphs(bb) is None
        assert kind.request_graphs(bb) is None
    assert [r.getMessage() for r in caplog.records] == ["key heads of [64] channels: CUDA graphs need 128, running "
                                                        "without them"]


@pytest.mark.parametrize("kind", [Qwen35, Qwen4])
def test_128_channel_heads_take_the_graphs(kind):
    bb = _model(kind, 128)
    bb._graphs = sentinel = object()   # built already: request_graphs hands it back
    assert kind.request_graphs(bb) is sentinel

# SPDX-License-Identifier: Apache-2.0
