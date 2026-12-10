"""flide on Apple silicon: an engine in MLX on the Mac's GPU (Metal).

The device is chosen once: an Engine on device "mlx" (the default on a Mac, runtime/env.py) is this package's
Engine, from runtime/engine.py's constructor. Families, plans, heads and the server are the same as on a GPU; this
package holds its own backbones (backbones/qwen35.py: Qwen3.5 dense text models; backbones/lfm2.py and lfm3.py: LFM2
and LFM3 text decoders) and kernel (kernels/gdn.py), as the GPU engine keeps them in backbones/ and kernels/, and
reads no CUDA graphs, session cache or LoRA yet. Each module uses only those before it: kernels/gdn, stream (what the
decoders share), backbones/qwen35, lfm2, lfm3, engine. A request's state runs once and its questions end to end in
one stream after it, as on a GPU."""
from __future__ import annotations

import platform
import sys


def default_dtype(quantize: str | None = None) -> str:
    """The dtype a model runs in on a Mac when none is named: bfloat16, but float16 for 8-bit weights, where bfloat16
    activations drift further from a float32 referee (Qwen3.5-0.8B, 157 questions: two clear flips and a mean gap of
    0.022 in bfloat16, one and 0.015 in float16, mlx-lm's 8-bit model one and 0.024)."""
    return "float16" if quantize == "int8" else "bfloat16"


def check() -> None:
    """Refuse a system the MLX engine does not run on, before a model is downloaded or read: one line to act on."""
    if sys.platform == "darwin" and platform.machine() != "arm64":
        raise RuntimeError("flide runs on Macs with Apple silicon (M1 or later); this Mac has an Intel processor.")
    try:
        import mlx.core as mx
    except ImportError:
        raise RuntimeError("device mlx needs MLX: pip install 'mlx>=0.32' (it installs with flide on a Mac with "
                           "Apple silicon and macOS 14 or later)") from None
    if sys.platform == "darwin" and not mx.metal.is_available():
        raise RuntimeError("MLX sees no Metal GPU on this Mac (macOS 14 or later is needed)")

# SPDX-License-Identifier: Apache-2.0
