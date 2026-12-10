"""When the direct read of a checkpoint fails, the backbones read it with transformers' from_pretrained, which gives a
weight the checkpoint lacks a fresh initialization and only logs it. A checkpoint transformers does not read whole (a
weight missing, a shape it does not take, weights it keeps quantized) is refused, with the direct read's reason (an MLX
conversion's is that it is one); one it reads whole runs as before. A tiny LFM2 written here, on the CPU.

    python tests/test_transformers_fallback.py
"""
from __future__ import annotations

import shutil
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import torch
import transformers
from safetensors.torch import load_file, save_file

from flide.backbones.lfm2 import Lfm2
from flide.backbones.load import read_whole


def main() -> int:
    root = Path(tempfile.mkdtemp())
    cfg = transformers.Lfm2Config(vocab_size=512, hidden_size=64, intermediate_size=128, num_hidden_layers=2,
                                  num_attention_heads=4, num_key_value_heads=2,
                                  layer_types=["conv", "full_attention"], max_position_embeddings=256)
    torch.manual_seed(0)
    ref = transformers.Lfm2ForCausalLM(cfg).eval()
    good = root / "good"
    ref.save_pretrained(good)
    tensors = load_file(good / "model.safetensors")
    x = torch.tensor([[1, 5, 9, 33, 7]])
    with torch.no_grad():
        want = ref(x).logits

    def variant(name, change, metadata=None):
        d = root / name
        shutil.copytree(good, d)
        t = dict(tensors)
        change(t)
        save_file(t, d / "model.safetensors", metadata=metadata or {"format": "pt"})
        return str(d)

    w1 = next(k for k in tensors if k.endswith("feed_forward.w1.weight"))
    conv = next(k for k in tensors if k.endswith("conv.conv.weight"))
    cases = [
        ("whole, direct", str(good), "direct", None),
        ("whole, transformers", str(good), "hf", None),
        ("a weight missing", variant("missing", lambda t: t.pop(w1)), "direct", "at their initialization"),
        ("an MLX convolution", variant("mlx", lambda t: t.__setitem__(conv, t[conv].transpose(1, 2).contiguous()),
                                       {"format": "mlx"}), "direct", "format mlx"),
    ]
    ok = True
    for name, d, loader, want_refusal in cases:
        try:
            bb = Lfm2.load(d, device="cpu", dtype="float32", loader=loader)
            with torch.no_grad():
                diff = float((bb.model(x).logits - want).abs().max())
            got, good_case = f"runs, logits off by {diff:.2g}", want_refusal is None and diff == 0
        except ValueError as exc:
            got, good_case = f"refused: {exc}", want_refusal is not None and want_refusal in str(exc)
        ok &= good_case
        print(f"{'PASS' if good_case else 'FAIL'} {name}: {got[:240]}")

    quantized = torch.nn.Linear(4, 4)
    quantized.weight = torch.nn.Parameter(torch.zeros(4, 4, dtype=torch.float8_e4m3fn), requires_grad=False)
    arch = SimpleNamespace(from_pretrained=lambda *a, **k: (quantized, {"missing_keys": set(), "mismatched_keys": set()}))
    try:
        read_whole(arch, "model", ValueError("w is stored in float8; load this checkpoint with FP8 (--quantize fp8)"))
        got, good_case = "runs", False
    except ValueError as exc:
        got, good_case = f"refused: {exc}", "--quantize fp8" in str(exc) and "float8_e4m3fn" in str(exc)
    ok &= good_case
    print(f"{'PASS' if good_case else 'FAIL'} kept quantized: {got[:240]}")
    shutil.rmtree(root, ignore_errors=True)
    print("ALL PASS" if ok else "FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())

# SPDX-License-Identifier: Apache-2.0
