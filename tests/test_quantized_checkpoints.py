"""Checkpoints stored in a quantization the loader does not read (NVFP4, NF4, MLX, GPTQ, AWQ, torchao int8) are refused at
load with what they are; 16-bit and float8 checkpoints (quant_method fp8, compressed-tensors float-quantized) load.
The configs are the shapes these releases ship. CPU only.

    python tests/test_quantized_checkpoints.py
"""
from __future__ import annotations

import sys
from types import SimpleNamespace

from flide.runtime.engine import FileConfig, refuse_quantization


def ct(fmt, bits):
    return {"quant_method": "compressed-tensors", "format": fmt,
            "config_groups": {"group_0": {"targets": ["Linear"], "weights": {"num_bits": bits, "type": "float"}}}}


def refused(cfg) -> str | None:
    try:
        refuse_quantization(cfg, "model")
    except ValueError as exc:
        return str(exc)
    return None


def main() -> int:
    cases = [
        ("16-bit", SimpleNamespace(), None),
        ("fp8 blocks", SimpleNamespace(quantization_config={"quant_method": "fp8", "weight_block_size": [128, 128]}), None),
        ("compressed-tensors float8", SimpleNamespace(quantization_config=ct("float-quantized", 8)), None),
        ("compressed-tensors float4", SimpleNamespace(quantization_config=ct("float-quantized", 4)), "float-quantized"),
        ("compressed-tensors NVFP4", SimpleNamespace(quantization_config=ct("nvfp4-pack-quantized", 4)), "nvfp4"),
        ("compressed-tensors AWQ", SimpleNamespace(quantization_config=ct("pack-quantized", 4)), "pack-quantized"),
        ("modelopt NVFP4", SimpleNamespace(quantization_config={"quant_method": "modelopt", "quant_algo": "NVFP4"}),
         "modelopt"),
        ("bitsandbytes NF4", SimpleNamespace(quantization_config={"quant_method": "bitsandbytes", "_load_in_4bit": True}),
         "bitsandbytes"),
        ("gptq", SimpleNamespace(quantization_config={"quant_method": "gptq", "bits": 4, "group_size": 128}), "gptq"),
        ("torchao", SimpleNamespace(quantization_config={"quant_method": "torchao"}), "torchao"),
        ("MLX", SimpleNamespace(quantization_config={"group_size": 64, "bits": 4, "mode": "affine"}), "MLX 4-bit"),
        ("text config inside", SimpleNamespace(get_text_config=lambda: SimpleNamespace(
            quantization_config={"quant_method": "bitsandbytes"})), "bitsandbytes"),
        ("file config", FileConfig({"quantization_config": {"quant_method": "torchao"}}), "torchao"),
        ("file config, float8", FileConfig({"quantization_config": ct("float-quantized", 8)}), None),
    ]
    ok = True
    for name, cfg, want in cases:
        got = refused(cfg)
        good = got is None if want is None else got is not None and want in got
        ok &= good
        print(f"{'PASS' if good else 'FAIL'} {name}: {got or 'loads'}")
    print("ALL PASS" if ok else "FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())

# SPDX-License-Identifier: Apache-2.0
