"""Gemma 4 checkpoints stored in float8, without a GPU (Triton's interpreter on the CPU): a compressed-tensors float8
checkpoint is read as stored without --quantize; the float8 kinds the loader does not read for Gemma 4 (a mixture of
experts, block scales) and --quantize int8 are refused before a weight is read; the quantization is checked on every
device; an adapter that would merge into a float8 tensor is refused with that cause.

    python tests/test_gemma4_float8.py
"""
import json
import os
import sys
import tempfile
from pathlib import Path

import torch

os.environ.setdefault("TRITON_INTERPRET", "1")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from safetensors.torch import load_file, save_file  # noqa: E402

from flide.backbones.gemma4 import Gemma4  # noqa: E402
from flide.kernels.fp8 import Fp8Weight  # noqa: E402

FP8 = torch.float8_e4m3fn
PROJ = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
CT = {"quant_method": "compressed-tensors", "format": "float-quantized", "ignore": ["lm_head"],
      "config_groups": {"group_0": {"targets": ["Linear"],
                                    "weights": {"num_bits": 8, "type": "float", "strategy": "channel"}}}}
fails = 0


def check(name, ok, detail=""):
    global fails
    fails += not ok
    print(f"{'PASS' if ok else 'FAIL'} {name}{'' if ok else f' ({detail})'}")


def config(moe=False):
    from transformers.models.gemma4.configuration_gemma4 import Gemma4TextConfig

    extra = dict(enable_moe_block=True, num_experts=8, top_k_experts=2, moe_intermediate_size=64) if moe else {}
    return Gemma4TextConfig(
        vocab_size=512, hidden_size=128, intermediate_size=256, num_hidden_layers=3, num_attention_heads=2,
        num_key_value_heads=1, head_dim=64, global_head_dim=128, num_global_key_value_heads=1,
        layer_types=["sliding_attention", "sliding_attention", "full_attention"], sliding_window=16,
        final_logit_softcapping=30.0, tie_word_embeddings=True, torch_dtype="bfloat16", **extra)


def checkpoint(d, quantization=CT):
    """A small Gemma 4 text checkpoint whose decoder projections are float8 with one scale per row."""
    from transformers import Gemma4ForCausalLM

    torch.manual_seed(0)
    cfg = config()
    Gemma4ForCausalLM(cfg).to(torch.bfloat16).save_pretrained(d)
    path = Path(d) / "model.safetensors"
    tensors = load_file(str(path))
    for key in list(tensors):
        if ".layers." in key and key.endswith(".weight") and key.split(".")[-2] in PROJ:
            w = tensors[key].float()
            scale = w.abs().amax(1, keepdim=True).clamp(min=1e-12) / 448.0
            tensors[key] = (w / scale).to(FP8)
            tensors[key + "_scale"] = scale
    save_file(tensors, str(path), metadata={"format": "pt"})
    c = json.loads((Path(d) / "config.json").read_text())
    c["quantization_config"] = quantization
    (Path(d) / "config.json").write_text(json.dumps(c))
    return tensors


def refused(exc, **options):
    try:
        Gemma4.load(options.pop("d"), device="cpu", **options)
    except exc as e:
        return str(e)
    except Exception as e:   # noqa: BLE001
        return f"another error: {type(e).__name__}: {e}"
    return None


def main():
    with tempfile.TemporaryDirectory() as d:
        stored = checkpoint(d)
        try:
            down = Gemma4.load(d, device="cpu")._fused.w[0]["down"]
        except Exception as e:   # noqa: BLE001
            down = f"{type(e).__name__}: {e}"
        want = stored["model.layers.0.mlp.down_proj.weight"]
        check("a float8 checkpoint without --quantize: its projections are the stored float8 values",
              isinstance(down, Fp8Weight) and torch.equal(down.q.view(torch.uint8), want.view(torch.uint8)),
              str(down)[:300])
        why = refused(ValueError, d=d, quantize="int8")
        check("a float8 checkpoint with --quantize int8: refused", why is not None and "int8" in why, why)

        old = os.environ.pop("TRITON_INTERPRET", None)
        try:
            why = refused(RuntimeError, d=d)
        finally:
            if old is not None:
                os.environ["TRITON_INTERPRET"] = old
        check("float8 on the CPU without Triton's interpreter: refused when loading",
              why is not None and "FP8 needs float8 products" in why, why)

        lora = Path(d) / "lora"
        lora.mkdir()
        (lora / "adapter_config.json").write_text(json.dumps({"r": 2, "lora_alpha": 4}))
        save_file({"base_model.model.model.layers.0.mlp.down_proj.lora_A.weight": torch.randn(2, 256),
                   "base_model.model.model.layers.0.mlp.down_proj.lora_B.weight": torch.randn(128, 2)},
                  str(lora / "adapter_model.safetensors"))
        why = refused(ValueError, d=d, merge_lora=True)
        check("a LoRA merged into a float8 tensor: refused with that cause",
              why is not None and "stored in float8 and the adapter" in why, why)

    with tempfile.TemporaryDirectory() as d:
        checkpoint(d, {"quant_method": "fp8", "weight_block_size": [128, 128]})
        why = refused(NotImplementedError, d=d)
        check("float8 with block scales: refused before a weight is read", why is not None and "block" in why, why)

    with tempfile.TemporaryDirectory() as d:
        cfg = config(moe=True)
        cfg.quantization_config = CT
        cfg.save_pretrained(d)
        why = refused(NotImplementedError, d=d)
        check("a float8 mixture of experts: refused before a weight is read",
              why is not None and "mixture-of-experts" in why, why)

    print("ALL PASS" if not fails else f"{fails} FAILED")
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()

# SPDX-License-Identifier: Apache-2.0
