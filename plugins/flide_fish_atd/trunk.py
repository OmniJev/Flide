"""The backbone of fishaudio/realtime1-mini-atd: Flide's Qwen3.5 decoder on the checkpoint's text_config, read from its
`model.language_model.` tensors, the output head tied to the token embeddings (the checkpoint holds no lm_head), and the
release's audio encoder (encoder.py), which fills each chunk's four audio rows (formats.base.Plan.branch_media) before
the decoder runs. The decoder loads from a directory linked once under FLIDE_CACHE whose config.json is the
text_config as a Qwen3.5 text model, since the checkpoint's own names model types transformers has no class for. The
release's text model (modeling_fish_atd.FishAtdTextModel) is transformers' Qwen3.5 when its text_config takes the
values `QWEN35` lists (1-D rotary positions are Qwen3.5's M-RoPE with the three equal); another value is refused."""
from __future__ import annotations

import json
from pathlib import Path

import torch

from flide import lora, settings
from flide.backbones.qwen35 import Qwen35

from .encoder import AudioEncoder

MODEL_TYPE = "fish_atd"
PREFIX = "model.language_model."
# text_config fields the release reads and transformers' Qwen3.5 has fixed, at the values that make the two one model
QWEN35 = {"attn_output_gate": True, "use_qk_norm": True, "layernorm_zero_centered_gamma": True,
          "rotary_interleaved": False, "attention_bias": False, "hidden_act": "silu", "tie_word_embeddings": True}


def check_text(tc: dict) -> None:
    """Refuses a text_config Flide's Qwen3.5 would read otherwise than the release runs it."""
    for key, value in QWEN35.items():
        if tc.get(key, value) != value:
            raise NotImplementedError(f"fish_atd: text_config {key} {tc[key]!r}; Flide's Qwen3.5 runs {value!r}")
    if any(t != "dense" for t in tc.get("mlp_layer_types") or ()):
        raise NotImplementedError(f"fish_atd: text_config mlp_layer_types {tc['mlp_layer_types']}; dense only")
    rope = tc.get("rope_parameters") or {}
    if rope.get("rope_type", "default") != "default":
        raise NotImplementedError(f"fish_atd: rope_type {rope['rope_type']!r}; default only")


def text_view(model_dir: str, raw: dict) -> str:
    """A directory with the decoder's config.json and the checkpoint's weight files linked, made once."""
    src = Path(model_dir).resolve()
    cfg = dict(raw["text_config"], model_type="qwen3_5_text", architectures=["Qwen3_5TextModel"])
    files = {f.name: f.resolve() for f in src.iterdir()
             if f.name.endswith(".safetensors") or f.name == "model.safetensors.index.json"}
    return str(settings.linked(MODEL_TYPE, files={**files, "config.json": json.dumps(cfg, indent=2)}))


class FishAtdTrunk(Qwen35):
    """Qwen3.5 with the checkpoint's audio encoder: `embed_media` turns each chunk's mel window into its four rows."""

    model_types = (MODEL_TYPE,)
    branch_media = True
    session_states = False   # every part carries its windows, so no saved state could resume one

    @classmethod
    def load(cls, model_dir: str, device: str = "cuda:0", dtype: str = "bfloat16", tp=None, **options):
        if tp is not None and tp[1] > 1:
            raise NotImplementedError("fish_atd: tensor parallel is not supported")
        raw = json.loads((Path(model_dir) / "config.json").read_text())
        check_text(raw["text_config"])
        if raw["audio_encoder_config"]["output_dim"] != raw["text_config"]["hidden_size"]:
            raise ValueError("fish_atd: audio_encoder_config output_dim is not the decoder's hidden_size")
        options.pop("vision", None)
        weights = options.get("loader") != "none"   # "none": zeros from the config, as `flide kernels export` loads
        bb = super().load(text_view(model_dir, raw), device=device, dtype=dtype, vision=False,
                          weights_prefix=PREFIX if weights else None, **options)
        bb.audio = AudioEncoder.load(model_dir, raw, bb.device, bb.dtype, weights=weights)
        bb.blank = not weights
        if bb.cuda_graphs and bb.device.type == "cuda":
            bb.audio.capture_graphs()
        return bb

    def output_head(self):
        """The token embeddings, which the checkpoint ties its output head to."""
        return lora.output_head(self.lm.embed_tokens)

    def embed_media(self, values: list) -> torch.Tensor:
        """Every value's windows ({"mel": [windows, 128, 300]}) encoded in one call, values one after another: the
        round's windows go through the encoder's fixed groups together (AudioEncoder.encode)."""
        mels = [v["mel"] for v in values]
        return self.audio.encode(mels[0] if len(mels) == 1 else torch.cat([m.to(self.device) for m in mels]))

# SPDX-License-Identifier: Apache-2.0
