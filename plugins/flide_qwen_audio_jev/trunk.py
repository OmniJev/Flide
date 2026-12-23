"""The backbone of a Qwen-Audio-Jev checkpoint: Flide's Qwen3.5 decoder (Tiny) or Qwen3.5 MoE decoder (the full-size
checkpoint), read from the checkpoint's `language_model.` tensors, and the release's audio encoder and adaptor, which
fill each branch's clip rows (formats.base.Plan.branch_media) before the decoder runs. The decoder loads from a
directory linked once under FLIDE_CACHE whose config.json is the checkpoint's text_config, since its own
config.json names a model type transformers has no class for."""
from __future__ import annotations

import json
from pathlib import Path

import torch

from flide import settings
from flide.backbones.qwen35 import Qwen35

from .encoder import Audio

MODEL_TYPE = "qwen_audio_jev"


def text_view(model_dir: str, raw: dict) -> str:
    """A directory with the decoder's config.json and the checkpoint's weight files linked, made once."""
    src = Path(model_dir).resolve()
    arch = "Qwen3_5TextModel" if raw.get("variant") == "tiny" else "Qwen3_5MoeTextModel"
    cfg = dict(raw["text_config"], architectures=[arch])
    files = {f.name: f.resolve() for f in src.iterdir()
             if f.name.endswith(".safetensors") or f.name == "model.safetensors.index.json"}
    return str(settings.linked(MODEL_TYPE, files={**files, "config.json": json.dumps(cfg, indent=2)}))


class QwenAudioJevTrunk(Qwen35):
    """Qwen3.5 with the checkpoint's audio encoder: `embed_media` turns a request's clips into decoder rows."""

    model_types = (MODEL_TYPE,)
    branch_media = True
    session_states = False   # every plan carries its clips, so no saved state could resume one

    @classmethod
    def load(cls, model_dir: str, device: str = "cuda:0", dtype: str = "bfloat16", tp=None, **options):
        if tp is not None and tp[1] > 1:
            raise NotImplementedError("qwen_audio_jev: tensor parallel is not supported")
        raw = json.loads((Path(model_dir) / "config.json").read_text())
        if raw.get("variant") not in ("tiny", "base"):
            raise NotImplementedError(f"qwen_audio_jev: variant {raw.get('variant')!r}")
        options.pop("vision", None)
        weights = options.get("loader") != "none"   # "none": zeros from the config, as `flide kernels export` loads
        # Tiny keeps a Qwen3.5 text model under language_model., the full-size checkpoint a Qwen3.5 MoE causal model
        # without its output head, whose decoder is under language_model.model.
        prefix = "language_model." if raw["variant"] == "tiny" else "language_model.model."
        bb = super().load(text_view(model_dir, raw), device=device, dtype=dtype, vision=False,
                          weights_prefix=prefix if weights else None, **options)
        bb.audio = Audio.load(model_dir, raw, bb.device, weights=weights)
        bb.blank = not weights   # the decision heads are zeros too (QwenAudioJev.load_heads)
        if bb.cuda_graphs and bb.device.type == "cuda":
            bb.audio.capture_graphs()
        return bb

    def embed_media(self, values: list) -> torch.Tensor:
        """Each value's clips encoded once (the questions of one request share theirs), values one after another."""
        once = {id(v): v for v in values}
        done = dict(zip(once, self.audio.encode_many([v["speech"] for v in once.values()])))
        return torch.cat([done[id(v)] for v in values])

# SPDX-License-Identifier: Apache-2.0 AND MIT
