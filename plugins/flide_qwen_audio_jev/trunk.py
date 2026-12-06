"""The backbone of a Qwen-Audio-Jev checkpoint: Flide's Qwen3.5 decoder (Tiny) or Qwen3.5 MoE decoder (the full-size
checkpoint), read from the checkpoint's `language_model.` tensors, and the release's audio encoder and adaptor, which
fill each branch's clip rows (formats.base.Plan.branch_media) before the decoder runs. The decoder loads from a
directory linked once under FLIDE_CACHE whose config.json is the checkpoint's text_config, since its own
config.json names a model type transformers has no class for."""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import threading
import uuid
from pathlib import Path

import torch

from flide import backbones
from flide.backbones.qwen35 import Qwen35

from .encoder import Audio

MODEL_TYPE = "qwen_audio_jev"


def text_view(model_dir: str, raw: dict) -> str:
    """A directory with the decoder's config.json and the checkpoint's weight files linked, made once per checkpoint
    path and text_config. It is built under a name of this process's own and renamed into place, so processes that
    start together (flide run --gpus N) never write into one directory."""
    src = Path(model_dir).resolve()
    arch = "Qwen3_5TextModel" if raw.get("variant") == "tiny" else "Qwen3_5MoeTextModel"
    cfg = dict(raw["text_config"], architectures=[arch])
    text = json.dumps(cfg, indent=2)
    key = hashlib.sha256(f"{src}\n{text}".encode()).hexdigest()[:16]
    out = Path(os.environ.get("FLIDE_CACHE", Path.home() / ".cache" / "flide")) / MODEL_TYPE / key
    if (out / ".done").is_file():
        return str(out)
    tmp = out.with_name(f"{key}.{os.getpid()}.{threading.get_ident()}.{uuid.uuid4().hex[:8]}.tmp")
    tmp.mkdir(parents=True)
    try:
        for f in src.iterdir():
            if f.name.endswith(".safetensors") or f.name == "model.safetensors.index.json":
                (tmp / f.name).symlink_to(f.resolve())
        (tmp / "config.json").write_text(text)
        (tmp / ".done").write_text(f"{src}\n")
        for _ in range(3):
            try:
                tmp.rename(out)   # atomic; fails when `out` exists, then only a finished view is used
                return str(out)
            except OSError:
                if (out / ".done").is_file():
                    return str(out)
                # a view without .done: left by a process that stopped before the rename (views are renamed whole,
                # so this is a directory from before), moved aside before it goes
                stale = out.with_name(f"{key}.{uuid.uuid4().hex[:8]}.stale")
                try:
                    out.rename(stale)
                except OSError:
                    continue
                shutil.rmtree(stale, ignore_errors=True)
        raise OSError(f"cannot place the text view at {out}")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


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
        done = {}
        out = []
        for v in values:
            if id(v) not in done:
                done[id(v)] = self.audio.encode(v["speech"])
            out.append(done[id(v)])
        return torch.cat(out)


backbones.register(QwenAudioJevTrunk)

# SPDX-License-Identifier: Apache-2.0 AND MIT
