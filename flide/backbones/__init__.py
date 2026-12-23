"""Backbones by HuggingFace `model_type`. A backbone owns the weights and the packed forward; it reads
hidden states where the runtime asks and knows nothing of prompts or heads.

Built in: qwen2, qwen3 and qwen3_5 (dense and MoE), qwen4 (dense and MoE), gemma4, lfm2, lfm3, ministral3. Other packages add backbones through the `flide.backbones` entry point group
(value: the Backbone subclass), or with `register`.
"""
from __future__ import annotations

import importlib
import logging
from importlib.metadata import entry_points

from .base import Backbone

log = logging.getLogger("flide.backbones")

GROUP = "flide.backbones"
_BACKBONES: dict[str, type[Backbone]] = {}
_BUILTIN = {"qwen2": "flide.backbones.qwen2:Qwen2",
            "qwen3": "flide.backbones.qwen3:Qwen3",
            "qwen3_moe": "flide.backbones.qwen3.moe:Qwen3Moe",
            "qwen3_omni_moe": "flide.backbones.qwen3.omni:Qwen3OmniMoe",
            "qwen3_5": "flide.backbones.qwen35:Qwen35", "qwen3_5_text": "flide.backbones.qwen35:Qwen35",
            "qwen3_5_moe": "flide.backbones.qwen35:Qwen35", "qwen3_5_moe_text": "flide.backbones.qwen35:Qwen35",
            "qwen4": "flide.backbones.qwen4:Qwen4", "qwen4_text": "flide.backbones.qwen4:Qwen4",
            "qwen4_moe": "flide.backbones.qwen4:Qwen4", "qwen4_moe_text": "flide.backbones.qwen4:Qwen4",
            "gemma4": "flide.backbones.gemma4:Gemma4", "gemma4_text": "flide.backbones.gemma4:Gemma4",
            "gemma4_unified": "flide.backbones.gemma4:Gemma4",
            "gemma4_unified_text": "flide.backbones.gemma4:Gemma4",
            "lfm2": "flide.backbones.lfm2:Lfm2", "lfm2_vl": "flide.backbones.lfm2:Lfm2",
            "lfm3": "flide.backbones.lfm3:Lfm3", "lfm3_vl": "flide.backbones.lfm3:Lfm3",
            "lfm3_omni": "flide.backbones.lfm3:Lfm3",
            "ministral3": "flide.backbones.ministral3:Ministral3"}
_loaded = False


def register(cls: type[Backbone]) -> type[Backbone]:
    for t in cls.model_types:
        _BACKBONES[t] = cls
    return cls


def _import(value: str):
    mod, _, attr = value.partition(":")
    return getattr(importlib.import_module(mod), attr)


def _load_one(ep) -> None:
    try:
        register(ep.load())
    except Exception as exc:
        log.warning("backbone plugin %s (%s) failed to load: %s: %s", ep.name, ep.value, type(exc).__name__, exc)


def _load() -> None:
    """Every plugin, once: for a model type no plugin names its entry point after."""
    global _loaded
    if _loaded:
        return
    _loaded = True
    for ep in entry_points(group=GROUP):
        _load_one(ep)


def get(model_type: str) -> type[Backbone]:
    """The backbone of `model_type`: the plugin whose entry point bears that name, loaded alone (a plugin names its
    entry point after the model type it serves, so looking up one loads no other), else the built-in one, else any
    plugin's."""
    if model_type in _BACKBONES:
        return _BACKBONES[model_type]
    for ep in entry_points(group=GROUP):
        if ep.name == model_type:
            _load_one(ep)
    if model_type in _BACKBONES:
        return _BACKBONES[model_type]
    if model_type in _BUILTIN:
        return register(_import(_BUILTIN[model_type]))
    _load()
    if model_type in _BACKBONES:
        return _BACKBONES[model_type]
    known = sorted(set(_BACKBONES) | set(_BUILTIN))
    raise ValueError(f"no backbone for model_type {model_type!r}; known: {', '.join(known)}")


__all__ = ["Backbone", "get", "register"]

# SPDX-License-Identifier: Apache-2.0
