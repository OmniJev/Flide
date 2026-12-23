"""Where a checkpoint is, which files hold its weights and what its config says: shared by the engines of every device."""
from __future__ import annotations

import contextlib
import functools
import json
import logging
import os
import re
from pathlib import Path

import torch
import transformers
from safetensors import safe_open
from safetensors.torch import save_file

from .. import lora, settings

log = logging.getLogger("flide.formats")


def checkpoint_files(model_dir: str) -> list[Path]:
    """The safetensors files of a checkpoint's weights: those its index names, else all there are, at least one."""
    d = Path(model_dir)
    index = d / "model.safetensors.index.json"
    if index.is_file():
        files = sorted(set(json.loads(index.read_text())["weight_map"].values()))
        return [d / f for f in files]
    single = d / "model.safetensors"
    if single.is_file():
        return [single]
    found = sorted(d.glob("*.safetensors"))
    if not found:
        raise FileNotFoundError(f"no safetensors weights in {model_dir}")
    return found


def resolve_model(name: str, revision: str | None = None) -> str:
    """A local directory, or a Hub repository id downloaded (or found in the cache) as a snapshot, of `revision` when a
    family names one, without the GGUF and ONNX exports some repositories carry beside (or in place of) the safetensors,
    which flide never reads; a LoRA adapter becomes the directory it runs from, its base checkpoint with the adapter
    (lora.view)."""
    if Path(name).is_dir():
        d = name
    elif name.startswith(("/", ".", "~")):   # a path, never a Hub id; in a container only mounted folders are there
        raise FileNotFoundError(f"{name}: no such folder (in a container, a folder of the host is there only when "
                                "mounted)")
    else:
        from huggingface_hub import snapshot_download

        get = functools.partial(snapshot_download, name, revision=revision,
                                ignore_patterns=["*.gguf", "*.onnx", "*.onnx_data", "*.onnx.data"])
        try:
            d = get()
        except Exception:
            # the files of a commit named outright are listed on the Hub first, even when the cache holds them all (a cache
            # copied from another machine): without the Hub, what is there, unless a download broke off before its weights
            d = None
            if revision is not None:
                with contextlib.suppress(Exception):
                    held = get(local_files_only=True)
                    d = held if all(f.is_file() for f in checkpoint_files(held)) else None
            if d is None:
                raise
    return lora.view(d, resolve_model) if lora.is_adapter(d) else d


class FileConfig:
    """A config.json transformers has no class for (a model that ships its code, LFM3), its fields as attributes."""

    def __init__(self, d: dict):
        self.__dict__.update({k: FileConfig(v) if k.endswith("_config") and isinstance(v, dict) else v
                              for k, v in d.items()})

    def get_text_config(self):
        return getattr(self, "text_config", self)


def model_config(model_dir: str):
    f = Path(model_dir) / "config.json"
    if f.is_symlink() and not f.exists():
        raise FileNotFoundError(f"{model_dir}: config.json links to {os.readlink(f)}, which is not there. A folder of the "
                                "Hugging Face cache links its files into the cache: in a container, mount the whole "
                                "cache and name the model by its repository, or copy the folder with its files (cp -rL)")
    if not f.is_file():
        raise FileNotFoundError(f"{model_dir}: no config.json, so not a checkpoint flide reads (a GGUF or other "
                                "export, or a repository of other files)")
    try:
        # trust_remote_code=False refuses a checkpoint's own code at once instead of asking on the terminal
        return transformers.AutoConfig.from_pretrained(model_dir, local_files_only=True, trust_remote_code=False)
    except ValueError:   # a model type of its own code (trust_remote_code), which flide does not run
        return FileConfig(json.loads((Path(model_dir) / "config.json").read_text()))


def load_tokenizer(model_dir: str):
    """The checkpoint's tokenizer. One whose own tokenizer is code it ships (`auto_map` in tokenizer_config.json, which
    needs trust_remote_code) and that ships a plain tokenizer with a chat template in `tokenizer-compat/` beside it
    reads that one: the same text and, for text without control-token strings, the same ids."""
    d = Path(model_dir)
    compat = d / "tokenizer-compat"
    if compat.is_dir():
        try:
            own_code = "auto_map" in json.loads((d / "tokenizer_config.json").read_text())
        except (OSError, ValueError):
            own_code = False
        if own_code:
            return transformers.AutoTokenizer.from_pretrained(str(compat), local_files_only=True)
    return transformers.AutoTokenizer.from_pretrained(model_dir, local_files_only=True)


def value_copies(src: Path, peft: Path) -> set[str]:
    """The adapter's v_proj LoRA tensors on the layers that read their keys as values (attention_k_eq_v, the
    full-attention layers), each equal to its layer's k_proj LoRA, or a ValueError."""
    cfg = json.loads((src / "config.json").read_text())
    text = cfg.get("text_config") or cfg
    if not text.get("attention_k_eq_v"):
        return set()

    full = {i for i, t in enumerate(text.get("layer_types") or []) if t == "full_attention"}
    copies = set()
    with safe_open(str(peft / lora.WEIGHTS), framework="pt") as h:
        keys = set(h.keys())
        for k in sorted(keys):
            m = re.search(r"\.layers\.(\d+)\.self_attn\.v_proj\.lora_[AB]\.weight$", k)
            if m and int(m[1]) in full:
                kk = k.replace(".v_proj.", ".k_proj.")
                if kk not in keys or not torch.equal(h.get_tensor(k), h.get_tensor(kk)):
                    raise ValueError(f"{peft}: {k} is not its layer's k_proj LoRA, and that layer reads its keys as "
                                     "values")
                copies.add(k)
    return copies


def without_copies(src: Path, peft: Path, copies: set[str]) -> str:
    """The folder `src` with `peft` as its LoRA adapter (lora/), less the tensors `copies` (value_copies), linked once. The
    links go by `src`, whose path tells the commit in the Hub's cache: the weights written here are that one's."""
    weights = f"{lora.SUB}/{lora.WEIGHTS}"
    files = {f.name: f for f in src.iterdir() if f.name != lora.SUB and not f.name.startswith(".")}
    files.update({f"{lora.SUB}/{n}": peft / n for n in (lora.CONFIG, lora.WEIGHTS)})

    def rest(folder: Path) -> None:
        with safe_open(str(peft / lora.WEIGHTS), framework="pt") as h:
            save_file({k: h.get_tensor(k) for k in h.keys() if k not in copies}, str(folder / weights), metadata=h.metadata())
        log.info("%s: %d v_proj LoRA tensors of key-as-value layers left out (copies of k_proj's)", src.name, len(copies))

    if copies:
        del files[weights]
    return str(settings.linked(lora.SUB, lora._hub_name(src), files=files, also=rest if copies else None))

# SPDX-License-Identifier: Apache-2.0
