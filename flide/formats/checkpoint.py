"""Where a checkpoint is and what its config says: shared by the engines of every device."""
from __future__ import annotations

import json
import os
from pathlib import Path

import transformers

from .. import lora


def resolve_model(name: str) -> str:
    """A local directory, or a Hub repository id downloaded (or found in the cache) as a snapshot, without the GGUF and
    ONNX exports some repositories carry beside (or in place of) the safetensors, which flide never reads; a LoRA
    adapter becomes the directory it runs from, its base checkpoint with the adapter (lora.view)."""
    if Path(name).is_dir():
        d = name
    elif name.startswith(("/", ".", "~")):   # a path, never a Hub id; in a container only mounted folders are there
        raise FileNotFoundError(f"{name}: no such folder (in a container, a folder of the host is there only when "
                                "mounted)")
    else:
        from huggingface_hub import snapshot_download

        d = snapshot_download(name, ignore_patterns=["*.gguf", "*.onnx", "*.onnx_data", "*.onnx.data"])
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

# SPDX-License-Identifier: Apache-2.0
