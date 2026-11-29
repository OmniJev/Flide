"""The weights of a vLLM process's model, shared with Flide on the same GPU by CUDA IPC, as its keys and values are
(vllm_kv.py): one copy of the weights on the card, read by both processes.

The connector (vllm_connector.py) exports every parameter's handle to weights.pt next to kv.pt once the model is
loaded, from the model runner that registers the caches. Flide opens them as tensors over vLLM's memory and reads them
only (backbones/load.share_into builds its model over them): vLLM never writes them while it serves (no LoRA swaps,
no sleep mode), and they stay valid while the vLLM process lives."""
from __future__ import annotations

import inspect
import logging
import os
import pickle
from pathlib import Path

import torch

log = logging.getLogger("flide.vllm_weights")
FILE = "weights.pt"


def find_model():
    """The model of the vLLM model runner up the call stack (the one registering the KV caches), or None."""
    frame = inspect.currentframe()
    while frame is not None:
        obj = frame.f_locals.get("self")
        model = obj.get_model() if hasattr(obj, "get_model") and callable(obj.get_model) else getattr(obj, "model", None)
        if isinstance(model, torch.nn.Module) and next(model.parameters(), None) is not None:
            return model
        frame = frame.f_back
    return None


def export(model, path: Path) -> int:
    """Every parameter of `model` (tied ones under each name) by its CUDA IPC handle to `path`; returns the bytes the
    handles cover once."""
    from torch.multiprocessing.reductions import reduce_tensor

    tensors, seen, nbytes = {}, set(), 0
    for name, p in model.named_parameters(remove_duplicate=False):
        t = p.data
        if t.device.type != "cuda":
            continue
        tensors[name] = reduce_tensor(t)
        key = (t.untyped_storage().data_ptr(), t.storage_offset())
        if key not in seen:
            seen.add(key)
            nbytes += t.numel() * t.element_size()
    info = {"tensors": tensors, "architecture": type(model).__name__, "pid": os.getpid(), "nbytes": nbytes}
    tmp = path.with_suffix(".tmp")
    with tmp.open("wb") as f:
        pickle.dump(info, f)
    tmp.replace(path)
    return nbytes


def open_weights(dir: str | Path) -> tuple[dict[str, torch.Tensor], dict]:
    """The tensors weights.pt names, over the vLLM process's memory, and what else it says (the model's architecture,
    the process, the bytes); FileNotFoundError without one, RuntimeError when its process has ended."""
    path = Path(dir) / FILE
    with path.open("rb") as f:
        info = pickle.load(f)
    try:
        os.kill(info["pid"], 0)
    except ProcessLookupError:
        raise RuntimeError(f"{path}: the vLLM process {info['pid']} that exported these weights has ended") from None
    except PermissionError:
        pass
    out = {name: rebuild(*args) for name, (rebuild, args) in info["tensors"].items()}
    return out, {k: v for k, v in info.items() if k != "tensors"}

# SPDX-License-Identifier: Apache-2.0
