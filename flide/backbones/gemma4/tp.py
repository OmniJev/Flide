"""Tensor parallelism for the dense Gemma 4 decoder: each rank reads its part of the decoder projections only.

A rank keeps its share of the query heads and the key and value heads they read (a layer with fewer key and value heads
than ranks keeps the one its queries read on every rank that needs it), the matching input columns of the output
projection, and its share of the MLP's columns (gate and up rows, down columns). Everything else (embeddings, norms,
the per-layer inputs, the vision tower, the head) is whole on every rank. Layers differ in head size, key and value
heads and MLP width, so the parts come from each layer's own modules."""
from __future__ import annotations

import re

import torch

from ..load import build, load_into, part
from ..parallel import split

_TARGET = re.compile(r"^model\.(language_model\.)?layers\.(\d+)\.(self_attn\.(q_proj|k_proj|v_proj|o_proj)|"
                     r"mlp\.(gate_proj|up_proj|down_proj))\.weight$")


def target(name: str) -> bool:
    return _TARGET.match(name) is not None


def cuts(layers, rank: int, size: int) -> list[dict]:
    """Per decoder layer, {tensor path in the layer: (dimension, the part this rank keeps)}."""
    out = []
    for layer in layers:
        a, mlp = layer.self_attn, layer.mlp
        hd = a.head_dim
        nh = a.q_proj.weight.shape[0] // hd
        q = split(nh, rank, size)
        rows = slice(q.start * hd, q.stop * hd)
        c = {"self_attn.q_proj.weight": (0, rows), "self_attn.o_proj.weight": (1, rows)}
        if getattr(a, "k_proj", None) is not None:
            nkv = a.k_proj.weight.shape[0] // hd
            if nh % nkv:
                raise ValueError(f"gemma4: {nh} query heads over {nkv} key and value heads")
            g = nh // nkv
            # the rank's query heads must read its key and value heads as attention groups them, in equal runs
            lq, nk = q.stop - q.start, (q.stop - 1) // g + 1 - q.start // g
            if lq % nk or any(h // g - q.start // g != (h - q.start) // (lq // nk) for h in range(q.start, q.stop)):
                raise ValueError(f"gemma4: {nh} query heads over {nkv} key and value heads do not split over {size} "
                                 f"GPUs without cutting a group")
            kv = slice(q.start // g * hd, ((q.stop - 1) // g + 1) * hd)   # the key and value heads its queries read
            c["self_attn.k_proj.weight"] = (0, kv)
            if getattr(a, "v_proj", None) is not None:
                c["self_attn.v_proj.weight"] = (0, kv)
        inter = split(mlp.gate_proj.weight.shape[0], rank, size)
        c.update({"mlp.gate_proj.weight": (0, inter), "mlp.up_proj.weight": (0, inter),
                  "mlp.down_proj.weight": (1, inter)})
        out.append(c)
    return out


def read_shard(arch, cfg, model_dir: str, device: str, dtype: str, tp: tuple[int, int], key_map, merge_lora: bool):
    """The model holding only this rank's part of the decoder projections, each part read from the checkpoint alone."""
    dev = torch.device(device)
    model = build(arch, cfg, dev, getattr(torch, dtype), lean=target)
    inner = model.model
    layers = list(getattr(inner, "language_model", inner).layers)
    parts = cuts(layers, *tp)
    where = re.compile(r"layers\.(\d+)\.(.+)$")

    def cut(name):
        m = where.search(name)
        return (*parts[int(m.group(1))][m.group(2)], False)

    held = {}
    load_into(model, model_dir, device, key_map=key_map, lean=target, cut=cut, held=held, merge=merge_lora)
    for name, tensor in held.items():
        module_name, field = name.rsplit(".", 1)
        module = model.get_submodule(module_name)
        setattr(module, field, torch.nn.Parameter(tensor, requires_grad=False))
        module.out_features, module.in_features = tensor.shape
        lr = getattr(module, "lora", None)
        if lr is not None:   # a LoRA keeps its B's rows where the weight keeps rows, its A's columns for columns
            m = where.search(name)
            dim, idx = parts[int(m.group(1))][m.group(2)]
            a, b = lr
            module.lora = (a, part(b, idx)) if dim == 0 else (part(a, idx, dim=1), b)
    missing = [n for n, p in model.named_parameters() if p.is_meta]
    if missing:
        raise ValueError(f"gemma4 tensor parallel: {len(missing)} decoder tensors not in the checkpoint, "
                         f"{missing[0]} first")
    return model

# SPDX-License-Identifier: Apache-2.0
