"""Packed forward for the qwen3_5 family (Qwen3.5 / Qwen3.8 decoders: Gated DeltaNet linear-attention
layers plus gated full-attention layers, 3 to 1).

The weights are the HuggingFace modules of a loaded `Qwen3_5ForCausalLM`. The two token mixers:

- Gated DeltaNet runs once per layer over the whole stream (kernels/gdn.py, as the flat graphs run it):
  every prefix, then every suffix starting from the final state of its own job's prefix, and the
  convolution of a suffix's first tokens reads its prefix's last inputs. A suffix therefore sees its
  prefix and nothing of the other suffixes, as in a forked cache.
- Full attention is one call of the Triton kernel (kernels/attention.py) over the whole stream, each
  query seeing its job's prefix and its own branch, keys not after the query.

Hidden states are gathered where the batch's reads point: after any layer (raw residual stream) or
after the last layer with the final norm. The forward stops after the highest layer a read needs.

The forward works on the HF weights with few, large kernels: projections that read the same input are
one matrix product (the HF weights become views into the merged matrix, so no memory is added), the
pointwise work between products runs in a few Triton kernels, the Gated DeltaNet kernels apply the
decay gate, the beta sigmoid and grouped value heads themselves, and the convolution output is never
concatenated and split again. The last layer runs at the read rows only.
"""
from __future__ import annotations


import logging
import re

import numpy as np
import torch
import torch.nn.functional as F
import transformers

from ... import lora
from ...formats.base import FINAL
from ..pack import PackedBatch
from ..base import Backbone, norm_eps, stamp_eps
from ...kernels import attention as attn_kernel, fp8, fp8_block, gdn, int8, int8 as i8
from ...kernels.fp8 import mm
from .ops import add_rms, ffn, final_norm, gated_rms, last_qkv, lerp, merge, qk_norm_rope, rms, rows_ranges, swiglu
from .ops import gate as gate_out
from ..parallel import split
from ..load import blank, build, holds_vision, load_into, part, read_whole
from .. import quant
from .vision import (VisionEmbeddingCache, extract_media_spans, media_span_digests, media_span_grids, mrope_positions,
                     patchify, pixels, resized, resolve_multimodal_resume)
from ..quant import Slot
from ...kernels.attention_tree import attention_tree
from ...kernels.gdn_tree import gdn_tree_forward


_FP8_RE = None


def _fp8_target(name: str) -> bool:
    """Decoder projections that go to float8: the MLP, the attention projections, Gated DeltaNet's input
    (but its small gate projections) and output projections."""
    global _FP8_RE
    if _FP8_RE is None:
        _FP8_RE = re.compile(r"(^|\.)layers\.\d+\.(mlp\.(gate_proj|up_proj|down_proj)|linear_attn\.(in_proj_qkv|"
                             r"in_proj_z|out_proj)|self_attn\.(q_proj|k_proj|v_proj|o_proj))\.weight$")
    return "visual" not in name and _FP8_RE.search(name) is not None


def _unquantized(quant_config: dict, key_map):
    """Whether a module (named as the model names it after `key_map`) is one a float8 checkpoint keeps in 16 bits: its
    `ignored_layers` (or `modules_to_not_convert`) entry names it, names a module it is inside, or is "re:" and a
    regular expression matching its name from the start, as vLLM and compressed-tensors read them."""
    rules = [(re.compile(a), b) for a, b in (key_map or [])]
    names, patterns = set(), []
    for name in quant_config.get("ignored_layers") or quant_config.get("modules_to_not_convert") or []:
        name = str(name)
        if name.startswith("re:"):
            patterns.append(re.compile(name[3:]))
            continue
        name += ".weight"
        for rx, rep in rules:
            name = rx.sub(rep, name)
        names.add(name[: -len(".weight")])

    def kept(module: str) -> bool:
        parts = module.split(".")
        return any(".".join(parts[:i]) in names for i in range(1, len(parts) + 1)) or \
            any(rx.match(module) for rx in patterns)
    return kept


_TP_RE = None


def _tp_target(name: str) -> bool:
    """Decoder tensors that tensor parallelism cuts (`_tp_cuts`): the MLP and attention projections, and Gated
    DeltaNet's projections, convolution and per-head decay."""
    global _TP_RE
    if _TP_RE is None:
        _TP_RE = re.compile(r"(^|\.)layers\.\d+\.(mlp\.(gate_proj|up_proj|down_proj)\.weight|linear_attn\.(in_proj_qkv|"
                            r"in_proj_z|in_proj_b|in_proj_a|out_proj|conv1d)\.weight|linear_attn\.(A_log|dt_bias)|"
                            r"self_attn\.(q_proj|k_proj|v_proj|o_proj)\.weight)$")
    return "visual" not in name and _TP_RE.search(name) is not None


def _tp_cuts(layers, layer_types, rank: int, size: int) -> list[dict]:
    """Per decoder layer, {tensor path in the layer: (dimension, the part this rank keeps)} for tensor parallelism
    (runtime/tp.py): its heads of the attention and Gated DeltaNet layers and its columns of the MLP in the products
    that read the layer input, the matching input columns of the products that write the residual stream. Attention
    heads and their key and value heads split evenly; Gated DeltaNet keeps whole groups (a key head with its value
    heads)."""
    out = []
    for i, layer in enumerate(layers):
        mlp = layer.mlp
        part = split(mlp.gate_proj.weight.shape[0], rank, size)
        cuts = {"mlp.gate_proj.weight": (0, part), "mlp.up_proj.weight": (0, part), "mlp.down_proj.weight": (1, part)}
        if layer_types[i] == "linear_attention":
            m = layer.linear_attn
            kd, vd, nv = m.key_dim, m.value_dim, m.num_v_heads
            split(m.num_k_heads, rank, size)
            ks, vs, hs = split(kd, rank, size), split(vd, rank, size), split(nv, rank, size)
            qkv = (ks, slice(kd + ks.start, kd + ks.stop), slice(2 * kd + vs.start, 2 * kd + vs.stop))   # q, k, v rows
            cuts.update({"linear_attn.in_proj_qkv.weight": (0, qkv), "linear_attn.conv1d.weight": (0, qkv),
                         "linear_attn.in_proj_z.weight": (0, vs), "linear_attn.in_proj_b.weight": (0, hs),
                         "linear_attn.in_proj_a.weight": (0, hs), "linear_attn.A_log": (0, hs),
                         "linear_attn.dt_bias": (0, hs), "linear_attn.out_proj.weight": (1, vs)})
        else:
            m = layer.self_attn
            hd = m.head_dim
            nh, nkv = m.q_proj.weight.shape[0] // (2 * hd), m.k_proj.weight.shape[0] // hd
            hq, hk = split(nh, rank, size), split(nkv, rank, size)
            kv = slice(hk.start * hd, hk.stop * hd)
            cuts.update({"self_attn.q_proj.weight": (0, slice(hq.start * 2 * hd, hq.stop * 2 * hd)),
                         "self_attn.k_proj.weight": (0, kv), "self_attn.v_proj.weight": (0, kv),
                         "self_attn.o_proj.weight": (1, slice(hq.start * hd, hq.stop * hd))})
        out.append(cuts)
    return out


def _read_tp(arch, cfg, model_dir: str, device: str, dtype: str, tp: tuple[int, int], to_fp8: bool, key_map, skip,
             merge: bool):
    """(model, float8 store, the parts): the model holding only this rank's part of the tensors `_tp_cuts` cuts, each
    cut as it is read (load.py), so a rank never holds the whole model; with `to_fp8` the projections FP8 takes go into
    the store as the lean FP8 load puts them, the rest stay in 16 bits."""
    dev = torch.device(device)
    model = build(arch, cfg, dev, getattr(torch, dtype), lean=_tp_target)
    text = cfg.get_text_config() if hasattr(cfg, "get_text_config") else cfg
    layers = next(m for n, m in model.named_modules() if (n == "layers" or n.endswith(".layers"))
                  and "visual" not in n and "mtp" not in n and isinstance(m, torch.nn.ModuleList))
    cuts = _tp_cuts(list(layers)[: text.num_hidden_layers], list(text.layer_types), *tp)
    where = re.compile(r"(?:^|\.)layers\.(\d+)\.(.+)$")

    def cut(name):
        m = where.search(name)
        i, path = int(m.group(1)), m.group(2)
        if i >= len(cuts) or path not in cuts[i]:
            raise ValueError(f"tensor parallel: no part for {name}")
        return (*cuts[i][path], to_fp8 and _fp8_target(name))

    store, held = {}, {}
    load_into(model, model_dir, device, key_map=key_map, skip=skip, lean=_tp_target, fp8=store, merge=merge, cut=cut,
              held=held)
    for name, t in held.items():
        mod_name, pn = name.rsplit(".", 1)
        setattr(model.get_submodule(mod_name), pn, torch.nn.Parameter(t, requires_grad=False))
    for name, (q, _) in store.items():   # a float8 part's 16-bit weight stays on the meta device, at the part's shape
        mod_name, pn = name.rsplit(".", 1)
        mod = model.get_submodule(mod_name)
        meta = torch.empty(q.shape, dtype=getattr(mod, pn).dtype, device="meta")
        setattr(mod, pn, torch.nn.Parameter(meta, requires_grad=False))
    return model.eval(), store, cuts


class _Headless(torch.nn.Module):
    """A Qwen3_5Model or Qwen3_5TextModel where the backbone expects a model with an output head; it has none."""

    def __init__(self, model):
        super().__init__()
        self.model = model

    def get_output_embeddings(self):
        return None


class Qwen35(Backbone):
    model_types = ("qwen3_5", "qwen3_5_text", "qwen3_5_moe", "qwen3_5_moe_text")
    ARCH = "Qwen3_5"           # transformers' class names start so; a mixture of experts adds "Moe"
    MOE_TYPE = "qwen3_5_moe"   # the model types of the mixture of experts start so
    block_attention = True
    prefix_attention = True
    multimodal_radix_resume = True
    midloop = None   # (passes, blocks) once set_midloop is called

    def set_midloop(self, cfg: dict) -> None:
        """Recurrent depth, a checkpoint's decision_config "midloop" (its parameter-free damped Euler form): each block
        [a, b] of layers (inclusive) runs `passes` times over the whole sequence, every pass from the stream x that
        entered it, x <- x + (G(x) - x) / passes in float32, rounded back; blocks in order, apart."""
        c = dict(cfg or {})
        if c.get("strategy", "euler") != "euler" or c.get("conv", "A") != "A":
            raise ValueError(f"midloop {c}: only the damped Euler form (strategy euler, conv A)")
        if int(c.get("n_gate") or 0) or int(c.get("n_lora") or 0):
            raise ValueError("midloop: only the parameter-free form (n_gate = n_lora = 0)")
        if float(c.get("gamma", 1.0)) != 1.0:
            raise ValueError(f"midloop gamma {c['gamma']}: only 1")
        blocks = sorted(((int(a), int(b)) for a, b in (c.get("blocks") or [[c["a"], c["b"]]])), key=lambda w: w[1])
        passes = int(c.get("passes") or 1)
        if passes < 1 or any(not 0 <= a <= b < self.num_layers for a, b in blocks) or \
                any(blocks[k][0] <= blocks[k - 1][1] for k in range(1, len(blocks))):
            raise ValueError(f"midloop {c}: blocks apart and inside the {self.num_layers} layers, passes >= 1")
        if self.tp is not None:
            raise ValueError("midloop: no tensor parallelism")
        self.midloop = (passes, blocks) if passes > 1 else None

    def layer_order(self, top: int) -> list[tuple[int, bool, bool]]:
        """(layer, a midloop pass starts there, one ends there) in the order layers 0 .. top - 1 run."""
        if self.midloop is None:
            return [(i, False, False) for i in range(top)]
        passes, blocks = self.midloop
        out, i = [], 0
        for a, b in blocks:
            if a >= top:
                break
            if b >= top:
                raise ValueError(f"midloop: a read inside the block of layers {a} to {b}")
            out += [(j, False, False) for j in range(i, a)]
            out += [(j, j == a, j == b) for _ in range(passes) for j in range(a, b + 1)]
            i = b + 1
        return out + [(j, False, False) for j in range(i, top)]

    def next_input(self, h, d, nxt: int | None, start=None):
        """The stream after a layer's feed-forward output d and layer `nxt`'s normed input (None after the last one);
        `start`: the stream that entered the midloop pass ending here, which the pass's output steps from."""
        if start is None:
            if nxt is None:
                return h + d, None
            n1 = self.layers[nxt].input_layernorm
            return add_rms(h, d, n1.weight, norm_eps(n1), self.xdtype)
        h = lerp(start, h + d, 1.0 / self.midloop[0])
        if nxt is None:
            return h, None
        n1 = self.layers[nxt].input_layernorm
        return h, rms(h, n1.weight, norm_eps(n1), self.xdtype)

    @classmethod
    def load(cls, model_dir: str, device: str = "cuda:0", dtype: str = "bfloat16", vision: bool | None = None,
             loader: str = "direct", quantize: str | None = None, tp: tuple[int, int] | None = None,
             merge_lora: bool = False, weights_prefix: str | None = None, **options) -> "Qwen35":
        """`vision` None loads the vision tower when the checkpoint has one. `loader` "direct" reads the safetensors
        straight onto the device (flide.backbones.load); "hf" uses transformers' from_pretrained (needs accelerate);
        "none" reads no weights (zeros).
        `quantize` "fp8": the decoder's projections are read as float8 (quantized while read, or as an FP8 checkpoint
        stores them), never held in 16 bits. "int8": the same projections read as int8 with per-row scales, never held
        in 16 bits either; `calibrate_int8` then smooths them, reading each again from the checkpoint. `tp` (rank, size): this rank's shard of a tensor parallel model
        (runtime/tp.py; with the "direct" loader each tensor is cut to this rank's part as it is read, then quantized,
        so a rank never holds the whole model; otherwise read in 16 bits, cut, then quantized). `merge_lora`: a LoRA adapter merged into the weights as
        they are read (flide/lora.py). `weights_prefix`: the checkpoint keeps the decoder's tensors under this name
        prefix, beside modules of its own (a decision checkpoint with its own encoders and heads); the direct loader
        reads them without it and leaves the other tensors out."""
        config = transformers.AutoConfig.from_pretrained(model_dir, local_files_only=True)
        quant_config = getattr(config, "quantization_config", None) or {}
        checkpoint_fp8 = quant_config.get("quant_method") == "fp8"
        if checkpoint_fp8:   # float8 weights as stored: read as they are, as Qwen4's are
            if tp is not None and tp[1] > 1:
                raise NotImplementedError("Qwen3.5: a float8 checkpoint runs on one GPU; --tp reads 16-bit checkpoints")
            if quantize == "int8":
                raise ValueError("Qwen3.5: a float8 checkpoint runs with --quantize fp8, not int8")
            quantize = "fp8"
        quant.check(quantize, device, "qwen3_5")   # before any weight is read as float8 or int8
        if vision is None:
            vision = getattr(config, "vision_config", None) is not None and holds_vision(model_dir, loader) is not False
        archs = getattr(config, "architectures", None) or []
        moe = config.model_type.startswith(cls.MOE_TYPE)   # a mixture of experts in every layer (kernels/moe.py)
        if moe and tp is not None:
            raise ValueError("Qwen3.5 MoE: no tensor parallelism yet")
        pre = cls.ARCH + ("Moe" if moe else "")
        headless = f"{pre}Model" in archs or f"{pre}TextModel" in archs
        if headless:   # a backbone without an output head (decision checkpoints that ship their own readout)
            arch = getattr(transformers, f"{pre}Model" if f"{pre}Model" in archs else f"{pre}TextModel")
            cfg, key_map, skip = config, [], ("mtp.",)
        elif vision:
            arch, cfg, key_map, skip = getattr(transformers, f"{pre}ForConditionalGeneration"), config, [], ("mtp.",)
        else:
            arch, cfg = getattr(transformers, f"{pre}ForCausalLM"), config.get_text_config()
            key_map, skip = [(r"^model\.language_model\.", "model.")], ("model.visual.", "mtp.")
        if weights_prefix:   # the other tensors go under a name no module has, then are skipped

            if loader != "direct":
                raise ValueError(f"weights_prefix needs the direct loader, not {loader!r}")
            p = re.escape(weights_prefix)
            key_map = [(f"^(?!{p})", "unprefixed."), (f"^{p}", "")] + key_map
            skip = tuple(skip) + ("unprefixed.",)
        held = cls._load_held(config)   # tensors the backbone reads itself (Qwen4's n-gram table), left to it
        if held:
            skip = tuple(skip) + held
        model, cut, why = None, None, None
        native_moe_fp8 = moe and checkpoint_fp8 and quantize == "fp8" and tp is None
        if native_moe_fp8 and quant_config.get("weight_block_size") not in (None, [128, 128]):
            raise NotImplementedError("Qwen3.5 MoE: prequantized FP8 in blocks other than 128 x 128 is not supported")
        lean_fp8 = quantize == "fp8" and tp is None and (not moe or native_moe_fp8)
        dense_block_fp8 = lean_fp8 and not moe and checkpoint_fp8 and quant_config.get("weight_block_size") is not None
        if dense_block_fp8 and quant_config.get("weight_block_size") != [128, 128]:
            raise NotImplementedError("Qwen3.5: prequantized FP8 in blocks other than 128 x 128 is not supported")
        lean_int8 = quantize == "int8" and tp is None and not moe and loader in ("none", "direct")
        row_quant = None
        if lean_int8:
            row_quant = int8.quantize_rows
        store = {} if lean_fp8 or lean_int8 else None
        if lean_fp8 and moe:
            lean = lambda name: name.endswith((".experts.gate_up_proj", ".experts.down_proj"))
        else:
            lean = _fp8_target if lean_fp8 or lean_int8 else None
        if dense_block_fp8:   # the projections the checkpoint keeps in 16 bits stay in 16 bits
            kept = _unquantized(quant_config, key_map)
            lean = lambda name, _t=lean: _t(name) and not kept(name[: -len(".weight")])
        reread = None
        built = lean   # what build leaves on the meta device: the held tensors too, until the backbone reads them
        if held:
            built = lambda name, _q=lean: name.startswith(held) or (_q is not None and _q(name))
        if loader == "none":
            model = build(arch, cfg, torch.device(device), getattr(torch, dtype), lean=built)
            if lean_int8:   # zeros again in 16 bits where the checkpoint would be read
                shapes = {n: p.shape for n, p in model.named_parameters() if lean(n)}
                reread = lambda names: [torch.zeros(shapes[n], device=device, dtype=getattr(torch, dtype))
                                        for n in names]
            blank(model, torch.device(device), lean=lean, fp8=store, quant=row_quant, keep=held, blocks=dense_block_fp8)
            if native_moe_fp8 and quant_config.get("weight_block_size"):   # the checkpoint's block scales' shapes
                for k, (q, _) in store.items():
                    store[k] = (q, torch.ones(q.shape[0], -(-q.shape[1] // 128), -(-q.shape[2] // 128),
                                              device=q.device))
        elif loader == "direct":
            try:
                if tp is not None and tp[1] > 1:   # each rank reads its part only
                    model, store, cut = _read_tp(arch, cfg, model_dir, device, dtype, tp, quantize == "fp8", key_map,
                                                 skip, merge_lora)
                else:
                    model = build(arch, cfg, torch.device(device), getattr(torch, dtype), lean=built)
                    load_into(model, model_dir, device, key_map=key_map, skip=skip, lean=lean, fp8=store,
                              merge=merge_lora, quant=row_quant)
                    if lean_int8:
                        from ..load import Reader

                        reread = Reader(model_dir, device, getattr(torch, dtype), key_map, merge_lora)
            except (ValueError, FileNotFoundError) as exc:
                if checkpoint_fp8:   # transformers would read the float8 weights into modules the forward cannot run
                    raise RuntimeError(f"float8 checkpoint: direct load failed: {exc}") from exc
                if weights_prefix:   # transformers would not find the decoder under its prefix
                    raise

                logging.getLogger("flide.load").warning("direct load failed (%s); using transformers", exc)
                model, store, cut, reread, why = None, ({} if lean_fp8 else None), None, None, exc
                torch.cuda.empty_cache()
        if model is None:
            store = None   # transformers loads 16 bits; the forward quantizes them after
            model = read_whole(arch, model_dir, why, config=cfg, dtype=getattr(torch, dtype),
                               device_map={"": str(device)}, low_cpu_mem_usage=True)
            model.eval()
        names = {id(m): n for n, m in model.named_modules()}
        if headless:
            model = _Headless(model)
        if quantize == "int8" and not store:   # 16 bits read (transformers, a mixture of experts): calibrate_int8
            quantize = None                    # quantizes from them
        bb = cls(model, quantize=quantize, fp8_store=(store, names) if store else None, tp=tp, tp_cut=cut,
                 int8_reread=reread, **options)
        if held:
            bb._read_held(model_dir if loader != "none" else None, key_map)
        return bb

    @classmethod
    def _load_held(cls, config) -> tuple:
        """Name prefixes of the model's tensors the backbone reads itself after loading (none here)."""
        return ()

    def _read_held(self, model_dir: str | None, key_map) -> None:
        """Reads the tensors `_load_held` names (`model_dir` None: no weights, zeros)."""

    def __init__(self, causal_lm, cuda_graphs: bool = False, quantize: str | None = None, fp8_store=None,
                 tp: tuple[int, int] | None = None, float32_residual: bool = False, tp_cut: list | None = None,
                 float32_vision: bool = False, int8_reread=None, share_vision: bool = False):
        """`float32_residual`: the residual stream stays in float32 between the layers; each norm rounds the input of
        the products that read it once, and the final norm's output stays in float32 (off by default). `tp_cut`: the
        parts the loader already cut the weights to (`_read_tp`). `float32_vision`: the vision tower in float32, its
        products on TF32 tensor cores in the vision graphs, its features rounded once as they enter the decoder (off by
        default). `int8_reread`: reads the 16-bit weights of int8 projections again by name (`calibrate_int8`).
        `share_vision`: sequences that carry the same pixel tensor take its features from one run of the tower over
        it alone (off by default; for a family whose sequences repeat one request's pictures)."""
        self.causal_lm = causal_lm
        inner = causal_lm.model
        self.vlm = inner if hasattr(inner, "visual") else None   # Qwen3_5Model: vision tower and M-RoPE indexing
        self.lm = inner.language_model if self.vlm is not None else inner
        self.config = self.lm.config
        stamp_eps(self.lm, self.config.rms_norm_eps)
        self.layers = self.lm.layers[: self.config.num_hidden_layers]
        self.num_layers = len(self.layers)
        self.layer_types = list(self.config.layer_types)
        self.chunked_prefill = tp is None   # saved states are this process's alone under tensor parallel
        p0 = next(causal_lm.parameters())
        self.device, self.dtype = p0.device, p0.dtype
        self.float32_vision = bool(float32_vision) and self.vlm is not None
        self.share_vision = bool(share_vision)
        if self.float32_vision:
            self.vlm.visual.float()
        self.float32_residual = bool(float32_residual)
        self.xdtype = self.dtype if self.float32_residual else None   # the norms' output type (None: the stream's)
        self.cuda_graphs = cuda_graphs
        self.fp8 = self.int8 = False
        self._int8_reread, self._int8_names = int8_reread, {}
        self.tp = tp if tp is not None and tp[1] > 1 else None
        if self.tp is not None:
            self.shard(*self.tp, cuts=tp_cut)
        self._prepare_fused()
        if fp8_store is not None:
            self._fp8_from_store(*fp8_store, int8=quantize == "int8")
        elif quantize == "fp8":
            self.quantize_fp8()
        elif quantize == "int8":
            self.quantize_int8()
        elif quantize is not None:
            raise ValueError(f"quantize {quantize!r}: fp8 or int8")
        if self.tp is not None:
            from ..parallel import RowParallel

            for w in self._w:
                for key in ("down", "out", "o"):
                    if key in w:
                        w[key] = RowParallel(w[key])

    def shard(self, rank: int, size: int, cuts: list | None = None) -> None:
        """Keep this rank's part of every decoder projection (tensor parallelism, runtime/tp.py; the parts are
        `_tp_cuts`). A LoRA keeps the same rows of its B where its weight keeps rows, and the same columns of its A
        where it keeps columns (the ranks' partial sums add up). `cuts`: the parts the loader cut the weights to already
        (`_read_tp`), so only the LoRA parts and the layer sizes change here."""
        weights = cuts is None
        if weights:
            cuts = _tp_cuts(self.layers, self.layer_types, rank, size)
        for i, layer in enumerate(self.layers):
            for path, (dim, idx) in cuts[i].items():
                mod_path, pn = path.rsplit(".", 1)
                mod = layer.get_submodule(mod_path)
                if isinstance(mod, torch.nn.Linear):
                    if dim == 0 and mod.bias is not None:
                        raise ValueError("tensor parallel: projections with a bias")
                    lo = getattr(mod, "lora", None)
                    if lo is not None:
                        mod.lora = (lo[0], part(lo[1], idx)) if dim == 0 else (part(lo[0], idx, 1), lo[1])
                if weights:
                    setattr(mod, pn, torch.nn.Parameter(part(getattr(mod, pn).data, idx, dim), requires_grad=False))
            if self.layer_types[i] == "linear_attention":
                m = layer.linear_attn
                m.num_k_heads //= size
                m.num_v_heads //= size
                m.key_dim //= size
                m.value_dim //= size
                m.conv_dim = 2 * m.key_dim + m.value_dim
        torch.cuda.empty_cache()

    def request_graphs(self):
        """CUDA graphs for one request at a time (graphs.py), built on first use; None without CUDA graphs."""
        if not self.cuda_graphs or self.device.type != "cuda" or not self._graphs_fit():
            return None
        if getattr(self, "_graphs", None) is None:
            from .graphs import RequestGraphs

            self._graphs = RequestGraphs(self)
        return self._graphs

    @property
    def state_slots(self) -> int | None:
        """The most prefix levels a packed micro-batch takes (`schedule.group`). Gated DeltaNet holds a float32 state
        for every level of a micro-batch (`gdn.flat`'s final states), so under the token budget alone a round of many
        short sequences of their own under block attention put thousands in one: 2,114 of 31 tokens, 4.1 GiB on
        Qwen3.5-9B, out of memory on an A40; past 2 GiB, Triton for ROCm also builds `_fwd_xo` again without its
        32-bit pointer form. The states of a micro-batch take at most 1 GiB."""
        mods = [layer.linear_attn for layer, kind in zip(self.layers, self.layer_types) if kind == "linear_attention"]
        per = max((m.num_v_heads * m.head_k_dim * m.head_v_dim * 4 for m in mods), default=0)
        return max(1, (1 << 30) // per) if per else None

    def warm_counts(self) -> None:
        """The prefix tree's kernels in the forms a round that no graph takes runs (graphs.warm_tree), for the kernel
        bundles; nothing when the tree did not run."""
        graphs = getattr(self, "_graphs", None)
        if graphs is not None:
            graphs.warm_tree()

    def _graphs_fit(self) -> bool:
        """Whether the request graphs run this model: their convolution L2-normalizes key heads of one 128-channel block
        itself, where the eager path normalizes other widths after it. Said once when they do not."""
        widths = {layer.linear_attn.head_k_dim for layer, kind in zip(self.layers, self.layer_types)
                  if kind == "linear_attention"}
        if widths <= {128}:
            return True
        if not getattr(self, "_graphs_unfit_said", False):
            logging.getLogger("flide.graphs").warning(
                "key heads of %s channels: CUDA graphs need 128, running without them", sorted(widths - {128}))
            self._graphs_unfit_said = True
        return False

    def output_head(self):
        head = self.causal_lm.get_output_embeddings()
        if head is None:
            raise ValueError("this checkpoint has no output head")
        return lora.output_head(head)

    def _stop_layer(self, b: PackedBatch) -> int:
        ints = [k for k in b.reads if k is not FINAL]
        if self.midloop is not None and (any(ints) or b.resumes or b.marks):
            raise ValueError("midloop: reads after the final layer only, no session states")
        if FINAL in b.reads:
            return self.num_layers
        top = max(ints) if ints else 0
        if top > self.num_layers:
            raise ValueError(f"read after layer {top}, the model has {self.num_layers}")
        return top

    def vision_positions(self, ids: list[int], vision: dict):
        """Rotary positions [3, P] of a prefix holding media, and the offset of the first token after it
        (position P + offset): the checkpoint's own M-RoPE indexing (`get_rope_index`), vectorized (vision.py)."""
        if self.vlm is None:
            raise ValueError("this checkpoint was loaded without its vision tower")

        types = vision.get("mm_token_type_ids")
        types = types.reshape(-1).numpy() if types is not None else np.zeros(len(ids), np.int64)
        return mrope_positions(types, vision.get("image_grid_thw"), vision.get("video_grid_thw"),
                               self.vlm.config.vision_config.spatial_merge_size)

    def start_vision(self, vision: dict) -> None:
        """Queue one request's vision tower on the device now, from its CUDA graphs, so it runs while the host still
        plans and stages the request; `encode_vision` with graphs takes these features for that same request."""
        graphs = self.vision_graphs()
        early = getattr(self, "_early_vision", None)
        if graphs is None or self.vlm is None or (early is not None and early[0] is vision):
            return
        self._early_vision = None
        feats = {}
        for pix, grid, token in self._vision_kinds():
            if self._carries(vision, pix):
                feats[token] = graphs(self._pixels(vision, pix), vision[grid])
        self._early_vision = (vision, feats)

    def _vision_kinds(self):
        cfg = self.vlm.config
        return (("pixel_values", "image_grid_thw", cfg.image_token_id),
                ("pixel_values_videos", "video_grid_thw", cfg.video_token_id))

    def vision_token_ids(self) -> set[int]:
        """The placeholder ids the vision features replace."""
        return {token for _, _, token in self._vision_kinds()}

    @staticmethod
    def _carries(v: dict, pix: str) -> bool:
        return (v.get(pix) is not None or v.get(pix + "_u8") is not None
                or (pix == "pixel_values" and v.get("pixel_images_u8") is not None))

    def vision_graphs(self):
        """The vision tower from CUDA graphs, one per set of image grids (vision.py); None without graphs."""
        if not self.cuda_graphs or self.vlm is None or self.device.type != "cuda":
            return None
        if getattr(self, "_vision_graphs", None) is None:
            from .vision import VisionGraphs

            self._vision_graphs = VisionGraphs(self.vlm, tf32=self.float32_vision)
        return self._vision_graphs

    def vision_embedding_cache(self, max_bytes: int = 256 * 2 ** 20):
        """Bounded LRU cache of merged vision embeddings for --prefix-tree (allocated lazily)."""
        cache = getattr(self, "_vision_emb_cache", None)
        if cache is None:
            cache = self._vision_emb_cache = VisionEmbeddingCache(max_bytes=max_bytes)
        return cache

    def flush_caches(self) -> None:
        """Drop the prefix tree's vision embeddings (Engine.flush_caches)."""
        cache = getattr(self, "_vision_emb_cache", None)
        if cache is not None:
            cache.clear()

    def resolve_media_resume(self, matched_pos: int, entry, vision, prefix_ids, media_keys, page_size: int):
        """A prefix-tree match of a request with media, made safe: `resolve_multimodal_resume` with this model's media
        tokens and its vision embedding cache."""
        cfg = getattr(self.vlm, "config", None) if self.vlm is not None else None
        return resolve_multimodal_resume(matched_pos, entry, vision, prefix_ids, media_keys=media_keys,
                                         vit_cache=self.vision_embedding_cache(),
                                         image_token_id=getattr(cfg, "image_token_id", None),
                                         video_token_id=getattr(cfg, "video_token_id", None), page_size=page_size)

    @torch.inference_mode()
    def _encode_vision_indices(
        self,
        vision: dict,
        kind: int,
        kind_indices: list[int],
        all_kind_grids: list[tuple[int, int, int]],
        out_dtype: torch.dtype,
    ) -> list[torch.Tensor]:
        """Run the vision tower ONLY for the requested `kind_indices` (0-based within `kind`: 1=image, 2=video)."""
        pix_key = "pixel_values" if kind == 1 else "pixel_values_videos"
        grid_key = "image_grid_thw" if kind == 1 else "video_grid_thw"
        merge = int(getattr(getattr(self.vlm, "config", None), "vision_config", None).spatial_merge_size)
        dev = self.device

        # Slice only the requested items' pixels so already-cached screenshots incur 0 ViT FLOPs.
        sel_grids = torch.tensor([all_kind_grids[idx] for idx in kind_indices], dtype=torch.long)
        imgs_u8 = vision.get("pixel_images_u8") if pix_key == "pixel_values" else None
        if imgs_u8 is not None:
            sizes = vision.get("pixel_resize") or [None] * len(imgs_u8)
            up = (
                (lambda x: x.pin_memory().to(dev, non_blocking=True))
                if torch.device(dev).type == "cuda"
                else (lambda x: x.to(dev))
            )
            u8 = torch.cat([patchify(resized(up(imgs_u8[idx]), sizes[idx]), *vision["pixel_patch"]) for idx in kind_indices])
            mean, std = (t.to(dev, non_blocking=True) for t in vision["pixel_scale"])
            pv = (u8.float() - mean) / std
        else:
            patch_counts = [int(t * h * w) for t, h, w in all_kind_grids]
            starts = []
            cur = 0
            for cnt in patch_counts:
                starts.append((cur, cur + cnt))
                cur += cnt
            u8_all = vision.get(pix_key + "_u8")
            if u8_all is not None:
                u8 = torch.cat([u8_all[starts[idx][0] : starts[idx][1]] for idx in kind_indices], dim=0)
                u8 = u8.to(dev, non_blocking=torch.device(dev).type == "cuda")
                mean, std = (t.to(dev, non_blocking=True) for t in vision["pixel_scale"])
                pv = (u8.float() - mean) / std
            else:
                pv_all = vision[pix_key]
                pv = torch.cat([pv_all[starts[idx][0] : starts[idx][1]] for idx in kind_indices], dim=0).to(dev)

        vgraphs = self.vision_graphs()
        if vgraphs is not None:
            feats = vgraphs(pv, sel_grids).to(out_dtype)
        else:
            gr = sel_grids.to(dev)
            feats = torch.cat(self.vlm.get_image_features(pv, gr, return_dict=True).pooler_output, 0).to(out_dtype)

        tok_counts = [int(t * (h // merge) * (w // merge)) for t, h, w in (all_kind_grids[i] for i in kind_indices)]
        if sum(tok_counts) != int(feats.shape[0]):
            raise ValueError(f"vision tower returned {feats.shape[0]} rows for expected {sum(tok_counts)} merged tokens")
        out: list[torch.Tensor] = []
        at = 0
        for cnt in tok_counts:
            out.append(feats[at : at + cnt])
            at += cnt
        return out

    @torch.inference_mode()
    def build_tree_embeds(self, tree_plan, sub_plans) -> torch.Tensor:
        """Assemble `[T, hidden]` token + vision embeddings for a multimodal TreePlan using VisionEmbeddingCache.

        - Cached images strictly before a node's `pos_start` are skipped completely (0 ViT FLOPs).
        - Mid-image resume cuts slice the exact cached tail via `VisionEmbeddingCache.get_slice(...)`.
        - Uncached live images run the vision tower once and populate `VisionEmbeddingCache` for subsequent turns.
        """
        T = int(tree_plan.packed_tokens)
        ids = torch.as_tensor(tree_plan.input_ids, dtype=torch.long, device=self.device)
        h = self.lm.embed_tokens(ids)
        if not any(getattr(p, "vision", None) is not None for p in sub_plans):
            return h

        vit_cache = self.vision_embedding_cache()
        vcfg = getattr(self.vlm, "config", None) if self.vlm is not None else None
        img_tok_id = getattr(vcfg, "image_token_id", None)
        vid_tok_id = getattr(vcfg, "video_token_id", None)
        page_size = int(tree_plan.page_size)

        # Precompute descendant request map once so internal shared trunks find an owning multimodal plan cleanly.
        children_by_parent: dict[int, list[int]] = {}
        for nd in tree_plan.nodes:
            if nd.parent_id >= 0:
                children_by_parent.setdefault(nd.parent_id, []).append(nd.node_id)

        def owning_vision_req(nid: int) -> int | None:
            stack = [nid]
            while stack:
                cid = stack.pop()
                cnd = tree_plan.nodes[cid]
                for ri in cnd.request_indices:
                    if getattr(sub_plans[ri], "vision", None) is not None:
                        return ri
                stack.extend(children_by_parent.get(cid, ()))
            return None

        # Per-request parsed media metadata (computed lazily once per request in this round).
        req_meta: dict[int, tuple] = {}
        # Cache of newly encoded embeddings within this round (handles cases without digests too).
        round_embs: dict[tuple[int, int], torch.Tensor] = {}

        # Consume any pre-queued _early_vision features for this single request so ViT never runs twice.
        early = getattr(self, "_early_vision", None)
        early_feats = None
        if early is not None and len(sub_plans) == 1 and sub_plans[0].vision is early[0]:
            self._early_vision = None
            early_feats = early[1]

        for nd in tree_plan.nodes:
            if nd.is_leaf or nd.stream_hi <= nd.stream_lo:
                continue
            ri = owning_vision_req(nd.node_id)
            if ri is None:
                continue
            p = sub_plans[ri]
            vision = p.vision
            if ri not in req_meta:
                spans = extract_media_spans(
                    vision, p.prefix, image_token_id=img_tok_id, video_token_id=vid_tok_id
                )
                grids = media_span_grids(spans, vision)
                digests = media_span_digests(spans, vision, media_keys=getattr(p, "media_keys", None), page_size=page_size)
                # Map each span index to its 0-based index within its own kind (1=image, 2=video).
                kind_pos: list[int] = []
                img_all_grids: list[tuple[int, int, int]] = []
                vid_all_grids: list[tuple[int, int, int]] = []
                for s_idx, ((_, _, kind), gr) in enumerate(zip(spans, grids)):
                    if gr is None:
                        raise ValueError(f"missing vision grid_thw for media span {s_idx} (kind={kind})")
                    if kind == 1:
                        kind_pos.append(len(img_all_grids))
                        img_all_grids.append(gr)
                    else:
                        kind_pos.append(len(vid_all_grids))
                        vid_all_grids.append(gr)
                req_meta[ri] = (spans, grids, digests, kind_pos, img_all_grids, vid_all_grids)
                if early_feats is not None and ri == 0 and self.vlm is not None:
                    merge_sz = int(getattr(getattr(self.vlm, "config", None), "vision_config", None).spatial_merge_size)
                    for kind_val, tok_id, all_gr in ((1, img_tok_id, img_all_grids), (2, vid_tok_id, vid_all_grids)):
                        if tok_id is not None and tok_id in early_feats and all_gr:
                            feats_k = early_feats[tok_id].to(h.dtype)
                            k_spans = [idx for idx, (_, _, k_) in enumerate(spans) if k_ == kind_val]
                            at_f = 0
                            for s_idx, (t_g, h_g, w_g) in zip(k_spans, all_gr):
                                cnt = int(t_g * (h_g // merge_sz) * (w_g // merge_sz))
                                if at_f + cnt <= feats_k.shape[0]:
                                    emb_k = feats_k[at_f : at_f + cnt]
                                    round_embs[(0, s_idx)] = emb_k
                                    if digests[s_idx] is not None and grids[s_idx] is not None:
                                        vit_cache.put(digests[s_idx], grids[s_idx], emb_k)
                                at_f += cnt

            spans, grids, digests, kind_pos, img_all_grids, vid_all_grids = req_meta[ri]
            tok_lo = int(nd.pos_start)
            tok_hi = tok_lo + (nd.stream_hi - nd.stream_lo)

            # Group any cache misses in this node by kind so uncached images in one node batch into one ViT call.
            misses_by_kind: dict[int, list[tuple[int, int, int, int, int, int]]] = {}
            for s_idx, ((m_lo, m_hi, kind), gr, dig, k_idx) in enumerate(zip(spans, grids, digests, kind_pos)):
                if m_hi <= tok_lo or m_lo >= tok_hi:
                    continue
                ov_lo = max(m_lo, tok_lo)
                ov_hi = min(m_hi, tok_hi)
                row_lo = ov_lo - m_lo
                row_hi = ov_hi - m_lo
                dst_lo = nd.stream_lo + (ov_lo - tok_lo)
                dst_hi = nd.stream_lo + (ov_hi - tok_lo)

                emb_slice = None
                if (ri, s_idx) in round_embs:
                    emb_slice = round_embs[(ri, s_idx)][row_lo:row_hi]
                elif dig is not None and gr is not None:
                    emb_slice = vit_cache.get_slice(dig, gr, row_lo, row_hi)

                if emb_slice is not None:
                    h[dst_lo:dst_hi].copy_(emb_slice.to(device=h.device, dtype=h.dtype))
                else:
                    misses_by_kind.setdefault(kind, []).append((s_idx, k_idx, row_lo, row_hi, dst_lo, dst_hi))

            for kind, miss_list in misses_by_kind.items():
                all_grids = img_all_grids if kind == 1 else vid_all_grids
                unique_k: list[int] = []
                k_to_s: dict[int, int] = {}
                for s_idx, k_idx, *_ in miss_list:
                    if k_idx not in k_to_s:
                        k_to_s[k_idx] = s_idx
                        unique_k.append(k_idx)
                encoded = self._encode_vision_indices(vision, kind, unique_k, all_grids, h.dtype)
                for k_idx, full_emb in zip(unique_k, encoded):
                    s_idx = k_to_s[k_idx]
                    round_embs[(ri, s_idx)] = full_emb
                    dig, gr = digests[s_idx], grids[s_idx]
                    if dig is not None and gr is not None:
                        vit_cache.put(dig, gr, full_emb)
                for s_idx, _, row_lo, row_hi, dst_lo, dst_hi in miss_list:
                    h[dst_lo:dst_hi].copy_(round_embs[(ri, s_idx)][row_lo:row_hi].to(device=h.device, dtype=h.dtype))
        return h

    @torch.inference_mode()
    def encode_vision(self, ids: torch.Tensor, h: torch.Tensor, visions: list, graphs=None,
                      host_ids=None, memo: dict | None = None) -> torch.Tensor:
        """Token embeddings with the vision features written into the image and video placeholders, as the
        checkpoint's own forward does; `visions` are the jobs' inputs in the order their prefixes appear.
        `graphs` (one request) runs the tower from VisionGraphs. `host_ids`, the same tokens on the host, lets the
        placeholder count be checked there, so nothing here waits for the device. With `share_vision`, `memo` keeps
        the features of each object across the calls of one forward (a fresh one per call when None)."""
        early = getattr(self, "_early_vision", None)
        early = early[1] if graphs is not None and early is not None and len(visions) == 1 and visions[0] is early[0] \
            else None
        if early is not None:
            self._early_vision = None
        for pix, grid, token in self._vision_kinds():
            items = [v for v in visions if self._carries(v, pix)]
            if not items:
                continue
            if early is not None and token in early:
                feats = early[token].to(h.dtype)
            elif self.share_vision:
                memo = {} if memo is None else memo
                feats = torch.cat([self._features(v, pix, grid, token, graphs, memo) for v in items]).to(h.dtype)
            elif graphs is not None:
                pv = torch.cat([self._pixels(v, pix) for v in items])
                feats = graphs(pv, torch.cat([v[grid] for v in items])).to(h.dtype)
            else:
                pv = torch.cat([self._pixels(v, pix) for v in items])
                gr = torch.cat([v[grid] for v in items]).to(self.device)
                feats = torch.cat(self.vlm.get_image_features(pv, gr, return_dict=True).pooler_output, 0).to(h.dtype)
            mask = ids == token
            n = list(host_ids).count(token) if host_ids is not None else int(mask.sum())
            if n != feats.shape[0]:
                raise ValueError(f"{n} placeholder tokens for {feats.shape[0]} vision features")
            h = h.masked_scatter(mask[:, None], feats)
        return h

    def _features(self, v: dict, pix: str, grid: str, token: int, graphs, memo: dict) -> torch.Tensor:
        """One request's pictures' or clips' tower features, run on them alone once per pixel tensor in `memo`
        (share_vision: a family's sequences may each hold their own dict around the same pixels)."""
        key = (token, *(id(v.get(k)) for k in (pix, pix + "_u8", "pixel_images_u8")))
        if key not in memo:
            pv = self._pixels(v, pix)
            if graphs is not None:
                memo[key] = graphs(pv, v[grid])
            else:
                gr = v[grid].to(self.device)
                memo[key] = torch.cat(self.vlm.get_image_features(pv, gr, return_dict=True).pooler_output, 0)
        return memo[key]

    def place_media(self, h: torch.Tensor, rows: torch.Tensor, values: list) -> torch.Tensor:
        """`h`, token embeddings, with the rows of media inside branches (formats.base.Plan.branch_media) written over
        in place: `rows` the stream rows, `values` what `embed_media` turns into them, in the same order."""
        feats = self.embed_media(values)
        if feats.shape[0] != rows.shape[0]:
            raise ValueError(f"{rows.shape[0]} media rows for {feats.shape[0]} media embeddings")
        return h.index_copy_(0, rows, feats.to(h.dtype))

    def _pixels(self, v: dict, pix: str) -> torch.Tensor:
        """A request's pixel patches on the device, as the image processor gives them (vision.pixels)."""
        return pixels(v, pix, self.device)

    def stream(self, h):
        """The residual stream as the layers carry it (after the rotary tables are made from the embeddings)."""
        return h.float() if self.float32_residual else h

    def _inputs(self, b: PackedBatch):
        T = b.n_tokens
        h = b.embeds if b.embeds is not None else self.lm.embed_tokens(b.input_ids)
        if b.vision and b.embeds is None:
            h = self.encode_vision(b.input_ids, h, b.vision)
        if b.media_rows is not None and b.embeds is None:
            self.place_media(h, b.media_rows, b.media)
        pos3 = b.pos3.view(3, 1, T) if b.pos3 is not None else b.positions.view(1, 1, T).expand(3, 1, T)
        cos, sin = self.lm.rotary_emb(h[None], pos3)
        return h, cos, sin

    def _prepare_fused(self):
        """Per layer, the weights of every matrix product (projections that read the same input merged into one) and
        the sizes the forward needs, so the products go through `mm` whatever the weights are stored as."""
        def merged(mods):   # weights read as float8 stay on the meta device; their products come from the FP8 store
            return None if any(m.weight.is_meta for m in mods) else lora.attached(merge(mods), mods)

        def single(mod):
            return None if mod.weight.is_meta else lora.attached(mod.weight, [mod])

        self._w = []
        for i, layer in enumerate(self.layers):
            mlp = layer.mlp
            if hasattr(mlp, "experts"):   # a mixture of experts: router, experts as [E, out, in], shared expert
                se = mlp.shared_expert
                w = {"router": single(mlp.gate), "topk": mlp.gate.top_k, "experts": mlp.experts.gate_up_proj,
                     "experts_down": mlp.experts.down_proj, "inter": mlp.experts.intermediate_dim,
                     "shared_gate_up": merged([se.gate_proj, se.up_proj]), "shared_inter": se.gate_proj.weight.shape[0],
                     "shared_down": single(se.down_proj), "shared_gate": single(mlp.shared_expert_gate)}
            else:
                w = {"gate_up": merged([mlp.gate_proj, mlp.up_proj]), "inter": mlp.gate_proj.weight.shape[0],
                     "down": single(mlp.down_proj)}
            if self.layer_types[i] == "linear_attention":
                m = layer.linear_attn
                w["in"] = merged([m.in_proj_qkv, m.in_proj_z, m.in_proj_b, m.in_proj_a])
                w["conv"] = m.conv1d.weight.squeeze(1)
                w["out"] = single(m.out_proj)
            else:
                m = layer.self_attn
                w["qkv"] = merged([m.q_proj, m.k_proj, m.v_proj])
                w["o"] = single(m.o_proj)
                w["heads"] = (m.q_proj.weight.shape[0] // (2 * m.head_dim), m.k_proj.weight.shape[0] // m.head_dim)
            self._w.append(w)

    def _fp8_from_store(self, store: dict, names: dict, int8: bool = False) -> None:
        """The fused weights from the float8 copies the loader read (rows of merged projections concatenated, with
        their scales; the gate projections of Gated DeltaNet's input projection as 16-bit tail rows). `int8`: the
        copies are int8 (kernels/int8.py), unsmoothed until `calibrate_int8`, which reads them again by the names kept
        here."""
        weight = i8.Int8Weight if int8 else fp8.Fp8Weight
        key_of = {}

        def get(mod):   # each copy leaves the store as it is joined, so the float8 weights are never held twice
            return store.pop(names[id(mod)] + ".weight")

        def joined(mods, tail=None, tail_mods=None):
            if int8:
                self._int8_names[key_of["k"]] = [names[id(m)] + ".weight" for m in mods]
            parts = [get(m) for m in mods]
            blocks = [isinstance(p, fp8_block.Blocks) for p in parts]
            if any(blocks):   # a block float8 checkpoint's projections as stored (kernels/fp8_block.py)
                if not all(blocks):
                    raise ValueError(f"layer {key_of['k'][0]} {key_of['k'][1]}: merged projections stored partly "
                                     "in block float8")
                return lora.attached(fp8_block.Fp8BlockWeight.joined(parts, tail, self.dtype),
                                     mods + (tail_mods or []))
            qs, ss = zip(*parts)
            return lora.attached(weight(torch.cat(qs), torch.cat(ss), tail, self.dtype), mods + (tail_mods or []))

        for i, layer in enumerate(self.layers):
            w, mlp = self._w[i], layer.mlp
            if "experts" in w:
                prefix = names[id(mlp.experts)]
                for key, parameter in (("experts", "gate_up_proj"), ("experts_down", "down_proj")):
                    w[key], w[key + "_scale"] = store.pop(prefix + "." + parameter)
                continue
            parts = {"gate_up": ([mlp.gate_proj, mlp.up_proj],), "down": ([mlp.down_proj],)}
            if self.layer_types[i] == "linear_attention":
                m = layer.linear_attn
                tail = torch.cat([m.in_proj_b.weight.data, m.in_proj_a.weight.data])
                parts.update({"in": ([m.in_proj_qkv, m.in_proj_z], tail, [m.in_proj_b, m.in_proj_a]),
                              "out": ([m.out_proj],)})
            else:
                m = layer.self_attn
                parts.update({"qkv": ([m.q_proj, m.k_proj, m.v_proj],), "o": ([m.o_proj],)})
            for k, args in parts.items():
                key_of["k"] = (i, k)
                held = [names[id(m)] + ".weight" in store for m in args[0]]
                if not any(held):   # read in 16 bits (projections a block float8 checkpoint keeps so)
                    continue
                if not all(held):
                    raise ValueError(f"layer {i} {k}: merged projections stored partly in float8")
                w[k] = joined(*args)
        store.clear()
        if int8:
            self.int8 = True
        else:
            self.fp8 = True

    @torch.no_grad()   # weights built by transformers' classes require grad
    def quantize_fp8(self) -> int:
        """Every decoder matrix product to float8 weights (kernels/fp8.py): the merged projections, the
        output projections and the MLP; the small gate projections of Gated DeltaNet (the last rows of its merged
        input projection), the embedding, the output head and the vision tower stay in 16 bits. In a mixture of experts
        only the routed experts go to float8 (kernels/moe.py). The 16-bit copies are freed. Returns the number of
        weights converted."""
        quant.check("fp8", self.device, "qwen3_5")
        n = 0
        for i, layer in enumerate(self.layers):
            if "experts" in self._w[i]:   # a mixture of experts: its routed experts (kernels/moe.py) alone; the rest
                # of the layer keeps 16 bits, which in float8 moves the answers more than the experts do
                quant.experts_fp8(self._w[i], layer.mlp)
                n += 2
        n += quant.fp8(self._slots())
        self.fp8 = True
        return n

    def _slots(self) -> list:
        """The products quantization converts (backbones/quant.py) in the layers without routed experts: the merged MLP
        projections, Gated DeltaNet's merged input projection (its small gate projections, its last rows, stay in 16
        bits) and its output projection, attention's merged query, key and value projection and its output
        projection."""
        slots = []
        for i, layer in enumerate(self.layers):
            w = self._w[i]
            if "experts" in w:
                continue
            mods = {"gate_up": [layer.mlp.gate_proj, layer.mlp.up_proj], "down": [layer.mlp.down_proj]}
            if self.layer_types[i] == "linear_attention":
                m = layer.linear_attn
                mods.update({"in": [m.in_proj_qkv, m.in_proj_z, m.in_proj_b, m.in_proj_a], "out": [m.out_proj]})
            else:
                m = layer.self_attn
                mods.update({"qkv": [m.q_proj, m.k_proj, m.v_proj], "o": [m.o_proj]})
            for key in ("gate_up", "down", "in", "out", "qkv", "o"):
                if key in w:
                    slots.append(Slot((i, key), lambda w=w, k=key: w[k], lambda v, w=w, k=key: w.__setitem__(k, v),
                                      tail=2 * m.num_v_heads if key == "in" else 0, modules=mods[key]))
        return slots

    @torch.no_grad()
    def quantize_int8(self, input_max: dict | None = None, alpha: float = 0.75) -> int:
        """The products quantize_fp8 converts in a dense model, as int8 weights with per-row scales (kernels/int8.py),
        whose int32 sums keep their bits at any load. `input_max` {(layer, key): per-channel max |input|} smooths each
        product's input (SmoothQuant, kernels/int8.smoothing). No mixture of experts yet."""
        quant.check("int8", self.device, "qwen3_5")
        if any("experts" in w for w in self._w):
            raise ValueError("int8: no mixture of experts yet (--quantize fp8 quantizes their experts)")
        n = quant.int8(self._slots(), input_max, alpha)
        self.int8 = True
        return n

    def _weight16(self, i: int, k: str, cur):
        """Reads product (i, k)'s 16-bit weight again from the checkpoint: its rows, the 16-bit tail rows and the LoRA
        kept beside the int8 one."""
        names = self._int8_names[(i, k)]
        low = isinstance(cur, lora.LowRank)
        tail = (cur.base if low else cur).tail

        def read():
            rows = torch.cat(self._int8_reread(names))
            full = rows if tail is None else torch.cat([rows, tail])
            return cur.with_base(full) if low else full

        return read

    @torch.no_grad()
    def calibrate_int8(self, run, alpha: float = 0.75) -> int:
        """quantize_int8 with SmoothQuant: every product it converts keeps the per-channel max |input| while `run()`
        forwards calibration requests in 16 bits. When the weights were read as int8, each product takes its 16-bit weight
        from the checkpoint for the call (one product's at a time), and is then smoothed and quantized in its place from the
        weight read once more. `run()` should forward the requests at once: every micro-batch reads every weight."""
        if any("experts" in w for w in self._w):
            raise ValueError("int8: no mixture of experts yet (--quantize fp8 quantizes their experts)")
        if self.int8 and self._int8_reread is None:
            raise ValueError("int8 weights loaded without a way to read their 16-bit weights again: nothing to smooth")
        keys = ("gate_up", "down", "in", "out", "qkv", "o")
        for i, w in enumerate(self._w):
            for k in keys:
                if k in w:
                    w[k] = int8.InputMax(w[k], self._weight16(i, k, w[k]) if self.int8 else None)
        try:
            run()
            stats = {(i, k): w[k].amax for i, w in enumerate(self._w) for k in keys if k in w}
        finally:   # no other reference to the weights, so each goes once its smoothed one replaces it
            for w in self._w:
                w.pop("split", None)   # the last layer's cached halves of qkv
                for k in keys:
                    if k in w:
                        w[k] = w[k].w
        if not self.int8:
            return self.quantize_int8(stats, alpha)
        n = 0
        for (i, k), names in self._int8_names.items():   # one product at a time, so 16 bits never hold more than one
            cur = self._w[i][k]
            low = isinstance(cur, lora.LowRank)
            old = cur.base if low else cur
            rows = torch.cat(self._int8_reread(names))
            tail = 0 if old.tail is None else old.tail.shape[0]
            amax = stats.get((i, k))
            smooth = None if amax is None else int8.smoothing(amax, rows, alpha)
            q = int8.Int8Weight.from_weight(torch.cat([rows, old.tail]) if tail else rows, tail, smooth)
            self._w[i][k] = cur.with_base(q) if low else q
            del cur, old, rows
            n += 1
        self._int8_reread, self._int8_names = None, {}
        torch.cuda.empty_cache()
        return n

    @torch.inference_mode()
    def forward(self, b: PackedBatch, pad_to: int | None = None) -> dict:
        """{layer key: hidden states [rows, hidden]} at the batch's read indices."""
        top = self._stop_layer(b)
        h, cos, sin = self._inputs(b)
        cos, sin = cos[0], sin[0]
        out = {0: h[b.reads[0]]} if 0 in b.reads else {}
        if top == 0:
            return out
        mask = None
        order = self.layer_order(top)
        # the last layer only at the final reads, when nothing else reads after it
        last = (top - 1 if top == self.num_layers and set(b.reads) <= {FINAL, 0}
                and self.layer_types[top - 1] != "linear_attention" and not order[-1][2] else -1)
        h = self.stream(h)
        n0 = self.layers[0].input_layernorm
        x = rms(h, n0.weight, norm_eps(n0), self.xdtype)
        start = None
        for p, (i, first, end) in enumerate(order):
            layer = self.layers[i]
            if first:
                start = h
            w = self._w[i]
            if self.layer_types[i] == "linear_attention":
                d = self._gated_delta(layer.linear_attn, w, x, b, i)
            else:
                if mask is None:
                    mask = self._attn_meta(b)
                if i == last:
                    rows = b.reads[FINAL]
                    d = self._attention_fused(layer.self_attn, w, x, cos, sin, mask, b, i, rows=rows)
                    n2 = layer.post_attention_layernorm
                    h, x = add_rms(h.index_select(0, rows), d, n2.weight, norm_eps(n2), self.xdtype)
                    h = h + ffn(w, x)
                    out[FINAL] = final_norm(self.lm.norm, h)
                    return out
                d = self._attention_fused(layer.self_attn, w, x, cos, sin, mask, b, i)
            n2 = layer.post_attention_layernorm
            h, x = add_rms(h, d, n2.weight, norm_eps(n2), self.xdtype)
            d = ffn(w, x)
            h, x = self.next_input(h, d, order[p + 1][0] if p + 1 < len(order) else None, start if end else None)
            if i + 1 in b.reads:
                out[i + 1] = h[b.reads[i + 1]]
        if FINAL in b.reads:
            out[FINAL] = final_norm(self.lm.norm, h[b.reads[FINAL]])
        return out

    @staticmethod
    def _gdn_layout(b: PackedBatch) -> dict:
        """The batch's stream as Gated DeltaNet slots (kernels/gdn.py `flat`), made once for every layer: each prefix
        segment one slot, level by level, then each branch one slot. Per token, the stream rows of its three
        convolution predecessors (T + row past the stream: the saved windows of the resumed jobs, four rows each,
        oldest input first; -1: none). The state each slot after the first level starts from (a row of the levels'
        final states), the saved state each first-level slot starts from (the zero row past the resumed ones), and per
        save point its job, position, final-state row and last four convolution inputs (coded as the predecessors)."""
        got = b.cache.get("gdn")
        if got is not None:
            return got
        T, Tp, jobs = b.n_tokens, b.n_prefix_tokens, b.jobs
        resumed = {j: r for r, (j, _, _) in enumerate(b.resumes)}
        R = len(resumed)
        size = np.array([len(job.prefix) for job in jobs], np.int64)
        base = np.concatenate([[0], np.cumsum(size)])   # where each job's prefix positions begin in `codes`
        codes = np.full(int(base[-1]), -1, np.int64)   # every prefix position: stream row, T + saved row, or -1
        for j, r in resumed.items():
            s = jobs[j].start
            for d in range(1, min(4, s) + 1):
                codes[base[j] + s - d] = T + 4 * r + 4 - d
        cu, last, h0, first, ends = [0], {}, [], [], []
        seg_job, seg_at = [], []   # per prefix slot: its job, the position of its first token
        at = [job.start for job in jobs]
        row = 0
        for k, lv in enumerate(b.levels):
            lo, cl = lv["lo"], lv["cu_list"]
            for s, j in enumerate(lv["jobs_list"]):
                seg_job.append(j)
                seg_at.append(at[j])
                at[j] += cl[s + 1] - cl[s]
                cu.append(lo + cl[s + 1])
                if k == 0:
                    first.append(resumed.get(j, R))
                else:
                    h0.append(last[j])
                last[j] = row
                row += 1
            ends += [(j, e, last[j]) for _, j, e in lv["ends"]]
        n = np.diff(np.array(cu, np.int64))
        rj = np.repeat(np.array(seg_job, np.int64), n)   # every prefix row's job
        rp = np.arange(Tp) - np.repeat(np.array(cu[:-1], np.int64) - np.array(seg_at, np.int64), n)   # its position
        codes[base[rj] + rp] = np.arange(Tp)
        src = np.empty((3, T), np.int32)
        for d in (1, 2, 3):
            q = rp - d
            src[d - 1, :Tp] = np.where(q >= 0, codes[base[rj] + np.maximum(q, 0)], -1)
        cs = b.cu_suffix_cpu.numpy().astype(np.int64)
        owner = np.repeat(np.arange(len(jobs)), [len(job.suffixes) for job in jobs])   # every branch's job
        bid = np.repeat(np.arange(len(owner)), np.diff(cs))   # every branch row's branch
        row = np.arange(Tp, T)
        t, j = row - Tp - cs[bid], owner[bid]   # position in the branch, job
        P = size[j]
        for d in (1, 2, 3):
            q = P + t - d
            src[d - 1, Tp:] = np.where(t >= d, row - d, np.where(q >= 0, codes[base[j] + np.clip(q, 0, P - 1)], -1))
        cu.extend((Tp + cs[1:]).tolist())
        h0.extend(np.array([last[k] for k in range(len(jobs))])[owner].tolist())
        window = None
        if ends:
            ej = np.array([j for j, _, _ in ends], np.int64)
            q = np.array([e for _, e, _ in ends], np.int64)[:, None] + np.arange(-4, 0)
            window = np.where(q >= 0, codes[base[ej][:, None] + np.maximum(q, 0)], -1).reshape(-1)
        dev = b.cu_suffix.device
        cu = np.array(cu, np.int64)
        per = (np.diff(cu) + 63) // 64   # 64-token chunks per slot: (slot, chunk in the slot) for each
        chunks = np.arange(per.sum()) - np.repeat(np.cumsum(per) - per, per)
        chunks = np.stack([np.repeat(np.arange(len(per)), per), chunks], 1)

        def ints(x):
            return torch.tensor(x, dtype=torch.int32).to(dev)

        got = b.cache["gdn"] = {
            "src": torch.from_numpy(src).to(dev), "cu": torch.from_numpy(cu).to(dev),
            "chunks": torch.from_numpy(chunks).to(dev),
            "levels": tuple(len(lv["jobs_list"]) for lv in b.levels), "h0": ints(h0),
            "first": ints(first) if R else None, "saves": ends,
            "window": torch.from_numpy(window).to(dev) if ends else None}
        return got

    def _gdn_out(self, o, z, m):
        """Gated DeltaNet's output norm: o [T, heads, dv] RMS-normed over dv, times silu of the gate z [T, heads * dv]."""
        return gated_rms(o, z, m.norm.weight, norm_eps(m.norm))

    def _gated_delta(self, m, w, x, b: PackedBatch, i: int):
        """Gated DeltaNet of the whole stream in one pass (kernels/gdn.py): the prefixes level by level, resumed jobs
        from their saved states and convolution windows, then the branches from their prefix's final states. States
        at the save points go into `b.saved`, the convolution window in its three parts (queries, keys, values), each
        [channels, 4] with the latest input last."""
        from ...kernels.fla.modules.norm.l2norm import l2norm_fwd
        from ...kernels.fla.utils.hardware import custom_device_ctx

        lay = self._gdn_layout(b)
        T = x.shape[0]
        kd, vd, nv = m.key_dim, m.value_dim, m.num_v_heads
        cd = 2 * kd + vd
        p = mm(x, w["in"])
        z = p[:, cd: cd + vd]
        S0 = saved = None
        if b.resumes:
            R = len(b.resumes)
            ref = b.resumes[0][1].states[b.resumes[0][2]]["S"][i]
            S0 = torch.zeros((R + 1,) + tuple(ref.shape), device=x.device, dtype=torch.float32)
            saved = p.new_empty(4 * R, cd)
            for r, (_, entry, start) in enumerate(b.resumes):
                st = entry.states[start]
                S0[r].copy_(st["S"][i])
                saved[4 * r: 4 * r + 4].copy_(torch.cat(st["conv"][i]).T)
        fused = m.head_k_dim == 128   # the convolution L2-normalizes heads of one 128-channel block itself
        with custom_device_ctx(x.device.index):
            a, beta = gdn.gates(p, nv)
            q, k, v = gdn.conv(p, w["conv"], lay["src"], kd, vd, saved=saved, l2norm_heads=128 if fused else 0)
            q, k = q.view(1, T, m.num_k_heads, m.head_k_dim), k.view(1, T, m.num_k_heads, m.head_k_dim)
            if not fused:
                q, k = l2norm_fwd(q)[0], l2norm_fwd(k)[0]
            o, ht = gdn.flat(q, k, v.view(1, T, nv, m.head_v_dim), a, beta, m.A_log, m.dt_bias, lay["cu"],
                             lay["chunks"], lay["levels"], lay["h0"], resume=S0, resume_idx=lay["first"])
        if lay["saves"]:
            idx = lay["window"]
            rows = p[:, :cd].index_select(0, idx.clamp(0, T - 1))
            if saved is not None:
                rows = torch.where((idx >= T)[:, None], saved.index_select(0, (idx - T).clamp(min=0)), rows)
            rows = torch.where((idx >= 0)[:, None], rows, 0).view(-1, 4, cd)
            parts = ((0, kd), (kd, 2 * kd), (2 * kd, cd))
            for n, (j, e, r) in enumerate(lay["saves"]):
                rec = b.saved.setdefault(j, {"states": {}, "kv": {}})["states"].setdefault(e, {"S": {}, "conv": {}})
                rec["S"][i] = ht[r].clone()
                rec["conv"][i] = [rows[n, :, lo:hi].T.clone(memory_format=torch.contiguous_format) for lo, hi in parts]
        y = self._gdn_out(o.reshape(T, nv, m.head_v_dim), z, m)
        return mm(y, w["out"])

    def _attn_meta(self, b: PackedBatch):
        """Token metadata and per-block key ranges for the Triton kernel, built once per batch."""
        meta = b.cache.get("attn")
        if meta is None:
            hd = self.config.head_dim
            cfg = attn_kernel.config(self.device, self.dtype, hd)
            tok = (b.job.int(), b.branch.int(), b.positions.int())
            r = b.key_ranges
            R = attn_kernel.block_ranges(r[:, 0], r[:, 1], r[:, 2], r[:, 3], cfg["BLOCK_M"], cfg["BLOCK_N"],
                                         exact=True, groups=b.attn_runs)
            k1 = b.ctx["meta"] if b.ctx is not None else tok
            meta = b.cache["attn"] = ("triton", tok, R, cfg, k1, r.T)
        return meta

    def _attention_fused(self, m, w, x, cos, sin, mask, b: PackedBatch | None = None, i: int = -1, rows=None):
        """`rows`: the last layer read only there (Triton kernel): queries and output of those rows, keys and values
        of every row."""
        T = x.shape[0]
        hd = m.head_dim
        nh, nkv = w["heads"]
        if rows is not None:
            _, tok, R, cfg, k1, qr = mask
            q, gate, k, v = last_qkv(m, w, x, rows, cos, sin)
            R, qr = rows_ranges(qr, rows, cfg)
            tq = tuple(t.index_select(0, rows) for t in tok)
        else:
            p = mm(x, w["qkv"])
            qg = p[:, : nh * 2 * hd].view(T, nh, 2 * hd)
            q, gate = qg[..., :hd], qg[..., hd:]
            k = p[:, nh * 2 * hd: nh * 2 * hd + nkv * hd].view(T, nkv, hd)
            v = p[:, nh * 2 * hd + nkv * hd:].view(T, nkv, hd)
            _, tok, R, cfg, k1, qr = mask
            q, k = qk_norm_rope(q, k, cos, sin, m.q_norm.weight, m.k_norm.weight, norm_eps(m.q_norm))
            tq = tok
        if b is None or b.ctx is None:
            o = attn_kernel.attention(q, k, v, k, v, tq, tok, tok, R, m.scaling, 0, cfg, qranges=qr)
            return mm(gate_out(o, gate), w["o"])
        # prefix keys and values from the context buffer: saved ones for resumed jobs, the stream's for the rest
        C, Tp = b.ctx, b.n_prefix_tokens
        Kc = k.new_empty((C["len"], nkv, hd))
        Vc = v.new_empty((C["len"], nkv, hd))
        Kc.index_copy_(0, C["index"], k[:Tp])
        Vc.index_copy_(0, C["index"], v[:Tp])
        for j, entry, start in b.resumes:
            c0 = C["start"][j]
            K0, V0 = entry.kv[i]
            Kc[c0: c0 + start].copy_(K0[:start])
            Vc[c0: c0 + start].copy_(V0[:start])
        o = attn_kernel.attention(q, Kc, Vc, k, v, tq, k1, tok, R, m.scaling, 0, cfg, qranges=qr)
        for j in b.marks:
            c0, P = C["start"][j], C["P"][j]
            b.saved.setdefault(j, {"states": {}, "kv": {}})["kv"][i] = (Kc[c0: c0 + P].clone(), Vc[c0: c0 + P].clone())
        return mm(gate_out(o, gate), w["o"])

    # ---- [experimental] single-pass prefix-tree forward (--prefix-tree) ------------

    @staticmethod
    def _gdn_tree_layout(plan, resume_items: list, save_nodes: Sequence[int], device) -> dict:
        """Build Gated DeltaNet flat-kernel layout (`kernels/gdn.py`) for an arbitrary breadth-first TreePlan.

        Every TreeNode across all levels becomes one contiguous slot in `cu`. Level-0 slots start from their cached
        resume state (or zero row `R`); deeper levels inherit `h0 = parent_slot` directly from their parent trunk's
        final recurrent state. `src` wires the 4-tap causal conv1d cleanly across parent->child tree boundaries.
        """
        T = int(plan.packed_tokens)
        R = len(resume_items)
        resume_idx_of = {nid: r for r, (nid, _, _) in enumerate(resume_items)}
        nodes = plan.nodes
        has_empty_internal = any(not nd.is_leaf and nd.stream_hi <= nd.stream_lo for nd in nodes)

        cu = [0]
        level_counts = []
        node_to_slot: dict[int, int] = {}
        first: list[int] = []
        h0: list[int] = []

        if not has_empty_internal:
            for lvl_idx, lvl in enumerate(plan.levels):
                cnt = 0
                for nid in lvl.node_ids:
                    nd = nodes[nid]
                    L = nd.stream_hi - nd.stream_lo
                    if L <= 0:
                        continue
                    slot = len(node_to_slot)
                    node_to_slot[nid] = slot
                    cu.append(nd.stream_hi)
                    if lvl_idx == 0:
                        first.append(resume_idx_of.get(nid, R))
                    else:
                        h0.append(node_to_slot[nd.parent_id])
                    cnt += 1
                if cnt > 0 and not lvl.is_leaf_level:
                    level_counts.append(cnt)

        def tail_predecessors(nid: int, k: int) -> list[int]:
            """Last `k` stream rows (oldest first) ending at the end of `nid`, walking ancestors / resume windows."""
            out = [-1] * k
            rem = k
            cur_id = nid
            while rem > 0 and cur_id >= 0:
                nd = nodes[cur_id]
                L = nd.stream_hi - nd.stream_lo
                take = min(rem, L)
                if take > 0:
                    for j in range(take):
                        out[rem - 1 - j] = nd.stream_hi - 1 - j
                    rem -= take
                if rem == 0:
                    break
                if nd.parent_id >= 0:
                    cur_id = nd.parent_id
                else:
                    r = resume_idx_of.get(cur_id)
                    if r is not None:
                        _, _, st = resume_items[r]
                        avail = min(rem, min(4, st))
                        for j in range(avail):
                            out[rem - 1 - j] = T + 4 * r + 3 - j
                    break
            return out

        src = np.full((3, T), -1, dtype=np.int32)
        for lvl in plan.levels:
            for nid in lvl.node_ids:
                nd = nodes[nid]
                lo, hi = nd.stream_lo, nd.stream_hi
                L = hi - lo
                if L <= 0:
                    continue
                # Boundary predecessors immediately before `nd.stream_lo` (oldest first: [p-3, p-2, p-1]).
                if nd.parent_id >= 0:
                    pre3 = tail_predecessors(nd.parent_id, 3)
                elif nid in resume_idx_of:
                    r = resume_idx_of[nid]
                    _, _, st = resume_items[r]
                    pre3 = [T + 4 * r + 4 - d if d <= st else -1 for d in (3, 2, 1)]
                else:
                    pre3 = [-1, -1, -1]
                for d in (1, 2, 3):
                    if L > d:
                        src[d - 1, lo + d : hi] = np.arange(lo, hi - d, dtype=np.int32)
                    for u in range(min(L, d)):
                        # Tap `d` before local offset `u` falls `d - u` steps before `lo`.
                        back = d - u
                        src[d - 1, lo + u] = pre3[3 - back]

        saves = []
        win_rows: list[int] = []
        for nid in save_nodes:
            nd = nodes[nid]
            if has_empty_internal:
                if nd.write_state_slot < 0:
                    continue
                slot_idx = int(nd.write_state_slot)
            else:
                if nid not in node_to_slot:
                    continue
                slot_idx = node_to_slot[nid]
            end_pos = nd.pos_start + (nd.stream_hi - nd.stream_lo)
            saves.append((nid, end_pos, slot_idx))
            win_rows.extend(tail_predecessors(nid, 4))

        cu_np = np.asarray(cu, dtype=np.int64)
        if not has_empty_internal and len(cu_np) > 1:
            per = (np.diff(cu_np) + 63) // 64
            chunks = np.arange(per.sum()) - np.repeat(np.cumsum(per) - per, per)
            chunks = np.stack([np.repeat(np.arange(len(per)), per), chunks], 1)
        else:
            chunks = np.zeros((0, 2), dtype=np.int64)

        return {
            "src": torch.from_numpy(src).to(device),
            "cu": torch.from_numpy(cu_np).to(device),
            "chunks": torch.from_numpy(chunks).to(device),
            "levels": tuple(level_counts),
            "h0": torch.tensor(h0, dtype=torch.int32, device=device),
            "first": torch.tensor(first, dtype=torch.int32, device=device) if (R and not has_empty_internal) else None,
            "saves": saves,
            "window": torch.tensor(win_rows, dtype=torch.long, device=device) if saves else None,
            "use_gdn_tree_fallback": has_empty_internal,
            "plan": plan if has_empty_internal else None,
        }

    def _gated_delta_tree(self, m, w, x, lay: dict, resume_items: list, saved_out: dict, i: int):
        """Gated DeltaNet over a breadth-first TreePlan using Flide's TensorCore `gdn.conv` + `gdn.flat`
        (or exact `gdn_tree_forward` when any internal node is a zero-token fully-cached root)."""
        from ...kernels.fla.modules.norm.l2norm import l2norm_fwd
        from ...kernels.fla.utils.hardware import custom_device_ctx

        T = x.shape[0]
        kd, vd, nv = m.key_dim, m.value_dim, m.num_v_heads
        cd = 2 * kd + vd
        p = mm(x, w["in"])
        z = p[:, cd : cd + vd]
        S0 = saved_conv = None
        if resume_items:
            R = len(resume_items)
            ref = resume_items[0][1].states[resume_items[0][2]]["S"][i]
            S0 = torch.zeros((R + 1,) + tuple(ref.shape), device=x.device, dtype=torch.float32)
            saved_conv = p.new_empty(4 * R, cd)
            for r, (_, entry, start) in enumerate(resume_items):
                st = entry.states[start]
                S0[r].copy_(st["S"][i])
                saved_conv[4 * r : 4 * r + 4].copy_(torch.cat(st["conv"][i]).T)
        fused = m.head_k_dim == 128
        with custom_device_ctx(x.device.index):
            a, beta = gdn.gates(p, nv)
            q, k, v = gdn.conv(p, w["conv"], lay["src"], kd, vd, saved=saved_conv, l2norm_heads=128 if fused else 0)
            q, k = q.view(1, T, m.num_k_heads, m.head_k_dim), k.view(1, T, m.num_k_heads, m.head_k_dim)
            if not fused:
                q, k = l2norm_fwd(q)[0], l2norm_fwd(k)[0]
            if lay.get("use_gdn_tree_fallback"):
                g_decay = -torch.exp(m.A_log.float()) * F.softplus(a[0].float() + m.dt_bias.float())
                res_map = {nid: entry.states[st]["S"][i] for nid, entry, st in resume_items}
                o, ht, _ = gdn_tree_forward(
                    q[0], k[0], v.view(T, nv, m.head_v_dim), g_decay, beta[0],
                    lay["plan"], scale=m.head_k_dim ** -0.5, resume_states=res_map,
                )
            else:
                o, ht = gdn.flat(
                    q, k, v.view(1, T, nv, m.head_v_dim), a, beta, m.A_log, m.dt_bias,
                    lay["cu"], lay["chunks"], lay["levels"], lay["h0"],
                    resume=S0, resume_idx=lay["first"],
                )
        if lay["saves"]:
            idx = lay["window"]
            rows = p[:, :cd].index_select(0, idx.clamp(0, T - 1))
            if saved_conv is not None:
                rows = torch.where((idx >= T)[:, None], saved_conv.index_select(0, (idx - T).clamp(min=0)), rows)
            rows = torch.where((idx >= 0)[:, None], rows, 0).view(-1, 4, cd)
            parts = ((0, kd), (kd, 2 * kd), (2 * kd, cd))
            for n_idx, (nid, end_pos, slot) in enumerate(lay["saves"]):
                rec = saved_out.setdefault(nid, {"pos": end_pos, "states": {}, "kv": {}})
                st_rec = rec["states"].setdefault(end_pos, {"S": {}, "conv": {}})
                st_rec["S"][i] = ht[slot].clone()
                st_rec["conv"][i] = [
                    rows[n_idx, :, lo:hi].T.clone(memory_format=torch.contiguous_format) for lo, hi in parts
                ]
        y = self._gdn_out(o.reshape(T, nv, m.head_v_dim), z, m)
        return mm(y, w["out"])

    def _attention_tree_layer(
        self, m, w, x, cos, sin, plan, key_ranges_dev, page_table_dev,
        resume_items: list, save_chains: dict, saved_out: dict, i: int, rows=None, arena=None,
    ):
        """Full-attention over a breadth-first TreePlan using TensorCore-tiled 3/4-span `attention_tree`."""
        T = x.shape[0]
        hd = m.head_dim
        nh, nkv = w["heads"]
        if rows is not None and not save_chains:
            q, gate, k, v = last_qkv(m, w, x, rows, cos, sin)
            kr = key_ranges_dev[:, rows].contiguous()
        else:
            p = mm(x, w["qkv"])
            qg = p[:, : nh * 2 * hd].view(T, nh, 2 * hd)
            q, gate = qg[..., :hd], qg[..., hd:]
            k = p[:, nh * 2 * hd : nh * 2 * hd + nkv * hd].view(T, nkv, hd)
            v = p[:, nh * 2 * hd + nkv * hd :].view(T, nkv, hd)
            q, k = qk_norm_rope(q, k, cos, sin, m.q_norm.weight, m.k_norm.weight, norm_eps(m.q_norm))
            if rows is not None:
                q_use = q.index_select(0, rows)
                gate = gate.index_select(0, rows)
                kr = key_ranges_dev[:, rows].contiguous()
            else:
                q_use = q
                kr = key_ranges_dev
            if save_chains:
                for nid, (end_pos, spans, res_entry) in save_chains.items():
                    k_parts, v_parts = [], []
                    if res_entry is not None:
                        entry, st = res_entry
                        if isinstance(entry.kv, dict) and i in entry.kv:
                            K0, V0 = entry.kv[i]
                            k_parts.append(K0[:st])
                            v_parts.append(V0[:st])
                        elif (
                            arena is not None
                            and i in getattr(arena, "k_pools", {})
                            and isinstance(entry.kv, dict)
                            and "pages" in entry.kv
                        ):
                            pg = int(plan.page_size)
                            kp_a, vp_a = arena.k_pools[i], arena.v_pools[i]
                            for p_idx, phys_pg in enumerate(entry.kv["pages"]):
                                rem = min(pg, st - p_idx * pg)
                                if rem <= 0:
                                    break
                                k_parts.append(kp_a[phys_pg * pg : phys_pg * pg + rem])
                                v_parts.append(vp_a[phys_pg * pg : phys_pg * pg + rem])
                    for lo, hi in spans:
                        k_parts.append(k[lo:hi])
                        v_parts.append(v[lo:hi])
                    K_s = k_parts[0].clone() if len(k_parts) == 1 else torch.cat(k_parts, dim=0)
                    V_s = v_parts[0].clone() if len(v_parts) == 1 else torch.cat(v_parts, dim=0)
                    saved_out.setdefault(nid, {"pos": end_pos, "states": {}, "kv": {}})["kv"][i] = (K_s, V_s)
            q = q_use

        k_pool = v_pool = pt = None
        if plan.has_cached_span0 and resume_items:
            pg = int(plan.page_size)
            use_arena_pool = (
                arena is not None
                and i in getattr(arena, "k_pools", {})
                and i in getattr(arena, "v_pools", {})
                and all(isinstance(entry.kv, dict) and "pages" in entry.kv for _, entry, _ in resume_items)
            )
            if use_arena_pool:
                k_pool = arena.k_pools[i]
                v_pool = arena.v_pools[i]
                pt = page_table_dev
            else:
                n_pool_pages = (int(page_table_dev.max().item()) + 1) if page_table_dev.numel() else 1
                k_pool = k.new_zeros((n_pool_pages * pg, nkv, hd))
                v_pool = v.new_zeros((n_pool_pages * pg, nkv, hd))
                filled_pages: set[tuple[int, ...]] = set()
                for nid, entry, st in resume_items:
                    nd = plan.nodes[nid]
                    pkey = tuple(nd.cached_pages)
                    if pkey in filled_pages:
                        continue
                    filled_pages.add(pkey)
                    K0, V0 = entry.kv[i]
                    for p_idx, phys_pg in enumerate(nd.cached_pages):
                        src_lo = p_idx * pg
                        src_hi = min(st, src_lo + pg)
                        if src_hi <= src_lo:
                            break
                        dst_lo = phys_pg * pg
                        k_pool[dst_lo : dst_lo + (src_hi - src_lo)].copy_(K0[src_lo:src_hi])
                        v_pool[dst_lo : dst_lo + (src_hi - src_lo)].copy_(V0[src_lo:src_hi])
                pt = page_table_dev

        o = attention_tree(
            q, k, v, kr, scale=m.scaling,
            k_pool=k_pool, v_pool=v_pool, page_table=pt, page_size=int(plan.page_size),
        )
        return mm(gate_out(o, gate), w["o"])

    @torch.inference_mode()
    def forward_tree(
        self,
        plan,
        *,
        resumes: dict | None = None,
        save_nodes: Sequence[int] = (),
        inputs_embeds: torch.Tensor | None = None,
        arena=None,
    ):
        """Single-pass breadth-first prefix-tree forward for --prefix-tree.

        Returns `(final_hidden_at_branch_reads [N_branches, hidden], saved_nodes_dict)`.
        """
        T = int(plan.packed_tokens)
        dev = self.device
        if inputs_embeds is not None:
            if int(inputs_embeds.shape[0]) != T:
                raise ValueError(f"inputs_embeds has {inputs_embeds.shape[0]} rows for TreePlan of {T} tokens")
            h = inputs_embeds.to(device=dev, dtype=self.dtype)
        else:
            ids = torch.as_tensor(plan.input_ids, dtype=torch.long, device=dev)
            h = self.lm.embed_tokens(ids)
        if plan.pos3 is not None:
            pos3 = torch.as_tensor(plan.pos3, dtype=torch.long, device=dev).view(3, 1, T)
        else:
            pos3 = torch.as_tensor(plan.positions, dtype=torch.long, device=dev).view(1, 1, T).expand(3, 1, T)
        cos, sin = self.lm.rotary_emb(h[None], pos3)
        cos, sin = cos[0], sin[0]

        resume_items = [(nid, entry, st) for nid, (entry, st) in (resumes or {}).items()]
        resume_by_nid = {nid: (entry, st) for nid, entry, st in resume_items}
        lay = self._gdn_tree_layout(plan, resume_items, save_nodes, dev)
        key_ranges_dev = torch.as_tensor(plan.key_ranges, dtype=torch.int32, device=dev)
        page_table_dev = torch.as_tensor(plan.page_table, dtype=torch.int32, device=dev)

        # Precompute ancestor stream spans for any node whose KV is being saved into RadixKVArena.
        save_chains: dict[int, tuple[int, list[tuple[int, int]], Any]] = {}
        for nid in save_nodes:
            nd = plan.nodes[nid]
            chain_spans: list[tuple[int, int]] = []
            cur = nd
            res_entry = None
            while True:
                chain_spans.append((cur.stream_lo, cur.stream_hi))
                if cur.parent_id >= 0:
                    cur = plan.nodes[cur.parent_id]
                else:
                    res_entry = resume_by_nid.get(cur.node_id)
                    break
            chain_spans.reverse()
            end_pos = nd.pos_start + (nd.stream_hi - nd.stream_lo)
            save_chains[nid] = (end_pos, chain_spans, res_entry)

        read_rows = torch.tensor(
            [pos for req_reads in plan.branch_read_pos for pos in req_reads],
            dtype=torch.long,
            device=dev,
        )
        saved_out: dict[int, dict] = {}
        top = self.num_layers
        order = self.layer_order(top)
        last = top - 1 if self.layer_types[top - 1] != "linear_attention" and not order[-1][2] else -1

        h = self.stream(h)
        n0 = self.layers[0].input_layernorm
        x = rms(h, n0.weight, norm_eps(n0), self.xdtype)
        start = None
        for p_idx, (i, first_flag, end_flag) in enumerate(order):
            layer = self.layers[i]
            if first_flag:
                start = h
            w = self._w[i]
            if self.layer_types[i] == "linear_attention":
                d = self._gated_delta_tree(layer.linear_attn, w, x, lay, resume_items, saved_out, i)
            else:
                if i == last:
                    d = self._attention_tree_layer(
                        layer.self_attn, w, x, cos, sin, plan, key_ranges_dev, page_table_dev,
                        resume_items, save_chains, saved_out, i, rows=read_rows, arena=arena,
                    )
                    n2 = layer.post_attention_layernorm
                    h, x = add_rms(h.index_select(0, read_rows), d, n2.weight, norm_eps(n2), self.xdtype)
                    h = h + ffn(w, x)
                    return final_norm(self.lm.norm, h), saved_out
                d = self._attention_tree_layer(
                    layer.self_attn, w, x, cos, sin, plan, key_ranges_dev, page_table_dev,
                    resume_items, save_chains, saved_out, i, arena=arena,
                )
            n2 = layer.post_attention_layernorm
            h, x = add_rms(h, d, n2.weight, norm_eps(n2), self.xdtype)
            d = ffn(w, x)
            h, x = self.next_input(h, d, order[p_idx + 1][0] if p_idx + 1 < len(order) else None, start if end_flag else None)
        return final_norm(self.lm.norm, h.index_select(0, read_rows)), saved_out

# SPDX-License-Identifier: Apache-2.0
