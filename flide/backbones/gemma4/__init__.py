"""Packed forward for Gemma 4 decoders (gemma4, gemma4_text, gemma4_unified[_text]: E2B, E4B, 12B, 26B-A4B, 31B).

Gemma 4 has no recurrent layers, so the packed stream needs nothing but attention that knows which tokens see which:
every other step is per token. The decoder runs as the checkpoint's own transformers modules over the stream as one
batch row (per-layer input embeddings, the two rotary tables, keys shared from earlier layers, mixture-of-experts
blocks, sandwich norms: all as transformers computes them), with positions restarting per job, and the attention of
every layer is flide's Triton kernel over the packed metadata ("same job, key in the prefix or in the query's
own branch, key not after the query"; sliding layers add "fewer than `sliding_window` positions back"). The mask
transformers would build is replaced by that metadata, passed where the mask goes.

The output head is the tied embedding; Gemma 4 soft-caps its logits (tanh(x / c) * c), exposed as `logit_softcap`
for families that read rows of the head.

Images and videos, as transformers' Gemma4Model does it: placeholder tokens embed as padding, the vision tower's
features replace them, the per-layer inputs read the padding id there; on the sizes trained with
`use_bidirectional_attention = "vision"` (12B, 31B) the tokens of one image see each other in the sliding layers
(block numbers in the attention metadata), the global layers stay causal.
"""
from __future__ import annotations

import logging
import re

import torch

import numpy as np
import transformers
from transformers import AttentionInterface

from ... import lora
from ...formats.base import FINAL
from ...kernels import attention as attn_kernel
from ..pack import PackedBatch
from ..base import Backbone, stamp_eps
from ..load import holds_vision, read_whole
from .meta import _Meta, vision_runs, window_ranges
from .fused import DENSE_KEYS, FusedDecoder
from .. import quant
from ..quant import Slot
from ...states import KVArena

IMPL = "flide"
# the decoder projections `--quantize fp8` reads straight into float8 (the towers' own layers are not under model.layers)
_FP8_RE = None


def _fp8_target(name: str) -> bool:
    global _FP8_RE
    if _FP8_RE is None:
        _FP8_RE = re.compile(r"^model\.(language_model\.)?layers\.\d+\.(self_attn\.(q_proj|k_proj|v_proj|o_proj)|"
                             r"mlp\.(gate_proj|up_proj|down_proj))\.weight$")
    return bool(_FP8_RE.match(name))


class _Ctx:
    """Prefix keys and values of a packed batch whose prefixes resume from saved states or save their own (as qwen3_5's
    full attention reads them): per layer a context buffer holding every job's whole prefix in order, the saved keys
    before the resume point, the stream's after it. A save keeps a global layer's keys of the whole prefix up to the
    save point, a sliding layer's of the last `window` positions only (all a later query can see). Keys-shared layers
    read the context of the layer they share with."""

    def __init__(self, b: PackedBatch, window: int):
        self.b = b
        self.window = window
        self.shared: dict[str, tuple] = {}

    def keys(self, module, k: torch.Tensor, v: torch.Tensor):
        if module.is_kv_shared_layer:
            return self.shared[module.layer_type]
        b, C, Tp, i = self.b, self.b.ctx, self.b.n_prefix_tokens, module.layer_idx
        # a sliding layer's saves leave older rows unwritten; zeros there, as a query tile can span them
        new = k.new_zeros if module.is_sliding and b.resumes else k.new_empty
        Kc, Vc = new((C["len"],) + k.shape[1:]), new((C["len"],) + v.shape[1:])
        Kc.index_copy_(0, C["index"], k[:Tp])
        Vc.index_copy_(0, C["index"], v[:Tp])
        for j, entry, start in b.resumes:
            K0, V0 = entry.kv[i]
            c = C["start"][j] + start
            Kc[c - K0.shape[0]: c].copy_(K0)
            Vc[c - V0.shape[0]: c].copy_(V0)
        for j, marks in b.marks.items():
            m = max(marks)
            c0 = C["start"][j]
            lo = max(0, m - self.window) if module.is_sliding else 0
            rec = b.saved.setdefault(j, {"states": {m: {}}, "kv": {}})
            if isinstance(rec["kv"], dict):
                rec["kv"][i] = (Kc[c0 + lo: c0 + m].clone(), Vc[c0 + lo: c0 + m].clone())
            else:   # rows of the session store, reserved before the forward (states.ArenaRows)
                rec["kv"].write(i, Kc[c0 + lo: c0 + m], Vc[c0 + lo: c0 + m])
        if module.store_full_length_kv:
            self.shared[module.layer_type] = (Kc, Vc)
        return Kc, Vc


def _attention(module, query, key, value, attention_mask, scaling=None, sliding_window=None, **kwargs):
    """transformers attention interface: [1, H, T, D] in, [1, T, H, D] out."""
    meta = attention_mask
    if not hasattr(meta, "tok") or not hasattr(meta, "R"):
        raise RuntimeError("the flide attention runs only inside flide's packed forward or graphs")
    q = query[0].transpose(0, 1)
    k = key[0].transpose(0, 1).contiguous()
    v = value[0].transpose(0, 1).contiguous()
    cfg = attn_kernel.config(q.device, q.dtype, q.shape[-1])
    k1, v1 = (k, v) if meta.ctx is None else meta.ctx.keys(module, k, v)
    o = attn_kernel.attention(q.contiguous(), k1, v1, k, v, meta.tok, meta.k1, meta.tok, meta.R(cfg),
                              1.0 if scaling is None else scaling, int(sliding_window or 0), cfg)
    return o[None], None


def _register() -> None:
    AttentionInterface.register(IMPL, _attention)


class Gemma4(Backbone):
    model_types = ("gemma4", "gemma4_text", "gemma4_unified", "gemma4_unified_text")
    block_attention = True
    prefix_attention = True   # Plan.attention "prefix": the prefix both ways in the global layers, branches one way

    @classmethod
    def load(cls, model_dir: str, device: str = "cuda:0", dtype: str = "bfloat16", vision: bool | None = None,
             loader: str = "direct", merge_lora: bool = False, no_window: bool = False, **options) -> "Gemma4":
        """Checkpoints with a vision tower load it (`vision` None) unless `vision` is False; then only the decoder
        loads (vision and audio towers stay on disk).
        `loader` "direct" reads the safetensors straight onto the device (flide.backbones.load); "hf" uses
        transformers' from_pretrained (needs accelerate); "none" reads no weights (zeros). `merge_lora`: a LoRA adapter
        merged into the weights as they are read (flide/lora.py). `no_window`: the sliding-window layers read the
        whole range, and in block rounds they read each block whole as the global layers do (a family trained so)."""
        _register()
        config = transformers.AutoConfig.from_pretrained(model_dir, local_files_only=True)
        if vision is None:
            vision = getattr(config, "vision_config", None) is not None and holds_vision(model_dir, loader) is not False
        if config.model_type == "gemma4_text":
            arch, cfg, key_map = transformers.Gemma4ForCausalLM, config, []
        elif vision:
            arch = (transformers.Gemma4UnifiedForConditionalGeneration if config.model_type == "gemma4_unified"
                    else transformers.Gemma4ForConditionalGeneration)
            cfg, key_map = config, ([(r"^model\.vision_embedder\.", "model.embed_vision."),   # transformers' renames
                                     (r"^model\.embed_vision\.embedding_projection",
                                      "model.embed_vision.multimodal_embedder.embedding_projection")]
                                    if config.model_type == "gemma4_unified" else [])
        else:
            arch, cfg = transformers.Gemma4ForCausalLM, config.get_text_config()
            key_map = [(r"^model\.language_model\.", "model.")]
        cfg._attn_implementation = IMPL
        # FP8 of the dense decoder: its projections go to float8 as they are read, so the 16-bit copies never sit
        # on the device (a mixture of experts loads 16 bits, then its experts go to float8: quantize_fp8_experts)
        text = config.get_text_config() if hasattr(config, "get_text_config") else config
        if no_window:
            text.sliding_window = 0
        tp = options.get("tp")
        parallel = tp is not None and tp[1] > 1
        stored = quant.stored_float8(config)
        if stored is not None:   # float8 weights as stored: read as they are (load.py), as Qwen3.5's and Qwen4's are
            if getattr(text, "enable_moe_block", False):
                raise NotImplementedError("gemma4: a float8 mixture-of-experts checkpoint is not read; its 16-bit "
                                          "weights run with --quantize fp8")
            if stored.get("weight_block_size") is not None:
                raise NotImplementedError("gemma4: float8 weights with block scales are not read; float8 with one scale "
                                          "per row or per tensor is")
            if options.get("quantize") == "int8":
                raise ValueError("gemma4: a float8 checkpoint runs with --quantize fp8, not int8")
            if loader == "hf":
                raise ValueError("gemma4: a float8 checkpoint is read by the direct loader")
            options["quantize"] = "fp8"
        if parallel and getattr(text, "enable_moe_block", False):
            raise ValueError("gemma4: a mixture of experts has no tensor parallelism yet")
        if parallel and getattr(config, "quantization_config", None):   # it reads 16 bits, then quantizes them
            raise ValueError("gemma4: tensor parallelism reads 16-bit checkpoints; run a quantized one on one GPU")
        if parallel and loader != "direct":
            raise ValueError("gemma4: tensor parallel reads the safetensors directly (loader 'direct')")
        quant.check(options.get("quantize"), torch.device(device), "gemma4")   # before a float8 read
        lean_fp8 = (options.get("quantize") == "fp8" and not getattr(text, "enable_moe_block", False)
                    and (tp is None or tp[1] <= 1))
        lean = _fp8_target if lean_fp8 else None
        store = {} if lean_fp8 else None
        model = why = None
        if parallel:   # this rank's part of the decoder projections, read alone (tp.py)
            from .tp import read_shard

            model = read_shard(arch, cfg, model_dir, device, dtype, tp, key_map, merge_lora)
        elif loader == "none":
            from ..load import blank, build

            model = build(arch, cfg, torch.device(device), getattr(torch, dtype), lean=lean)
            blank(model, torch.device(device), lean=lean, fp8=store)
        elif loader == "direct":
            from ..load import build, load_into

            try:
                model = build(arch, cfg, torch.device(device), getattr(torch, dtype), lean=lean)
                load_into(model, model_dir, device, key_map=key_map, merge=merge_lora, lean=lean, fp8=store)
            except (ValueError, FileNotFoundError) as exc:
                if stored is not None:   # transformers would read the float8 weights into modules the forward cannot run
                    raise RuntimeError(f"gemma4: float8 checkpoint: direct load failed: {exc}") from exc
                logging.getLogger("flide.load").warning("direct load failed (%s); using transformers", exc)
                model, store, why = None, ({} if lean_fp8 else None), exc
                torch.cuda.empty_cache()
        if model is None:
            store = None   # transformers loads 16 bits; quantize_fp8 converts them after   # transformers maps checkpoint names only for the class the checkpoint was saved from
            # the decoder alone, under the direct read's names, where the checkpoint holds no tower; one with its tower
            # is read whole, under the class it was saved from (a layout without the model. prefix too)
            text_only = config.model_type != "gemma4_text" and not vision and holds_vision(model_dir) is False
            if config.model_type == "gemma4_text" or text_only:
                arch = transformers.Gemma4ForCausalLM
            elif config.model_type == "gemma4_unified":
                arch = transformers.Gemma4UnifiedForConditionalGeneration
            else:
                arch = transformers.Gemma4ForConditionalGeneration
            model = read_whole(arch, model_dir, why, config=cfg if text_only else config, dtype=getattr(torch, dtype),
                               device_map={"": str(device)}, low_cpu_mem_usage=True, attn_implementation=IMPL,
                               **({"key_mapping": dict(key_map)} if text_only else {}))
        if vision:   # flide's attention takes the packed decoder only; the towers keep transformers' own
            for sub in ("vision_config", "audio_config"):
                c = getattr(model.config, sub, None)
                if c is not None:
                    c._attn_implementation = "sdpa"
        model.config.get_text_config()._attn_implementation = IMPL
        model.eval()
        names = {id(m): n for n, m in model.named_modules()}
        return cls(model, fp8_store=(store, names) if store else None, no_window=no_window, **options)

    def __init__(self, model, cuda_graphs: bool = False, quantize: str | None = None, tp=None, fp8_store=None,
                 float32_residual: bool = False, graph_step: int = 0, no_window: bool = False, **_):
        """`float32_residual`: the fused decoder keeps the residual stream in float32 (fused.py). `graph_step`: the
        request graphs' lengths every `graph_step` tokens up to 1024 (graphs.fine_ladder), each timed as it is
        captured and a round replayed at the fastest length a little above its own (GemmaGraphs `pick`), for a model
        whose matrix products cost enough that padding a round to the next length on the default ladder costs more
        than the launches the graph saves."""
        if quantize not in (None, "fp8", "int8"):
            raise ValueError(f"gemma4: unknown quantization {quantize!r}")
        self.tp = tp if tp is not None and tp[1] > 1 else None   # (rank, size): the decoder projections hold its part
        _register()
        self.model = model
        inner = model.model
        self.lm = getattr(inner, "language_model", inner)
        self.config = self.lm.config
        stamp_eps(self.lm, self.config.rms_norm_eps)
        self.config._attn_implementation = IMPL
        self.num_layers = self.config.num_hidden_layers
        p0 = next(model.parameters())
        self.device, self.dtype = p0.device, p0.dtype
        self.logit_softcap = getattr(self.config, "final_logit_softcapping", None)
        self.cuda_graphs = cuda_graphs
        self.float32_residual = bool(float32_residual)
        self.graph_step = int(graph_step or 0)
        self.no_window = bool(no_window)
        top = model.config
        self.vlm = model if hasattr(inner, "get_image_features") else None
        self.placeholders = {i for i in (getattr(top, k, None) for k in ("image_token_id", "video_token_id",
                                                                          "audio_token_id")) if i is not None}
        self.pad_id = self.config.pad_token_id
        # the tokens of one image see each other in the sliding layers (the sizes trained that way)
        self.bidir = getattr(self.config, "use_bidirectional_attention", None) == "vision"
        # mixture-of-experts blocks (26B-A4B) run in the fused decoder in 16 bits (kernels/moe.py), and in float32 as
        # transformers' modules, its loop over the hit experts
        self.moe = bool(getattr(self.config, "enable_moe_block", False))
        if self.moe and self.tp is not None:
            raise ValueError("gemma4: a mixture of experts has no tensor parallelism yet")
        self._experts()
        self._fused = None
        if quantize == "int8":   # 16 bits until the engine's calibrate_int8

            quant.check("int8", self.device, "gemma4")
            if self.moe:
                raise ValueError("gemma4: int8 has no mixture of experts yet (--quantize fp8 quantizes their experts)")
        elif quantize == "fp8":
            if self.moe:   # its routed experts alone, as the Qwen3.5 mixture of experts
                self.quantize_fp8_experts()
            elif fp8_store is not None:   # read as float8 already (load)

                quant.check("fp8", self.device, "gemma4")
                self._fused = FusedDecoder(self.lm, store=fp8_store, float32_residual=self.float32_residual,
                                           reduce=self.tp is not None)
                fp8_store[0].clear()
            else:
                self.quantize_fp8()
        self.decoder()

    def decoder(self):
        """The fused decoder (fused.py) at the weights' current dtype; None for transformers' modules (a mixture of
        experts in float32, whose grouped products would sum in TF32)."""
        if self.moe and self.lm.layers[0].mlp.gate_proj.weight.dtype == torch.float32:
            return None
        if self._fused is None or self._fused.dtype != self.lm.layers[0].mlp.gate_proj.weight.dtype:
            self._fused = FusedDecoder(self.lm, float32_residual=self.float32_residual, reduce=self.tp is not None)
        return self._fused

    @torch.no_grad()
    def quantize_fp8(self) -> int:
        """The dense decoder's matrix products to float8 weights (kernels/fp8.py): the merged qkv and gate/up
        projections, the output projection and the down projection. The token embedding, the norms, the per-layer
        input gate and projection and the output head stay in the model's dtype, and the 16-bit copies of the
        converted weights are freed. Returns the number of weights converted."""
        quant.check("fp8", self.device, "gemma4")
        fused = FusedDecoder(self.lm, float32_residual=self.float32_residual, reduce=self.tp is not None)
        n = quant.fp8(self._slots(fused))
        self._fused = fused
        return n

    def calibrate_int8(self, run, alpha: float = 0.5) -> int:
        """The dense decoder's products to int8 smoothed by the calibration requests `run()` forwards in 16 bits
        (backbones/quant.calibrate_int8). Returns the number converted. `alpha` 0.5: on Gemma 4 E2B (16 rows each of
        multirc, race_all, quality_long) clear flips against a float32 referee were 33, 35, 19, 21, 35 at 0, 0.35, 0.5,
        0.65, 0.75 (bfloat16 transformers 7)."""
        if self.moe:
            raise ValueError("int8: no mixture of experts yet (--quantize fp8 quantizes their experts)")
        return quant.calibrate_int8(self._slots(), run, alpha)

    def _slots(self, fused=None) -> list:
        """The dense decoder's products quantization converts (backbones/quant.py), in the fused decoder's weights
        (`fused`, else the current one): the merged query, key and value projection (a layer sharing another's keys
        and values projects its queries alone), the output projection, the merged gate and up projection and the down
        projection."""
        fused = fused or self.decoder()
        slots = []
        for i, (layer, w) in enumerate(zip(self.lm.layers, fused.w)):
            a, mlp = layer.self_attn, layer.mlp
            qkv = [a.q_proj] + [m for m in (getattr(a, "k_proj", None), getattr(a, "v_proj", None)) if m is not None]
            mods = {"qkv": qkv, "o": [a.o_proj], "gate_up": [mlp.gate_proj, mlp.up_proj], "down": [mlp.down_proj]}
            slots += [Slot((i, k), lambda w=w, k=k: w[k], lambda v, w=w, k=k: w.__setitem__(k, v), modules=mods[k])
                      for k in DENSE_KEYS]
        return slots

    @torch.no_grad()
    def quantize_fp8_experts(self) -> int:
        """A mixture of experts under `--quantize fp8`: its routed experts to float8 with one scale per expert and output
        row (kernels/moe.py), as the Qwen3.5 mixture of experts has them; attention, the dense MLP, the router, the
        embedding and the head keep the model's dtype, which in float8 move the answers more than the experts do. The
        16-bit experts are freed. Returns the number of weights converted."""
        quant.check("fp8", self.device, "gemma4")
        fused = FusedDecoder(self.lm, float32_residual=self.float32_residual, reduce=self.tp is not None)
        n = 0
        for layer, w in zip(self.lm.layers, fused.w):
            if w.get("moe") is not None:
                quant.experts_fp8(w["moe"], layer)   # the layer holds its experts as `experts`
                n += 2
        self._fused = fused
        torch.cuda.empty_cache()
        return n

    def _experts(self) -> str | None:
        """The experts implementation for the current dtype (set on the config the expert modules read)."""
        if not self.moe:
            return None
        want = "grouped_mm" if self.dtype in (torch.bfloat16, torch.float16) else "eager"
        if self.config._experts_implementation != want:
            self.config._experts_implementation = want
        return want

    def vision_positions(self, ids, vision):
        """Gemma 4 places every token at its index (no multimodal rotary positions)."""
        return None, 0

    def vision_graphs(self):
        """The vision tower from CUDA graphs (vision.py), built on first use; None without CUDA graphs, and on the unified
        checkpoints (12B), whose images go through their embed_vision encoder instead of a vision tower."""
        if self.vlm is None or not self.cuda_graphs or self.device.type != "cuda":
            return None
        if not hasattr(self.vlm.model, "vision_tower"):
            return None
        if getattr(self, "_vision_graphs", None) is None:
            from .vision import GemmaVisionGraphs

            self._vision_graphs = GemmaVisionGraphs(self.vlm)
        return self._vision_graphs

    def embed(self, ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """(ids with media placeholders as padding, their embeddings): what the decoder and the per-layer inputs read."""
        mm = torch.isin(ids, torch.tensor(sorted(self.placeholders), device=ids.device))
        llm = torch.where(mm, self.pad_id, ids)
        return llm, self.lm.embed_tokens(llm)

    def encode_vision(self, ids: torch.Tensor, h: torch.Tensor, visions: list, graphs=None) -> torch.Tensor:
        """Embeddings with the vision tower's features in the image and video placeholders; `visions` are the requests'
        processor outputs in the order their tokens appear."""
        inner = self.vlm.model
        top = self.vlm.config
        for pix, pos, token, fn in (("pixel_values", "image_position_ids", top.image_token_id, inner.get_image_features),
                                    ("pixel_values_videos", "video_position_ids", getattr(top, "video_token_id", None),
                                     getattr(inner, "get_video_features", None))):
            items = [v for v in visions if v.get(pix) is not None]
            if not items:
                continue
            feats = []
            for v in items:
                px = v[pix].to(self.device)
                ps = v[pos].to(self.device) if v.get(pos) is not None else None
                if graphs is not None and pix == "pixel_values" and ps is not None:
                    feats.append(graphs(px, ps))
                else:
                    feats.extend(fn(px, ps, return_dict=True).pooler_output)
            feats = torch.cat(feats).to(h.dtype)
            mask = ids == token
            if int(mask.sum()) != feats.shape[0]:
                raise ValueError(f"{int(mask.sum())} placeholder tokens for {feats.shape[0]} vision features")
            h = h.masked_scatter(mask[:, None], feats)
        return h

    def attention_meta(self, tok, ranges, ids: np.ndarray, batch: PackedBatch | None = None) -> dict:
        """transformers' mask mapping for the packed metadata: the global layers causal, the sliding layers cut to
        their window and also letting the tokens of one image see each other on the sizes trained so (their key
        ranges are widened to the end of the image in place). A batch with sessions reads prefix keys from a context
        buffer."""
        if batch is not None and any(j.blocks or j.prefix_two_way for j in batch.jobs):
            return self._block_meta(tok, ranges, batch, ids)
        ctx = k1 = None
        if batch is not None and batch.ctx is not None:
            ctx, k1 = _Ctx(batch, self.config.sliding_window or 0), batch.ctx["meta"]
        sl_tok, full_ranges, sl_k1 = tok, ranges, k1
        if self.bidir:
            runs = vision_runs(ids, self.placeholders)
            if runs:
                blk = np.full(ids.shape[0], -1, np.int32)
                r = ranges.cpu().numpy().copy()
                if ctx is None:
                    for k, (a, e) in enumerate(runs):
                        blk[a:e] = k
                        r[a:e, 1] = np.maximum(r[a:e, 1], e)
                else:   # a picture's prefix keys come from the context buffer (another request of the micro-batch
                    # resumes or saves a session): its range ends at the picture's last key there, and the buffer's
                    # keys carry the picture's block number
                    index, branch = batch.ctx["index"].cpu().numpy(), tok[1].cpu().numpy()
                    cblk = np.full(batch.ctx["len"], -1, np.int32)
                    for k, (a, e) in enumerate(runs):
                        if branch[a] >= 0 or e > index.shape[0]:
                            raise ValueError("gemma4 reads pictures in prefixes only")
                        blk[a:e] = k
                        cblk[index[a:e]] = k
                        r[a:e, 1] = np.maximum(r[a:e, 1], r[e - 1, 1])
                    sl_k1 = tuple(k1) + (torch.from_numpy(cblk).to(ranges.device),)
                ranges = torch.from_numpy(r).to(ranges.device)
                sl_tok = tuple(tok) + (torch.from_numpy(blk).to(ranges.device),)
        sl_ranges = window_ranges(ranges, tok[2], self.config.sliding_window or 0)
        groups = batch.attn_runs if batch is not None and batch.attn_runs else attn_kernel.runs(
            full_ranges.cpu().numpy(), by_row=True)
        return {"full_attention": _Meta(tok, full_ranges, k1, ctx, groups),
                "sliding_attention": _Meta(sl_tok, sl_ranges, sl_k1, ctx, groups, tiles=full_ranges)}

    def _block_meta(self, tok, ranges, batch: PackedBatch, ids: np.ndarray | None = None) -> dict:
        """Block and prefix attention (formats.base.Plan): the global layers see every block whole, from the batch's key
        ranges and a block number per token (a block job's prefix 0 and its branches 1; a prefix job's prefix 0 and its
        branches -1, which pack's ranges keep one way; every other token -1); the sliding layers read the same queries
        causally, cut to their window, the tokens of one image also seeing each other on the sizes trained so (their
        causal ends widened to the end of the image, a block number per image), or (`no_window`) as the global layers
        do. No sessions."""
        if batch.ctx is not None:
            raise ValueError("block and prefix attention on gemma4 take no session states")
        job, branch, qpos = tok
        jl = job.long()
        isblk = torch.tensor([j.blocks for j in batch.jobs], device=job.device)[jl]
        istwo = torch.tensor([j.prefix_two_way for j in batch.jobs], device=job.device)[jl]
        blk = torch.where(isblk, (branch >= 0).int(), torch.where(istwo & (branch < 0), 0, -1)).to(torch.int32)
        causal = ranges.clone()
        idx = torch.arange(ranges.shape[0], device=ranges.device, dtype=ranges.dtype)
        causal[:, 1] = torch.where(branch < 0, torch.minimum(ranges[:, 1], ranges[:, 0] + qpos.to(ranges.dtype) + 1),
                                   ranges[:, 1])
        causal[:, 3] = torch.where(branch >= 0, torch.minimum(ranges[:, 3], idx + 1), ranges[:, 3])
        sl_tok = tok
        runs = vision_runs(ids, self.placeholders) if self.bidir and batch.vision and not self.no_window else []
        if runs:
            img = np.full(ids.shape[0], -1, np.int32)
            end = np.zeros(ids.shape[0], np.int32)
            for k, (a, e) in enumerate(runs):
                img[a:e] = k
                end[a:e] = e
            end = torch.from_numpy(end).to(ranges.device, ranges.dtype)
            causal[:, 1] = torch.where(branch < 0, torch.maximum(causal[:, 1], end), causal[:, 1])
            causal[:, 3] = torch.where(branch >= 0, torch.maximum(causal[:, 3], end), causal[:, 3])
            sl_tok = tuple(tok) + (torch.from_numpy(img).to(ranges.device),)
        groups = batch.attn_runs or attn_kernel.runs(ranges.cpu().numpy(), by_row=True)
        full = _Meta(tuple(tok) + (blk,), ranges, None, None, groups)
        return {"full_attention": full,
                "sliding_attention": full if self.no_window else
                _Meta(sl_tok, window_ranges(causal, qpos, self.config.sliding_window or 0), None, None, groups,
                      tiles=causal)}

    def session_rows(self, mark: int) -> dict:
        """Rows of the session store a state saved at `mark` takes, per layer kind: a full layer keeps every position
        before it, a sliding layer the last `sliding_window` (as _Ctx saves them)."""
        w = int(self.config.sliding_window or 0)
        return {"full": mark, "sliding": mark - max(0, mark - w)}

    def kv_arena(self, nbytes: int):
        """The session cache's store (states.KVArena) in `nbytes`: every layer that keeps keys and values of
        its own, as a row of its kind, the bytes split so a state saved at twice the window fills both pools alike."""
        layers = {}
        for i, layer in enumerate(self.lm.layers):
            a = layer.self_attn
            if a.is_kv_shared_layer:
                continue
            shape = (self.config.num_attention_heads // a.num_key_value_groups, a.head_dim)
            layers[i] = ("sliding" if a.is_sliding else "full", shape, shape)
        elem = torch.empty(0, dtype=self.dtype).element_size()
        row = {}
        for kind, ks, vs in layers.values():
            row[kind] = row.get(kind, 0) + 2 * ks[0] * ks[1] * elem
        need = self.session_rows(2 * max(1, int(self.config.sliding_window or 0)))
        size = {k: need[k] * row[k] for k in row}
        total = sum(size.values())
        return KVArena(layers, nbytes, self.device, self.dtype, {k: s / total for k, s in size.items()})

    def request_graphs(self):
        """CUDA graphs for one request at a time (graphs.py), built on first use; None without CUDA graphs."""
        if not self.cuda_graphs or self.device.type != "cuda" or self._experts() == "eager":
            return None
        if getattr(self, "_graphs", None) is None:
            from .graphs import LADDER, GemmaGraphs, fine_ladder

            self._graphs = (GemmaGraphs(self, ladder=fine_ladder(self.graph_step), pick=1024) if self.graph_step
                            else GemmaGraphs(self, ladder=LADDER))
        return self._graphs

    def output_head(self):
        return lora.output_head(self.model.get_output_embeddings())

    @torch.inference_mode()
    def forward(self, b: PackedBatch, pad_to: int | None = None) -> dict:
        if b.vision and self.vlm is None:
            raise ValueError("this checkpoint was loaded without its vision tower")
        self._experts()
        ints = [k for k in b.reads if k is not FINAL]
        need_hidden = bool(ints)
        tok = (b.job.int(), b.branch.int(), b.positions.int())
        ids = b.input_ids
        masks = self.attention_meta(tok, b.key_ranges, ids.cpu().numpy(), b)
        llm, emb = self.embed(ids)
        if b.vision:
            emb = self.encode_vision(ids, emb, b.vision)
        dec = self.decoder()
        if dec is not None:
            top = self.num_layers if FINAL in b.reads else max(ints, default=0)
            rows = (b.reads[FINAL] if not ints and FINAL in b.reads and masks["full_attention"].ctx is None
                    else None)
            h, res = dec(emb, llm, b.positions, masks, top=top, reads={k: b.reads[k] for k in ints}, rows=rows)
            if FINAL in b.reads:
                res[FINAL] = dec.final(h if rows is not None else h[b.reads[FINAL]])
            return res
        pli = self.lm.get_per_layer_inputs(llm[None], None) if self.config.hidden_size_per_layer_input else None
        out = self.lm(inputs_embeds=emb[None], per_layer_inputs=pli, position_ids=b.positions[None],
                      attention_mask=masks, use_cache=False, output_hidden_states=need_hidden, return_dict=True)
        res = {}
        if need_hidden:
            hs = out.hidden_states          # embeddings, then after every layer (the last before the final norm)
            for k in ints:
                res[k] = hs[k][0, b.reads[k]]
        if FINAL in b.reads:
            res[FINAL] = out.last_hidden_state[0, b.reads[FINAL]]
        return res

# SPDX-License-Identifier: Apache-2.0
