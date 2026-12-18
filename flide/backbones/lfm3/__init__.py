"""Packed forward for LFM3 decoders (lfm3; lfm3_vl: LiquidAI's d1-2B, whose pictures go through vision.py; lfm3_omni:
d1-Omni-2B, whose clips go through audio.py as well).

An LFM3 layer is a gated short convolution, full attention or sliding-window attention (fused.py). None keeps a
recurrent state: the attention is flide's Triton kernel over the packed metadata, the convolution gathers each
token's earlier inputs. Besides causal plans it runs attention "set" (formats.base.Plan), the mask d1-2B is trained
with: in the full-attention layers a state reads its questions and each question the state and itself.

LFM3 is not in transformers (its checkpoints ship it as code of their own, which flide does not run): the weights
load into model.py's plain modules, and the config is read from config.json. The output head is the tied embedding.
"""
from __future__ import annotations

import json
from pathlib import Path

import torch

from ... import lora
from ...formats.base import FINAL
from ...kernels import attention as attn_kernel
from ..pack import PackedBatch
from ..base import Backbone
from ..gemma4 import _Meta, window_ranges
from ..load import blank, build, holds_vision, load_into
from .model import Lfm3ForCausalLM, text_config
from .. import quant
from .fused import FusedDecoder
from ..lfm2.fused import conv_prev


class Lfm3(Backbone):
    model_types = ("lfm3", "lfm3_vl", "lfm3_omni")   # lfm3_omni: its speech decoders go unread
    session_states = False   # a resumed prefix would need its saved convolution inputs
    set_attention = True
    chunked_rows = True   # a long prefix runs whole ("set" reads a state both ways), its per-token work in chunks

    @classmethod
    def load(cls, model_dir: str, device: str = "cuda:0", dtype: str = "bfloat16", vision: bool | None = None,
             loader: str = "direct", merge_lora: bool = False, **options) -> "Lfm3":
        """The language model, and an lfm3_vl checkpoint's vision tower and projector (vision.py) and an lfm3_omni
        one's audio encoder and projector (audio.py) unless `vision` is False or its safetensors hold no tower (a
        text-only checkpoint that kept its base model's vision_config). `loader` "direct" reads the safetensors
        straight onto the device (flide.backbones.load), "none" reads no weights (zeros)."""
        raw = json.loads((Path(model_dir) / "config.json").read_text())
        if vision is None:
            vision = "vision_config" in raw and holds_vision(model_dir, loader) is not False
        cfg = text_config(model_dir)
        model = build(Lfm3ForCausalLM, cfg, torch.device(device), getattr(torch, dtype))
        parts = sound = None
        if vision:
            from .vision import Vision, vision_config

            parts = build(Vision, vision_config(model_dir), torch.device(device), getattr(torch, dtype))
            if "audio_encoder_config" in raw:
                from .audio import Audio, audio_config

                sound = build(Audio, audio_config(model_dir), torch.device(device), getattr(torch, dtype))
        media = [m for m in (parts, sound) if m is not None]
        if loader == "none":
            blank(model)
            for m in media:
                blank(m)
        elif loader == "direct":
            load_into(model, model_dir, device, key_map=[(r"^model\.language_model\.", "model.")],
                      skip=("model.vision_tower", "model.multi_modal_projector"), merge=merge_lora)
            for m in media:
                load_into(m, model_dir, device, key_map=[(r"^model\.", "")], skip=("model.language_model",))
        else:
            raise ValueError(f"lfm3: loader {loader!r}; it reads checkpoints with the direct loader only")
        model.eval()
        for m in media:
            m.eval()
        return cls(model, vision=parts, audio=sound, **options)

    def __init__(self, model, cuda_graphs: bool = False, quantize: str | None = None, tp=None, vision=None, audio=None,
                 **_):
        """`quantize` "fp8": the decoder's products to float8 once read (backbones/quant.py); "int8": kept in 16 bits
        until the engine's `calibrate_int8` takes them to int8 smoothed by its calibration requests."""
        if tp is not None and tp[1] > 1:
            raise NotImplementedError("lfm3: tensor parallel is not supported yet")
        self.model = model
        self.lm = model.model
        self.config = model.config
        self.num_layers = self.config.num_hidden_layers
        p0 = next(model.parameters())
        self.device, self.dtype = p0.device, p0.dtype
        self.cuda_graphs = cuda_graphs
        self.vision = vision   # vision.Vision, or None for text alone
        self.vlm = None   # the graphs take no pictures: plans with pictures run packed
        self.image_token = vision.config.image_token_id if vision is not None else None
        self.audio = audio   # audio.Audio, or None
        if audio is not None:
            audio.graphs = cuda_graphs   # its encoder replayed from graphs, a rung of lengths each
        self.audio_token = audio.config.audio_token_id if audio is not None else None
        self._fused = None
        self.decoder()
        quant.check(quantize, self.device, "lfm3")
        if quantize == "fp8":
            self.quantize_fp8()

    def _slots(self) -> list:
        """The fused decoder's products quantization converts (backbones/quant.py): the merged gate and up projection
        and the down projection, an attention layer's merged query, key, value and gate projection (its per-head gate,
        the last rows, stays in 16 bits: one row a head, which also leaves the rest a multiple of 16 rows as float8
        products need) and output projection, a convolution layer's input and output projections (the vision tower
        stays in 16 bits)."""
        mods = []
        for layer in self.lm.layers:
            ff = layer.feed_forward
            m = {"gate_up": [ff.w1, ff.w3], "down": [ff.w2]}
            if layer.is_attention_layer:
                a = layer.self_attn
                m.update({"qkvg": [a.q_proj, a.k_proj, a.v_proj, a.gate_proj], "o": [a.o_proj]})
            else:
                m.update({"in": [layer.conv.in_proj], "out": [layer.conv.out_proj]})
            mods.append(m)
        weights = self.decoder().w
        slots = quant.table(weights, mods)
        for s in slots:
            if s.key[1] == "qkvg":
                s.tail = weights[s.key[0]]["nh"]   # a gate row per query head (the modules' weights may be freed)
        return slots

    def quantize_fp8(self) -> int:
        return quant.fp8(self._slots())

    def calibrate_int8(self, run, alpha: float = 0.75) -> int:
        return quant.calibrate_int8(self._slots(), run, alpha)

    def vision_positions(self, ids, vision):
        """LFM3-VL places every token at its index (no multimodal rotary positions)."""
        return None, 0

    def encode_vision(self, ids: torch.Tensor, h: torch.Tensor, visions: list) -> torch.Tensor:
        """Embeddings with the pictures' and the clips' features in their placeholders; `visions` are the jobs'
        processor outputs (pixel_values, image_grid_thw; input_features, feature_attention_mask), in the order their
        tokens appear."""
        pics = [v for v in visions if "pixel_values" in v]
        if pics:
            feats = [self.vision.features(v["pixel_values"].to(self.device), v["image_grid_thw"]) for v in pics]
            h = self.scatter(ids, h, self.image_token, torch.cat(feats), "image")
        clips = [c for v in visions if "input_features" in v for c in self.audio.split(v)]
        if clips:   # every job's clips at once
            h = self.scatter(ids, h, self.audio_token, self.audio.features(clips), "audio")
        return h

    @staticmethod
    def scatter(ids: torch.Tensor, h: torch.Tensor, token: int, feats: torch.Tensor, what: str) -> torch.Tensor:
        """`feats` into the rows of `h` whose token is `token`, in order."""
        mask = ids == token
        if int(mask.sum()) != feats.shape[0]:
            raise ValueError(f"{int(mask.sum())} {what} tokens for {feats.shape[0]} {what} features")
        return h.masked_scatter(mask[:, None], feats.to(h.dtype))

    def decoder(self):
        if self._fused is None or self._fused.dtype != self.lm.layers[0].feed_forward.w1.weight.dtype:
            self._fused = FusedDecoder(self.lm)
        return self._fused

    def request_graphs(self):
        """CUDA graphs for rounds of requests and for "set" plans (graphs.py), built on first use; None without CUDA
        graphs."""
        if not self.cuda_graphs or self.device.type != "cuda":
            return None
        if getattr(self, "_graphs", None) is None:
            from .graphs import Lfm3Graphs

            self._graphs = Lfm3Graphs(self)
        return self._graphs

    def output_head(self):
        return lora.output_head(self.model.get_output_embeddings())

    @torch.inference_mode()
    def forward(self, b: PackedBatch, pad_to: int | None = None) -> dict:
        if b.ctx is not None or b.resumes or b.marks:
            raise NotImplementedError("lfm3: the session cache is not supported yet")
        if any(j.blocks or j.prefix_two_way for j in b.jobs):
            raise NotImplementedError("lfm3: causal and set attention only")
        if any("pixel_values" in v for v in b.vision) and self.vision is None:
            raise ValueError("this checkpoint was loaded without its vision tower")
        if any("input_features" in v for v in b.vision) and self.audio is None:
            raise ValueError("this checkpoint was loaded without its audio encoder")
        ints = [k for k in b.reads if k is not FINAL]
        tok = (b.job.int(), b.branch.int(), b.positions.int())
        groups = b.attn_runs or attn_kernel.runs(b.key_ranges.cpu().numpy(), by_row=True)
        meta = _Meta(tok, b.key_ranges, groups=groups)
        # the sliding layers' ranges cut to their window (the kernel reads whole key blocks inside exact ranges
        # unmasked), their tiles those of the uncut ranges
        sl_meta = _Meta(tok, window_ranges(b.key_ranges, tok[2], int(self.config.sliding_window or 0)), groups=groups,
                        tiles=b.key_ranges)
        set_meta = None
        if b.set_ranges is not None:
            set_meta = _Meta(tok, b.set_ranges, groups=attn_kernel.runs(b.set_ranges.cpu().numpy(), by_row=True))
        ids = b.input_ids
        emb = self.lm.embed_tokens(ids)
        if b.vision:
            emb = self.encode_vision(ids, emb, b.vision)
        dec = self.decoder()
        T = ids.shape[0]
        prev = conv_prev(T, b.n_prefix_tokens, b.cu_prefix, b.cu_suffix, b.branch, b.branch_job, dec.keep)
        top = self.num_layers if FINAL in b.reads else max(ints, default=0)
        h, res = dec(emb, b.positions, meta, prev, top=top, reads={k: b.reads[k] for k in ints}, set_meta=set_meta,
                     sl_meta=sl_meta, rows=self.prefill_rows)
        if FINAL in b.reads:
            res[FINAL] = dec.final(h[b.reads[FINAL]])
        return res

# SPDX-License-Identifier: Apache-2.0
