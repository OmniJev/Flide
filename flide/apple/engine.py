"""The MLX engine: the Engine of runtime/engine.py on a Mac's GPU, for the families and the server unchanged.

A request's plan runs as on a GPU: its state (the prefix) once, in chunks, then its questions end to end in one stream
from the prefix's keys, values and recurrent states (stream.Stack, which qwen35 and lfm2 build on). The hidden states its reads name come back to the
host, and the family's heads (torch, on the CPU, in float32) turn them into outputs, so a family's code is the same
on every device. Rounds take their plans one after another.

For GLiDE, Qwen3.5 alone runs empty-prefix plans under attention "blocks" (each prompt reads both ways in full
attention; DeltaNet stays causal) and repeats the checkpoint's "midloop" layers (stream.Midloop).

LFM3 (d1-2B) runs its plans under attention "set" instead: each sequence, a state and its questions, whole
(lfm3.Model.whole). A family may bring a decoder of its own for a Mac, the module an entry point of the
`flide.apple.backbones` group names under the checkpoint's model type (as backbones/qwen35.py: `Config`,
`checkpoint_bytes`, `load`); one with `embed_media` takes the media inside a plan's branches (formats.base.Plan.
branch_media), its rows written over the branch's spans in the stream. Not on a Mac yet: images, other attention, LoRA
adapters, the session cache, CUDA graphs and the batch-invariant products; each is refused at load or per request with
what to do instead."""
from __future__ import annotations

import logging
import random
import time
from importlib.metadata import entry_points
from pathlib import Path
from typing import Any, Sequence

import mlx.core as mx
import numpy as np
import torch
from safetensors import safe_open

from .. import formats, lora
from ..backbones.load import checkpoint_files
from ..formats.base import FINAL, Plan, Read, check_branch_media, check_limits, rooted
from ..formats.checkpoint import model_config, resolve_model
from . import default_dtype
from .backbones import lfm2, lfm3, qwen35
from .stream import CHUNK, Midloop, Prefix

log = logging.getLogger("flide.engine")

DTYPES = ("bfloat16", "float16", "float32")   # float32: the referee
BUDGET = 16384   # tokens a server round takes (the batcher's cap), the default without --budget
MASK_CELLS = 2 ** 26   # attention mask cells (queries x keys) a question stream holds: bounds its tokens past a long prefix
GROUP = "flide.apple.backbones"   # a family's own decoder on a Mac, by model type (the module's docstring)


class HeadRows:
    """The output head's weight as the families' heads read it (`index_select` of their label rows), the rows read
    from the checkpoint's safetensors one by one instead of the whole vocabulary."""

    def __init__(self, path: str, key: str):
        self.path, self.key = path, key
        self.device = torch.device("cpu")

    def detach(self):
        return self

    def index_select(self, dim: int, idx):
        assert dim == 0
        with safe_open(self.path, framework="pt") as f:
            sl = f.get_slice(self.key)
            return torch.cat([sl[i: i + 1] for i in idx.tolist()])


class Backbone:
    """What the families see of the model: the output head, the device their heads compute on (the CPU) and its dtype."""

    logit_softcap = None

    def __init__(self, model, model_dir: str, tied: bool):
        self.model = model
        self.num_layers = len(model.layers)
        self.device = torch.device("cpu")
        self.dtype = torch.float32
        self._dir, self._tied = model_dir, tied

    def output_head(self):
        want = ("model.language_model.embed_tokens.weight", "model.embed_tokens.weight") if self._tied \
            else ("lm_head.weight",)
        for f in checkpoint_files(self._dir):
            with safe_open(str(f), framework="pt") as h:
                keys = set(h.keys())
            for k in want:
                if k in keys:
                    return HeadRows(str(f), k), None
        raise ValueError(f"{self._dir}: no output head ({' or '.join(want)})")


def _family_arch(kind: str):
    """The decoder module a family brings for model type `kind` (GROUP), None without one."""
    for ep in entry_points(group=GROUP):
        if ep.name == kind:
            return ep.load()
    return None


def _text_only(family):
    """The family with requests that carry media refused before they are planned (a 422 that says why), since the
    MLX engine has no vision tower yet."""
    def plan(self, request, **options):
        if any(getattr(request, k, None) for k in ("images", "media", "video", "videos")):
            raise ValueError("images and video: flide reads text only on a Mac so far")
        return family.plan(self, request, **options)

    return type(family.__name__, (family,), {"plan": plan, "__module__": family.__module__,
                                              "__doc__": family.__doc__})


class Engine:
    """A checkpoint loaded on a Mac's GPU with its model family (runtime/engine.Engine's interface)."""

    def __init__(self, model: str, format: str | None = None, device: str = "mlx", dtype: str | None = None,
                 budget: int | None = None, backbone_options: dict | None = None, capture: bool | int = 4096,
                 session_cache_gb: float = 0.0, session_min_tokens: int | None = None, batch_invariant: bool = False,
                 adapters=None, share=None, adapter: str | None = None, prefill_chunk: int = 0,
                 stream_cache_gb: float = 2.0, experimental_prefix_tree: bool = False, session_mark_dtype: str = "fp32",
                 **format_options):
        # stream_cache_gb: the CUDA engine's room for live streams, which a Mac does not run (refused per request);
        # session_mark_dtype: the prefix tree's save points, with the tree refused here
        refused = [what for on, what in (
            (batch_invariant, "--batch-invariant"), (adapters is not None or share is not None, "LoRA adapters"),
            (session_cache_gb == "auto" or (session_cache_gb or 0) > 0, "the session cache"),
            (int((backbone_options or {}).get("tp", 1) or 1) > 1, "tensor parallel"),
            (bool(prefill_chunk), "--prefill-chunk"), (experimental_prefix_tree, "--prefix-tree")) if on]
        if refused:
            raise ValueError(f"on a Mac (device mlx), flide does not run {', '.join(refused)} yet")
        quantize = (backbone_options or {}).get("quantize")
        if quantize not in (None, "int8"):
            raise ValueError(f"--quantize {quantize}: on a Mac, int8 (8-bit weights) only")
        dtype = dtype or default_dtype(quantize)
        if dtype not in DTYPES:
            raise ValueError(f"--dtype {dtype}: on a Mac, bfloat16, float16 or float32")
        t0 = time.perf_counter()
        self.adapter, self._slots, self.sessions, self.eager_tokens = None, None, None, None
        self.model_dir = resolve_model(model)
        if (Path(self.model_dir) / lora.SUB / lora.CONFIG).is_file():   # an adapter runs from its view (lora.view)
            raise ValueError(f"{model} is a LoRA adapter, which flide does not run on a Mac yet")
        config = model_config(self.model_dir)
        quant = getattr(config, "quantization_config", None)
        if quant:
            method = quant.get("quant_method", "") if isinstance(quant, dict) else getattr(quant, "quant_method", "")
            raise ValueError(f"{model} stores quantized weights ({method}), which flide does not run on a Mac yet")
        family = formats.detect(self.model_dir, config, format)
        run_dir = family.run_dir(self.model_dir)
        if run_dir != self.model_dir:
            self.model_dir, config = run_dir, model_config(run_dir)
            if (Path(run_dir) / lora.SUB / lora.CONFIG).is_file():
                raise ValueError(f"the {family.name} release runs a LoRA adapter beside its weights, which "
                                 "flide does not run on a Mac yet")
        text = config.get_text_config() if hasattr(config, "get_text_config") else config
        kind = getattr(config, "model_type", "")
        if kind in ("qwen3_5", "qwen3_5_text") and not getattr(text, "num_experts", 0):
            arch = qwen35
        elif kind in ("lfm2", "lfm2_vl"):
            arch = lfm2
        elif kind in ("lfm3", "lfm3_vl", "lfm3_omni"):
            arch = lfm3
        elif (arch := _family_arch(kind)) is None:
            raise ValueError(f"{self.model_dir} is {kind}{' (MoE)' if getattr(text, 'num_experts', 0) else ''}; on a "
                             "Mac flide runs Qwen3.5 dense models (0.8B to 27B), LFM2 and LFM3 (d1) so far")
        if family.backbones and kind not in family.backbones:
            raise ValueError(f"format {family.name!r} runs on {family.backbones}, {self.model_dir} is {kind}")
        if family.merge_lora:
            raise ValueError(f"the {family.name} release merges a LoRA adapter, which flide does not run on a Mac yet")
        self.format = _text_only(family)(self.model_dir, **format_options)
        self.blocks_ok = arch is qwen35
        attention = getattr(self.format, "attention", "causal")
        if attention != "causal" and not (self.blocks_ok and attention == "blocks"):
            raise ValueError(f"attention {attention!r} is not run on a Mac yet for this model")
        midloop = getattr(self.format, "midloop", None)
        if midloop:
            if arch is not qwen35:
                raise ValueError(f"{self.model_dir}: midloop on a Mac requires Qwen3.5")
            midloop = Midloop.parse(midloop, text.num_hidden_layers)
        bits = 8 if quantize == "int8" else None
        eight = getattr(arch, "EIGHT_BIT", True)   # whether the decoder module reads 8-bit weights
        if bits and not eight:
            raise ValueError(f"--quantize int8: {kind} runs in 16 bits on a Mac")
        need = arch.checkpoint_bytes(self.model_dir) * (0.53 if bits else 1.0)
        if mx.metal.is_available():
            room = mx.device_info()["max_recommended_working_set_size"]
            if need + 1.5 * 2 ** 30 > 0.9 * room:
                hint = "a smaller model" if bits or not eight else "--quantize int8 (8-bit weights) or a smaller model"
                raise ValueError(f"{self.model_dir} needs about {need / 2 ** 30:.1f} GiB for its weights and this Mac's "
                                 f"GPU can use {room / 2 ** 30:.1f} GiB: use {hint}")
            # MLX's own limit is 1.5x the GPU's working set, past which a Mac swaps instead of failing
            mx.set_memory_limit(int(room))
            mx.set_cache_limit(int(room // 4))
        self.dtype = dtype
        model_mx = arch.load(self.model_dir, config, dtype=getattr(mx, dtype), bits=bits)
        if midloop:
            model_mx.midloop = midloop
        self.backbone = Backbone(model_mx, self.model_dir, arch.Config.of(config).tied)
        self.heads = self.format.load_heads(self.backbone)
        self.budget = budget or BUDGET
        self._budget_given = budget is not None
        self.warmup()
        log.info("loaded %s as %s on %s in %.1fs (MLX %s, %s%s, %.1f GiB)", self.model_dir, family.name, kind,
                 time.perf_counter() - t0, mx.__version__, dtype, ", 8-bit weights" if bits else "",
                 mx.get_active_memory() / 2 ** 30)

    # ---- the forward of one plan ------------------------------------------------------------------

    def _check(self, plan: Plan) -> None:
        if plan.vision is not None:
            raise ValueError("images: flide reads no images on a Mac so far")
        if plan.stream is not None:
            raise ValueError("live streams: not on a Mac so far")
        if plan.branch_media is not None:
            if not hasattr(self.backbone.model, "embed_media"):
                raise ValueError("media: on a Mac this model reads text only")
            check_branch_media(plan)
        whole = hasattr(self.backbone.model, "whole")   # a backbone that runs "set" sequences whole (lfm3)
        supported = self.blocks_ok if plan.attention == "blocks" else plan.attention == ("set" if whole else "causal")
        if getattr(self.backbone.model, "midloop", None) and plan.prefix:
            raise ValueError("midloop on a Mac requires an empty prefix")
        if plan.attention == "blocks" and plan.prefix:
            raise ValueError("block attention on a Mac requires an empty prefix")
        if not supported or plan.positions is not None or plan.offset:
            raise ValueError(f"attention {plan.attention!r} is not run on a Mac yet for this model")

    def _chunks(self, plan: Plan) -> list[list[int]]:
        """Branches of a plan cut into question streams of at most stream.CHUNK tokens, fewer past a long prefix so
        the stream's attention mask stays within MASK_CELLS (a branch longer than that runs alone)."""
        P = len(plan.prefix)
        out, cur, n = [], [], 0
        for b, s in enumerate(plan.suffixes):
            m = n + len(s)
            if cur and (m > CHUNK or m * (P + m) > MASK_CELLS):
                out.append(cur)
                cur, m = [], len(s)
            cur.append(b)
            n = m
        if cur:
            out.append(cur)
        return out

    def _media(self, plan: Plan) -> list:
        """Per branch, the rows of its media inside the branch (formats.base.Plan.branch_media) or None: every
        branch's values embedded in one call, so values the branches share are read once."""
        out = [None] * len(plan.suffixes)
        if plan.branch_media is None:
            return out
        have = [b for b, e in enumerate(plan.branch_media) if e is not None]
        counts = [sum(n for _, n in plan.branch_media[b][0]) for b in have]
        rows = self.backbone.model.embed_media([plan.branch_media[b][1] for b in have]) if have else None
        if have and rows.shape[0] != sum(counts):
            raise ValueError(f"media inside branches: {rows.shape[0]} rows for spans of {sum(counts)}")
        at = 0
        for b, n in zip(have, counts):
            out[b] = rows[at: at + n]
            at += n
        return out

    def _run(self, plan: Plan) -> list:
        """Head outputs of one plan: per branch, per read, a row per position (lists of floats)."""
        self._check(plan)
        if plan.attention == "set":
            return self._run_set(plan)
        plan = self._rooted(plan)
        model = self.backbone.model
        P = len(plan.prefix)
        # a read's positions index its branch, the prefix and then its suffix (backbones/pack.py), negative from the end
        where: dict = {}
        ptaps: dict = {}
        for b, s in enumerate(plan.suffixes):
            for r, read in enumerate(plan.branch_reads(b)):
                pos = [P + len(s) + p if p < 0 else p for p in read.positions]
                if not all(0 <= p < P + len(s) for p in pos):
                    raise ValueError(f"a read at {read.positions} falls outside its branch of {P + len(s)} tokens")
                key = FINAL if read.layer is FINAL else int(read.layer)
                where[b, r] = (key, pos)
                ptaps.setdefault(key, set()).update(p for p in pos if p < P)
        ptaps = {k: sorted(v) for k, v in ptaps.items() if v}
        prefix = model.prefix(plan.prefix, ptaps) if plan.prefix else Prefix(0, [None] * len(model.layers))
        if prefix.rows:
            mx.eval(list(prefix.rows.values()))
        prows = {k: torch.from_numpy(np.array(v.astype(mx.float32))) for k, v in prefix.rows.items()}
        pidx = {k: {p: i for i, p in enumerate(v)} for k, v in ptaps.items()}
        media = self._media(plan)
        out: list[Any] = [None] * len(plan.suffixes)
        for chunk in self._chunks(plan):
            taps: dict = {}
            owners = []
            at = 0
            where_media, rows_media = [], []
            for b in chunk:
                s = plan.suffixes[b]
                if media[b] is not None:
                    where_media += [at + a + j for a, n in plan.branch_media[b][0] for j in range(n)]
                    rows_media.append(media[b])
                reads = plan.branch_reads(b)
                out[b] = [None] * len(reads)
                for r in range(len(reads)):
                    key, pos = where[b, r]
                    lst = taps.setdefault(key, [])
                    # per position: ("p", row of the prefix's rows) or ("s", row of the stream's)
                    src = [("p", pidx[key][p]) if p < P else ("s", len(lst) + sum(q >= P for q in pos[:j]))
                           for j, p in enumerate(pos)]
                    owners.append((b, r, key, src))
                    lst.extend(at + p - P for p in pos if p >= P)
                at += len(s)
            taps = {k: v for k, v in taps.items() if v}
            put = (mx.array(where_media), mx.concatenate(rows_media)) if rows_media else None
            hidden = model.stream(prefix, [plan.suffixes[b] for b in chunk], taps,
                                  bidirectional=(plan.attention == "blocks"), media=put) if taps else {}
            mx.eval(list(hidden.values()))
            rows = {k: torch.from_numpy(np.array(v.astype(mx.float32))) for k, v in hidden.items()}
            for b, r, key, src in owners:
                if all(w == "s" for w, _ in src) and src:
                    h = rows[key][src[0][1]: src[0][1] + len(src)]
                else:
                    h = torch.stack([(prows if w == "p" else rows)[key][i] for w, i in src])
                head = plan.branch_reads(b)[r].head
                y = self.heads[head](h) if head is not None else h
                out[b][r] = y if getattr(self.heads.get(head), "on_device", False) else y.tolist()
        return out

    def _run_set(self, plan: Plan) -> list:
        """Head outputs of a plan under attention "set": each sequence, a state and its questions, run whole."""
        out: list[Any] = []
        for b, s in enumerate(plan.suffixes):
            if len(s) ** 2 > MASK_CELLS:
                raise ValueError(f"a sequence of {len(s)} tokens is longer than a Mac runs under set attention")
            reads = plan.branch_reads(b)
            taps: dict = {}
            owners = []
            for r, read in enumerate(reads):
                pos = [len(s) + p if p < 0 else p for p in read.positions]
                if not all(0 <= p < len(s) for p in pos):
                    raise ValueError(f"a read at {read.positions} falls outside its sequence of {len(s)} tokens")
                key = FINAL if read.layer is FINAL else int(read.layer)
                lst = taps.setdefault(key, [])
                owners.append((r, key, len(lst), len(pos)))
                lst.extend(pos)
            hidden = self.backbone.model.whole(s, plan.segments[b], taps)
            mx.eval(list(hidden.values()))
            rows = {k: torch.from_numpy(np.array(v.astype(mx.float32))) for k, v in hidden.items()}
            got = []
            for r, key, at, n in owners:
                head = reads[r].head
                y = self.heads[head](rows[key][at: at + n]) if head is not None else rows[key][at: at + n]
                got.append(y if getattr(self.heads.get(head), "on_device", False) else y.tolist())
            out.append(got)
        return out

    # ---- runtime/engine.Engine's interface --------------------------------------------------------

    def run_plans(self, plans: Sequence[Plan | None], budget: int | None = None, log_fn=None, warmup: int = 0,
                  _merge: bool = True) -> tuple[list, dict]:
        """Head outputs for every plan, `out[plan][branch][read]`, one plan after another."""
        t0 = time.perf_counter()
        outs = [None if p is None else self._run(p) for p in plans]
        tokens = sum(p.tokens for p in plans if p is not None)
        return outs, {"tokens": tokens, "micro_batches": sum(p is not None for p in plans),
                      "forward_s": time.perf_counter() - t0}

    def forward(self, plans: Sequence[Plan], mode: str = "graphs") -> tuple[list, list[str]]:
        outs, paths = self.forward_collect(self.forward_launch(plans, mode))
        for out in outs:
            if isinstance(out, Exception):
                raise out
        return outs, paths

    def forward_launch(self, plans: Sequence[Plan], mode: str = "graphs"):
        """The plans one after another, each failing alone: the batcher answers an exception in a plan's place with
        that error, and the other requests of the round go on."""
        outs = []
        for plan in plans:
            try:
                outs.append(self._run(plan))
            except Exception as exc:
                log.exception("a request of the round failed")
                outs.append(exc)
        return outs, ["mlx"] * len(plans)

    def forward_collect(self, launched) -> tuple[list, list[str]]:
        return launched

    def _rooted(self, plan: Plan) -> Plan:
        return plan if getattr(self.backbone.model, "midloop", None) else rooted(plan)

    def cost(self, plan: Plan) -> int:
        return self._rooted(plan).tokens

    def flush_caches(self) -> None:
        """/flush_cache: nothing to empty, as this engine keeps no session cache or streams yet."""

    def warmup(self) -> None:
        """One small plan, so the kernels compile before the first request."""
        t0 = time.perf_counter()
        rng = random.Random(0)
        tok = lambda n: [rng.randrange(100, 30000) for _ in range(n)]
        if hasattr(self.backbone.model, "whole"):   # "set": one sequence, a state and two questions
            self.run_plans([Plan([], [tok(300)], [(Read(None, positions=(249, 299)),)], attention="set",
                                 segments=[(200, 250, 300)])])
        elif getattr(self.backbone.model, "midloop", None):
            attention = getattr(self.format, "attention", "causal")
            self.run_plans([Plan([], [tok(40), tok(25)], (Read(None),), attention=attention)])
        else:
            self.run_plans([Plan(tok(300), [tok(40), tok(25), tok(60)], (Read(None),)),
                            Plan([], [tok(20)], (Read(None),))])
        log.info("warmed up in %.1fs", time.perf_counter() - t0)

    def decide(self, request, **options):
        """Answer one request: (the response, the server's record of it), as runtime/engine.Engine.decide."""
        t0 = time.perf_counter()
        check_limits(self.format, request)
        plan = self.format.plan(request, **options)
        t1 = time.perf_counter()
        branches = self.run_plans([plan])[0][0]
        while (nxt := self.format.follow_up(request, plan, branches, **options)) is not None:
            plan = nxt
            branches = self.run_plans([plan])[0][0]
        t2 = time.perf_counter()
        response, meta = self.format.finish(request, plan, branches, **options)
        meta["timing"] = {"plan_s": t1 - t0, "forward_s": t2 - t1, "total_s": time.perf_counter() - t0}
        meta["path"] = "mlx"
        return response, meta

# SPDX-License-Identifier: Apache-2.0
