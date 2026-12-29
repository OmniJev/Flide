"""Engine: a checkpoint, its family and its backbone, and the packed forward between them."""
from __future__ import annotations

import contextlib
import dataclasses
import functools
import gc
import json
import logging
import random
import threading
import time
from importlib.resources import files
from pathlib import Path
from typing import Any, Callable, NamedTuple, Sequence

import torch

from .. import backbones, formats, lora, platforms, settings
from ..formats.base import FINAL, Plan, Read, check_branch_media, check_limits, rooted as _rooted
from ..formats.checkpoint import FileConfig, model_config, resolve_model
from ..backbones.pack import Job, pack
from ..backbones import quant
from .env import async_copies, check_cuda, check_torch, copies_done, empty_cache, synchronize, torch_fix
from .schedule import group as group_pieces, schedule, split_plan
from ..kernels import gpu, launcher
from . import kcache
from ..formats.schema import SystemOneRequest
from .merge import MERGE_MIN_TOKENS, group, shared_starts, split
from .session import Entry, auto_bytes, chain, reserve
from ..states import SessionItem

log = logging.getLogger("flide.engine")


# rotary settings whose tables transformers recomputes from the largest position id of each forward
LENGTH_ROPE = ("dynamic", "longrope")


def refuse_length_rope(config) -> None:
    """Dynamic NTK and LongRoPE pick their rotary tables from the longest position of the forward. A packed round holds
    several requests, so a short request's answers would change with the longer requests beside it: refused at load."""
    text = config.get_text_config() if hasattr(config, "get_text_config") else config
    found = set()
    for name in ("rope_parameters", "rope_scaling"):
        p = getattr(text, name, None)
        if not isinstance(p, dict):
            continue
        for g in [p] + [v for v in p.values() if isinstance(v, dict)]:   # one setting, or one per layer type
            kind = str(g.get("rope_type") or g.get("type") or "")
            if any(t in kind for t in LENGTH_ROPE):
                found.add(kind)
    if found:
        raise ValueError(f"rotary scaling {', '.join(sorted(found))} is not supported: its tables follow the longest "
                         "request of a batch, so answers would depend on the other requests")


def refuse_quantization(config, where: str) -> None:
    """The loader (backbones/load.py) reads 16-bit weights and float8 ones with their scales (quant_method fp8, or
    compressed-tensors float-quantized at 8 bits). A checkpoint stored any other way (4-bit packs such as NVFP4, NF4
    and MLX, GPTQ, AWQ, int8 with scales) is refused before a weight is read, with what it is."""
    for q in quant.configs(config):
        if quant.float8(q):
            continue
        method, fmt = str(q.get("quant_method") or ""), q.get("format")
        kind = (method + (f" {fmt}" if fmt else "") if method else
                f"MLX {q.get('bits')}-bit" if "bits" in q and "group_size" in q else "an unnamed quantization")
        raise ValueError(f"{where}: its weights are stored as {kind}, which flide does not read: it reads "
                         "16-bit and float8 checkpoints")


SMALL_CARD = 25 * 2 ** 30


def default_budget(total_bytes: int) -> int:
    """Tokens per micro-batch when the caller names none: 65536, and 16384 on a card of 24 GB or less, where a 9B
    model's 65536-token micro-batch does not fit beside its weights. `total_bytes` 0 (no CUDA device) keeps 65536."""
    return 16384 if 0 < total_bytes <= SMALL_CARD else 65536


def _total_memory(device) -> int:
    if not str(device).startswith("cuda") or not torch.cuda.is_available():
        return 0
    return torch.cuda.get_device_properties(device).total_memory


def _has_media(plan: Plan) -> bool:
    """Whether a plan's prefix holds pictures or clips, or rotary positions of its own."""
    return plan.vision is not None or plan.positions is not None or bool(plan.offset)


def _blocks(plan: Plan) -> bool:
    """Whether a plan reads any of its prefix both ways, attention "blocks" or "prefix" (formats.base.Plan); ValueError
    for an attention no backbone runs."""
    if plan.attention not in ("causal", "blocks", "prefix", "set"):
        raise ValueError(f"unknown attention {plan.attention!r}")
    if plan.attention == "prefix" and not plan.prefix:
        raise ValueError("attention \"prefix\" needs a prefix")
    if plan.attention == "set" and (plan.prefix or plan.segments is None or len(plan.segments) != len(plan.suffixes)):
        raise ValueError("attention \"set\" takes no prefix and one segments tuple per sequence")
    return plan.attention != "causal"


def _capability(plan: Plan) -> str:
    """The backbone or graphs attribute that says it runs the plan's attention."""
    return {"prefix": "prefix_attention", "set": "set_attention"}.get(plan.attention, "block_attention")


def _flag(plan: Plan):
    """The attention the flat graphs take: True for "blocks", "prefix" for "prefix" (sessions and other graphs take
    neither)."""
    return "prefix" if plan.attention == "prefix" else True


def _check_media(plan: Plan, backbone) -> None:
    """ValueError for media inside branches (formats.base.Plan.branch_media) that this backbone or plan cannot take."""
    if not getattr(backbone, "branch_media", False):
        raise ValueError("this backbone does not take media inside branches")
    check_branch_media(plan)   # every path writes the rows; pack checks only its own


def _reads_last(plan: Plan) -> bool:
    """Whether every branch of a plan is read once, at its last token."""
    return all(len(r) == 1 and r[0].positions == (-1,) for r in map(plan.branch_reads, range(len(plan.suffixes))))


def _places(plan: Plan) -> list[tuple[int, ...]] | None:
    """Where each branch of a plan is read, in the sequence of the prefix and the branch (`Read.places`), when all are read
    once after the final layer by one head; else None, also with a read outside, which the packed path refuses."""
    reads = [plan.branch_reads(b) for b in range(len(plan.suffixes))]
    if any(len(r) != 1 or r[0].layer is not FINAL for r in reads) or len({r[0].head for r in reads}) != 1:
        return None
    try:
        return [r[0].places(len(plan.prefix) + len(s)) for s, r in zip(plan.suffixes, reads)]
    except ValueError:
        return None


def _split(rows: list, counts: list[int] | None) -> list:
    """Graph head outputs laid out per branch and read: a row per branch, or `counts[b]` rows in branch b's one read."""
    if counts is None:
        return [[[row]] for row in rows]
    out, at = [], 0
    for n in counts:
        out.append([rows[at: at + n]])
        at += n
    return out


class _Apart(NamedTuple):
    """A round that runs as several, one after another on the GPU (Engine.forward_launch): one for each adapter
    (`_parts`), and parts of live streams before the rest. For each the places of its plans, (plan, part of it), with the
    round launched; and the plans in all."""
    rounds: list
    n: int


class _Kept:
    """Head outputs left on the device for a head with `on_device`: `tolist` hands back the tensor itself."""

    __slots__ = ("y",)

    def __init__(self, y):
        self.y = y

    def tolist(self):
        return self.y


def eager_tokens(model_type: str, backbone) -> int | None:
    """The length from which a request runs faster packed, at its exact length, than from the CUDA graphs, which pad it
    to their ladder and run its recurrence in fewer, longer programs (bench/path_cross.py on an H200: the dense Qwen3.5
    models of 9B and more); None where the graphs stay ahead at every length served."""
    if model_type not in ("qwen3_5", "qwen3_5_text"):
        return None
    layers = getattr(backbone, "layers", None)
    if layers is None:
        return None
    params = sum(p.numel() for p in layers.parameters())
    return 3072 if params >= 20e9 else 4096 if params >= 6e9 else None


def session_saves(snaps, mark: int | None) -> list:
    """The saves of a session run as a list of (position, (states, kv)), the earlier mark first. The continuation graphs
    give that list, or for a tail too long for them one (states, kv) at `mark`, or None when nothing is saved."""
    if snaps is None:
        return []
    if isinstance(snaps, list):
        return snaps
    return [(mark, snaps)] if mark else []


def session_floor(backbone) -> int:
    """The shortest prefix the session cache saves when `session_min_tokens` is not given. A prefix is worth saving when
    computing it again takes about as long as 2048 tokens on a model with 2B parameters in its layers (the floor the
    small models are served with), so the floor falls with the size of the layers, in strides of 256 down to one stride
    from 16B on; 2048 where the layers are not at hand (tensor parallel)."""
    layers = getattr(backbone, "layers", None)
    if layers is None:
        layers = getattr(getattr(backbone, "lm", None), "layers", None)
    params = sum(p.numel() for p in layers.parameters()) if layers is not None else 0
    if params <= 0:
        return 2048
    return max(256, min(2048, int(2048 * 2e9 / params) // 256 * 256))


def _gib(device) -> tuple[float, float, float]:
    """GPU memory in GiB: allocated by torch, reserved by its caching allocator (graph pools included), used on the
    device by every process; zeros for an engine off CUDA, which never starts CUDA for this."""
    device = torch.device(device)
    if device.type != "cuda" or not torch.cuda.is_available():
        return 0.0, 0.0, 0.0
    torch.cuda.synchronize(device)
    torch.cuda.empty_cache()   # cached free blocks would make the differences between snapshots meaningless
    free, total = torch.cuda.mem_get_info(device)
    g = 2 ** 30
    return torch.cuda.memory_allocated(device) / g, torch.cuda.memory_reserved(device) / g, (total - free) / g


INVARIANT_QUANTIZE = ("fp8", "int8")   # fp8: kernels/fp8_invariant.py; int8: exact int32 sums


def refuse_invariant_quantized(batch_invariant: bool, backbone_options: dict | None) -> None:
    """`--batch-invariant` with a quantization whose products have no batch-invariant form: the promise it makes would
    not survive, so it is refused rather than silently answering with batch-dependent numbers. fp8 (one summation
    order in kernels/fp8_invariant.py) and int8 (exact int32 sums) keep their bits at any load."""
    quantize = (backbone_options or {}).get("quantize")
    if batch_invariant and quantize and quantize not in INVARIANT_QUANTIZE:
        raise ValueError(
            f"--quantize {quantize} cannot be combined with --batch-invariant: the quantized products come from a "
            "scaled matmul whose split depends on the batch, so the same question can answer differently in another "
            "round. Drop one of the two.")


def _group_paths(paths: list, groups: list, n: int) -> list:
    """Each original plan's path: its merged group's (merge.group)."""
    out = [None] * n
    for slot, (_, parts) in enumerate(groups):
        for i, _ in parts:
            out[i] = paths[slot]
    return out


def _holding(switch: bool = True):
    """The engine's work is queued holding its lock, one for all engines on a backbone: nothing empties the session cache
    while a round looks something up. With several LoRA adapters there (serve --lora, or a family's own,
    `Format.adapters`) the adapter it runs with is in the slots (`switch`: the plans', else this engine's), and no other
    adapter's copy lands between its kernels."""
    def wrap(fn):
        @functools.wraps(fn)
        def run(self, *args, **kwargs):
            with self._lock:
                if switch and self._slots is not None:
                    self._slots.use(next((p.adapter for p in args[0] if p is not None), None) or self.adapter)
                return fn(self, *args, **kwargs)
        return run
    return wrap


def _parts(plans) -> list | None:
    """Plans that run with several LoRA adapters, or bring parts that do (`Plan.also`), as a round per adapter in order of
    appearance: the places of its parts, (plan, part of it), and the parts. None when all are one part with one adapter."""
    out: dict = {}
    for i, p in enumerate(plans):
        if p is not None:
            for k, part in enumerate((p, *p.also)):
                places, parts = out.setdefault(part.adapter, ([], []))
                places.append((i, k))
                parts.append(dataclasses.replace(part, also=()) if part.also else part)
    return list(out.values()) if len(out) > 1 or any(k for places, _ in out.values() for _, k in places) else None


def _whole(outputs: dict, n: int) -> list:
    """The outputs of `n` plans from those of their parts, by place (`_parts`): each plan's branches, part by part, or an
    error one of its parts got."""
    outs: list = [None] * n
    for i, k in sorted(outputs):
        got = outputs[i, k]
        if k == 0 or isinstance(got, Exception):
            outs[i] = got
        elif not isinstance(outs[i], Exception):
            outs[i] = outs[i] + got
    return outs


def _logged(exc: Exception, what: str) -> Exception:
    """An error handed on as an output: logged here, as it goes without its frames, which hold on to the memory the work
    had."""
    log.exception(what)
    return exc.with_traceback(None)


def _failed(exc: Exception, n: int) -> tuple:
    """A round of `n` plans that failed beside others (`_Apart`), as launched: the error is the output of each."""
    return [_logged(exc, f"a round of {n} requests failed beside others")] * n, ["packed"] * n, None, None


def _giving_way(fn):
    """What the session cache leaves too little memory for runs again as the cache gives way (`SessionCache.give_way`),
    until it fits or has run with the cache empty. A try may save states before it fails, so what counts is what the cache
    held when it began: less each time, five times at most."""
    @functools.wraps(fn)
    def run(self, *args, **kwargs):
        while True:
            began = self.sessions.used if self.sessions is not None else 0
            try:
                return fn(self, *args, **kwargs)
            except torch.OutOfMemoryError as exc:
                if self.sessions is None or not self.sessions.give_way(began):
                    raise
                log.warning("the session cache gave way, down to %.2f GiB: %s", self.sessions.used / 2 ** 30, str(exc)[:70])
    return run


class Engine:
    """A checkpoint loaded on one GPU with its model family: requests in, answers out, in this process (what
    `flide serve` and `flide run` run on). `decide` answers one request; `run_plans` answers many plans in
    packed micro-batches; `forward` runs one round of plans as the server does."""

    alone_tokens = None   # plans without a prefix of this many tokens or more run packed (`_eager`)

    def __new__(cls, *args, **kwargs):
        """On device "mlx" (the default on a Mac with Apple silicon) the engine is the MLX one, flide/apple: the
        device is chosen here, once, and nothing past this point asks which it is."""
        if cls is Engine:
            from .env import check_device, default_device

            device = kwargs.get("device", args[2] if len(args) > 2 else None) or default_device()
            if device == "mlx":
                check_device(device)   # without MLX, one line on what to install before the MLX engine's imports
                from ..apple.engine import Engine as MlxEngine

                return MlxEngine(*args, **kwargs)
        return super().__new__(cls)

    def __init__(self, model: str, format: str | None = None, device: str | None = None, dtype: str | None = None,
                 budget: int | None = None, backbone_options: dict | None = None, capture: bool | int = 4096,
                 session_cache_gb: float = 0.0, session_min_tokens: int | None = None, batch_invariant: bool = False,
                 adapters=None, share: "Engine | None" = None, adapter: str | None = None, prefill_chunk: int = 0,
                 stream_cache_gb: float = 2.0, **format_options):
        """`device`: cuda:N (default cuda:0); "mlx", the default on a Mac, is the MLX engine (`__new__`); NAME:N, the
        device of the platform a package registers as NAME (`platforms`), which loads the backbone.
        `batch_invariant`: the batch-invariant products for every engine of the process (`settings`). `adapters`:
        a lora.Union of LoRA adapters to serve beside this checkpoint (serve --lora); this engine runs the base model.
        `share`: run on that engine's backbone as its adapter named `adapter`. `dtype`: None is the family's
        (Format.dtype), else bfloat16. `prefill_chunk`: tokens a long prefix runs in at a time on the packed path
        (`_prefill`), a multiple of 64; 0 runs every prefix whole. `stream_cache_gb`: the states of live streams
        (formats.base.Plan.stream) held at once, those fed least recently let go past it."""
        device = str(device or getattr(share, "device", None) or "cuda:0")
        self.device, self.platform = device, platforms.get(device)
        if self.platform is not None:
            self.platform.check_device(device)   # as the command line does, for an Engine made in Python
            self.platform.set_device(device)
            self.platform.validate_runtime(batch_invariant=batch_invariant, adapters=adapters,
                                           prefill_chunk=prefill_chunk, session_cache_gb=session_cache_gb, share=share)
        kernels = self.platform is None   # the kernel bundles and launcher of the GPUs flide runs itself
        if prefill_chunk < 0 or prefill_chunk % 64:
            raise ValueError(f"prefill_chunk {prefill_chunk}: a multiple of 64 tokens, or 0 to run prefixes whole")
        self.prefill_chunk = prefill_chunk
        refuse_invariant_quantized(batch_invariant, backbone_options)
        if batch_invariant:
            settings.batch_invariant = True
        self.adapter = adapter
        self._lock = threading.RLock() if share is None else share._lock   # held by all that uses the backbone or the caches
        self._slots = None   # the adapters' LoRA slots when several share the backbone
        self.own_adapters = False   # whether they are the family's own (Format.adapters)
        self.streams = None   # session.Streams, made at a live stream's first part
        self.live_paths = {"graph": 0, "packed": 0}   # live streams' parts run each way
        self.stream_bytes = int(stream_cache_gb * 2 ** 30)
        if share is not None:
            self._join(share, model, format, budget, format_options)
            return

        if str(device).startswith("cuda"):
            check_cuda()
            old = launcher.older() if kernels else None
            if old is not None:   # the GPUs whose kernels flide runs itself
                raise RuntimeError(f"Triton {old} is older than the releases this package's kernels are built for "
                                   f"({', '.join(launcher.shipped())}), and some of them answer wrong under it. "
                                   f"Install a supported PyTorch, which brings its Triton: {torch_fix()}")
            gpu.choose_blas()
            gpu.own_miopen()
        outside = check_torch()
        if outside:
            log.warning(outside)
        if kernels:
            launcher.install()
            kcache.seed()
            missing = kcache.no_bundle()
            if missing:   # said on every start, a warm Triton cache or not, so a slow first start never looks hung
                log.info("no precompiled kernels ship for %s: kernels not yet in %s compile on first use, so the first "
                         "start on this machine takes a few minutes and later ones read them from the cache", missing,
                         kcache.cache_dir())
            kcache.progress(True)   # kernels a bundle lacks (or all, without one) are counted as they compile
        t0 = time.perf_counter()
        self.model_dir = resolve_model(model)
        config = model_config(self.model_dir)
        family = formats.detect(self.model_dir, config, format)
        dtype = dtype or family.dtype or "bfloat16"
        run_dir = family.run_dir(self.model_dir)
        if run_dir != self.model_dir:   # laid out by the family: its config may be another file
            self.model_dir, config = run_dir, model_config(run_dir)
        if not getattr(config, "model_type", None):   # a config.json of the checkpoint's own layout
            raise ValueError(f"{self.model_dir}: its config.json names no model_type, so no backbone reads it")
        if self.platform is None:
            backbones.get(config.model_type)   # a model type no backbone runs is refused before the family loads it
            refuse_quantization(config, self.model_dir)
        refuse_length_rope(config)
        if family.backbones and config.model_type not in family.backbones:
            raise ValueError(f"format {family.name!r} runs on {family.backbones}, {self.model_dir} is {config.model_type}")
        self.format = family(self.model_dir, **format_options)
        options = {**getattr(self.format, "backbone_options", family.backbone_options), **(backbone_options or {})}
        if family.merge_lora:
            options["merge_lora"] = True
        tp_size = int(options.pop("tp", 1) or 1)
        int8 = kernels and options.get("quantize") == "int8"   # (a platform quantizes in its load_backbone)
        if int8:   # read as int8, smoothed after the calibration below
            if tp_size > 1 or not hasattr(backbones.get(config.model_type), "calibrate_int8"):
                raise ValueError(f"int8: {config.model_type}{' with tensor parallel' if tp_size > 1 else ''} is not "
                                 "supported yet")
        own = self.format.adapters(device if str(device).startswith("cuda") else "cpu")   # for the plans that name one
        self.own_adapters = bool(own)
        if own:
            if adapters is not None:
                raise ValueError(f"{model} switches LoRA adapters of its own on and off: serve it alone, without --lora")
            adapters = lora.Union(own)
        del own   # read in the dtype of their files: they go when the slots have theirs
        if self.platform is not None:
            with lora.serving(adapters) if adapters is not None else contextlib.nullcontext():
                self.backbone = self.platform.load_backbone(self.model_dir, config=config, family=family, device=device,
                                                            dtype=dtype, tp_size=tp_size, options=options)
            if adapters is not None:
                self._slots = lora.Slots(adapters)
        elif tp_size > 1:   # rank 0 here, the other ranks in worker processes (runtime/tp.py)
            if adapters is not None:
                raise ValueError("several LoRA adapters do not run under tensor parallelism yet")
            if session_cache_gb == "auto" or session_cache_gb > 0:
                raise ValueError("tensor parallel runs without the session cache")
            from . import tp

            self.backbone = tp.launch(config.model_type, self.model_dir, device, dtype, tp_size, options)
        else:
            with lora.serving(adapters) if adapters is not None else contextlib.nullcontext():
                self.backbone = backbones.get(config.model_type).load(self.model_dir, device=device, dtype=dtype,
                                                                      **options)
            if adapters is not None:   # the adapters' slots, zero for this engine: the base model
                self._slots = lora.Slots(adapters)
        if kernels:
            kcache.tune()   # autotuner picks from the kernel bundles, now that the kernels' modules are loaded
        if self.prefill_chunk and getattr(self.backbone, "chunked_rows", False):
            self.backbone.prefill_rows = self.prefill_chunk
            log.info("--prefill-chunk: the %s backbone runs every prefix whole, its per-token work %d tokens at a time",
                     config.model_type, self.prefill_chunk)
        elif self.prefill_chunk and not getattr(self.backbone, "chunked_prefill", False):
            log.warning("--prefill-chunk: the %s backbone runs every prefix whole%s", config.model_type,
                        " under tensor parallelism" if tp_size > 1 else "")
        needs = getattr(self.format, "attention", "causal")
        if needs != "causal" and not getattr(self.backbone, "prefix_attention" if needs == "prefix" else "block_attention",
                                             False):
            raise ValueError(f"{self.model_dir} reads with block attention, which the {config.model_type} backbone "
                             "does not run")
        midloop = getattr(self.format, "midloop", None)
        if midloop:   # layers run again inside the pass (the checkpoint's recurrent depth)
            if tp_size > 1 or not hasattr(self.backbone, "set_midloop"):
                raise ValueError(f"{self.model_dir} runs layers again (midloop), which the {config.model_type} backbone "
                                 "does not" + (" under tensor parallelism" if tp_size > 1 else ""))
            self.backbone.set_midloop(midloop)
        self.heads = self.format.load_heads(self.backbone)
        self.eager_tokens = eager_tokens(config.model_type, self.backbone) if tp_size == 1 else None
        self.alone_tokens = getattr(self.backbone, "alone_eager_tokens", None) if tp_size == 1 else None
        mem = _gib(self.backbone.device)
        self.budget = budget or default_budget(_total_memory(device))
        self._budget_given = budget is not None
        if budget is None and self.budget != 65536:
            log.info("budget %d tokens per micro-batch on a card of 24 GB or less (--budget sets it)", self.budget)
        self.sessions = None
        auto = session_cache_gb == "auto"   # sized from the memory left once the model is up and warm
        if (auto or session_cache_gb > 0) and not getattr(self.backbone, "session_states", True):
            log.info("%s keeps no session states yet: the session cache is off", config.model_type)
            auto, session_cache_gb = False, 0.0
        if (auto or session_cache_gb > 0) and needs != "causal":   # _session_ok refuses every such plan
            log.info("the %s family reads its prefix both ways (attention %r), so a saved state cannot resume it: the "
                     "session cache is off", family.name, needs)
            auto, session_cache_gb = False, 0.0
        if auto or session_cache_gb > 0:
            if session_min_tokens is None:
                session_min_tokens = session_floor(self.backbone)
                log.info("session cache saves prefixes of %d tokens or more (--session-min-tokens sets it)",
                         session_min_tokens)
            from .session import SessionCache

            self.sessions = SessionCache(0 if auto else int(session_cache_gb * 2 ** 30), min_tokens=session_min_tokens)
        if int8:
            self._quantize_int8()
        graphs = self._graphs()
        if self.format.read_rows and getattr(graphs, "leave_rows", None):
            graphs.leave_rows()
        if kernels:
            kcache.tune()
        slots, adapted = self._slots, getattr(graphs, "adapted", None)
        # the base model's rounds leave the adapters' products out where no captured graph could mix the two: without
        # graphs, or on those that keep them apart (`adapted`); a module outside the decoder may be in another's graph
        if (slots is not None and (graphs is None or adapted is not None)
                and all(k.startswith(("layers.", "lm_head.")) for k in slots.modules)):
            slots.leave_out(adapted)
        limit = None if capture is True else capture
        if graphs is not None and capture is not False:
            # flat graphs take text and media requests alone or together; the sequence, branch and continuation
            # graphs are for sessions (and requests the flat graphs do not take, captured when first needed)
            if hasattr(graphs, "capture_flat"):
                self._capture_flat(limit)
            if self.format.whole_stream and hasattr(graphs, "capture_whole"):   # else captured when first needed
                graphs.capture_whole(max_tokens=min(limit or self.format.whole_stream, self.format.whole_stream))
            if self.sessions is not None or not hasattr(graphs, "capture_flat"):
                graphs.capture_all(max_tokens=limit)
            if self.sessions is not None and hasattr(graphs, "capture_sessions"):
                graphs.capture_sessions()
            if self.sessions is not None and hasattr(graphs, "capture_sflat"):
                graphs.capture_sflat()
        mem_graphs = _gib(self.backbone.device)
        self._capture_on = capture is not False
        if self.sessions is not None and not auto and hasattr(self.backbone, "kv_arena"):
            self._attach_store(self.sessions.budget)
        if capture is not False:
            if kernels:
                kcache.tune()
            self.warmup()
        if auto:
            self.sessions.budget = self._auto_cache()
        kinds = getattr(graphs, "kinds", None) or {None: (getattr(graphs, "graphs", None) or {}, None)}
        n_graphs = sum(len(kept) for kept, _ in kinds.values())
        if kernels:
            kcache.progress(False)
        log.info("loaded %s as %s on %s in %.1fs", self.model_dir, family.name, config.model_type,
                 time.perf_counter() - t0)
        end = _gib(self.backbone.device)
        log.info("memory: model %.2f GiB, graphs %.2f GiB (%d), sessions and work space %.2f GiB, reserved %.2f GiB, "
                 "device used %.2f GiB",
                 mem[0], mem_graphs[1] - mem[1], n_graphs, end[1] - mem_graphs[1], end[1], end[2])
        if self.sessions is not None and self.sessions.store is None:   # last: `_gib` hands unused memory back
            self._reserved = reserve(self.sessions.budget, self.backbone.device)

    def _capture_flat(self, limit: int | None) -> None:
        """The flat graphs up to `limit` tokens (all when None), of every kind the rounds run: the base model's, then,
        where those leave the adapters' products out, the ones that run them; and those of a family that reads its
        sequences at many of their tokens (`Format.read_rows`; one with adapters of its own reads them so with one)."""
        graphs, slots = self._graphs(), self._slots
        turns = [None] if slots is None or not slots.leaves else [None, slots.names()[0]]
        with self._lock:
            for adapter in turns:
                if slots is not None:
                    slots.use(adapter)
                graphs.capture_flat(max_tokens=limit)
                if getattr(graphs, "read_rows", False) and (adapter is not None or not self.own_adapters):
                    graphs.capture_rows(max_tokens=limit)
            if slots is not None:
                slots.use(self.adapter)

    def capture_rounds(self) -> int | None:
        """Captures the flat graphs of every length, for a batcher's rounds. The tokens the longest takes; None without
        flat graphs."""
        graphs = self._graphs()
        if not hasattr(graphs, "capture_flat"):
            return None
        self._capture_flat(None)
        return graphs.flat_max

    def _join(self, share: "Engine", model: str, format: str | None, budget: int | None, format_options: dict) -> None:
        """This engine as another LoRA adapter on `share`'s backbone: its own family, prompts, heads and budget; the
        weights, graphs and kernels are the backbone's. Its heads are read with its adapter in the slots."""
        slots = share._slots
        if slots is None or self.adapter not in slots.names():
            raise ValueError(f"LoRA adapter {self.adapter!r}: {share.model_dir} was not loaded with it")
        self._slots = slots
        self.model_dir = resolve_model(model)
        config = model_config(self.model_dir)
        family = formats.detect(self.model_dir, config, format)
        if family.merge_lora:
            raise ValueError(f"{model}: the {family.name} release serves its adapter merged into the weights; serve it "
                             "alone, without --lora")
        if family.backbones and config.model_type not in family.backbones:
            raise ValueError(f"format {family.name!r} runs on {family.backbones}, {self.model_dir} is {config.model_type}")
        self.format = family(self.model_dir, **format_options)
        needs = getattr(self.format, "attention", "causal")
        if needs != "causal" and not getattr(share.backbone, "prefix_attention" if needs == "prefix" else "block_attention",
                                             False):
            raise ValueError(f"{self.model_dir} reads with block attention, which the {config.model_type} backbone "
                             "does not run")
        if getattr(self.format, "midloop", None):
            raise ValueError(f"{self.model_dir} runs layers again (midloop): serve it alone, without --lora")
        self.backbone = share.backbone
        with self._lock:
            slots.use(self.adapter)
            self.heads = self.format.load_heads(self.backbone)
        self.eager_tokens = share.eager_tokens
        self.alone_tokens = share.alone_tokens
        self.budget = budget or share.budget
        self._budget_given = budget is not None or share._budget_given
        self.prefill_chunk = self.prefill_chunk or share.prefill_chunk
        self.sessions = None
        self._capture_on = share._capture_on
        log.info("loaded %s as %s, LoRA adapter %s on the backbone of %s", self.model_dir, family.name, self.adapter,
                 share.model_dir)

    def _quantize_int8(self) -> None:
        """int8 weights smoothed (SmoothQuant) from the inputs every product sees while this model's own format reads
        the calibration requests that ship with flide (runtime/calibration.jsonl), all at once, in 16 bits: every
        product takes its 16-bit weight from the checkpoint for the call and is then smoothed from it, so the model is
        never held in 16 bits."""
        t0 = time.perf_counter()
        plans = []
        for line in files("flide.runtime").joinpath("calibration.jsonl").read_text().splitlines():
            try:
                plans.append(self.format.plan(SystemOneRequest.model_validate(json.loads(line))))
            except ValueError:
                continue
        if not plans:
            log.warning("int8: the %s format takes none of the calibration requests; inputs stay unsmoothed",
                        self.format.name)
        saved, self.sessions = self.sessions, None
        try:
            n = self.backbone.calibrate_int8(lambda: self.run_plans(plans) if plans else None)
        finally:
            self.sessions = saved
        log.info("int8: %d weights quantized, smoothed from %d calibration requests in %.1fs", n, len(plans),
                 time.perf_counter() - t0)

    def warmup(self) -> None:
        """One packed forward over made-up requests, so the kernels of the packed path (requests the graphs do not
        take, rounds of several requests) are compiled before the first real one instead of stalling it."""
        t0 = time.perf_counter()
        rng = random.Random(0)
        tok = lambda n: [rng.randrange(100, 30000) for _ in range(n)]
        plans = [Plan(tok(300), [tok(40), tok(25), tok(60)], (Read(None),)), Plan(tok(1500), [tok(50)], (Read(None),)),
                 Plan(tok(70), [tok(9)], (Read(None),))]
        full = self.sessions is not None and hasattr(self.backbone, "kv_arena")
        saved, self.sessions = self.sessions, None
        try:
            self.run_plans(plans)
            if full:
                self._warm_budget(tok)
            if saved is not None:   # the level-by-level path that saves and resumes session states

                p = plans[1]
                b = pack([Job(p.prefix, p.suffixes, [p.reads], marks=(1024,))], self.backbone.device)
                self.backbone.forward(b)
                entry = Entry(p.prefix[:1024], b.saved[0]["states"], b.saved[0]["kv"])
                b = pack([Job(p.prefix, p.suffixes, [p.reads], start=1024, resume=entry)], self.backbone.device)
                self.backbone.forward(b)
        except NotImplementedError:
            pass
        finally:
            self.sessions = saved
        synchronize(self.backbone.device)
        log.info("packed path warmed up in %.1fs", time.perf_counter() - t0)

    def _warm_budget(self, tok) -> None:
        """A packed micro-batch as large as the budget, run before the session store takes the memory left, so its work
        space counts. When it does not fit beside the model, its graphs and the store, a budget the caller did not set
        halves until it does."""
        while True:
            try:
                self.run_plans([Plan(tok(1000), [tok(20)] * 4, (Read(None),)) for _ in range(self.budget // 1080)])
                return
            except torch.OutOfMemoryError:
                if self._budget_given or self.budget <= 4096:
                    raise
            gc.collect()
            empty_cache(self.backbone.device)
            self.budget //= 2
            log.info("budget %d tokens per micro-batch: a larger one does not fit beside the model, its graphs and the "
                     "session cache (--budget sets it)", self.budget)

    @_holding()
    def run_plans(self, plans: Sequence[Plan | None], budget: int | None = None,
                  log_fn: Callable[[str], None] | None = None, warmup: int = 0,
                  _merge: bool = True) -> tuple[list, dict]:
        """Head outputs for every plan: `out[plan][branch][read]` is a list of rows, one per read position.

        Requests that share a prefix run as one multi-branch plan, which computes that prefix once -- 7x on eight
        requests over a 6k prefix. That changes the shape of the prefix's computation, so the answers are bit-for-bit
        the same only with the invariant products on; without them the merge is a rounding-level approximation, so it
        stays off unless `batch_invariant` is set. Parts of live streams (`Plan.stream`) run first, each stream's in
        order (`_streams`)."""
        apart = _parts(plans)
        if apart is not None:
            got, total = {}, {"tokens": 0, "micro_batches": 0, "forward_s": 0.0}
            for places, parts in apart:
                outs, stats = self.run_plans(parts, budget, log_fn, warmup, _merge)
                got.update(zip(places, outs))
                total = {k: total[k] + stats[k] for k in total}
            return _whole(got, len(plans)), total
        if any(p is not None and p.stream is not None for p in plans):
            idx = [i for i, p in enumerate(plans) if p is not None and p.stream is not None]
            live = {}
            for i, (got, _) in zip(idx, self._streams([plans[i] for i in idx])):
                if isinstance(got, Exception):
                    raise got
                live[i] = got
            plans = [None if i in live else p for i, p in enumerate(plans)]
            rest = any(p is not None for p in plans)
            outs, stats = self.run_plans(plans, budget, log_fn, warmup, _merge) if rest else \
                ([None] * len(plans), {"tokens": 0, "micro_batches": 0, "forward_s": 0.0})
            for i, out in live.items():
                outs[i] = out
            return outs, stats
        if _merge and settings.batch_invariant and sum(1 for p in plans if p is not None) > 1:
            groups = group(plans)
            if any(len(parts) > 1 for _, parts in groups):
                outs, stats = self.run_plans([g[0] for g in groups], budget=budget, log_fn=log_fn,
                                             warmup=warmup, _merge=False)
                return split(outs, groups, len(plans)), stats
        budget = budget or self.budget
        self._lend(plans)
        plans = [_rooted(p) for p in plans]
        for p in plans:
            if p is not None and _blocks(p) and not getattr(self.backbone, _capability(p), False):
                raise ValueError(f"this backbone does not run attention {p.attention!r}")
            if p is not None and p.branch_media is not None:
                _check_media(p, self.backbone)
            if p is not None and p.vision is not None and p.positions is None:
                p.positions, p.offset = self._media_positions(p)
        outputs: list[Any] = [None if p is None else [None] * len(p.suffixes) for p in plans]
        sessions = self._sessions_for(plans)
        long = self._long(plans) if self.prefill_chunk and getattr(self.backbone, "chunked_prefill", False) else ()
        if sessions and self.sessions is not None and self.sessions.store is not None:   # no save of this call evicts what another of its jobs reads
            self.sessions.pinned.update(id(s["resume"]) for s in sessions.values() if s["resume"] is not None)
        slots = getattr(self.backbone, "state_slots", None)   # a recurrent state held per prefix level: at most so many
        batches = schedule([None if i in long else p for i, p in enumerate(plans)] if long else plans, budget, sessions,
                           slots)
        tokens = sum(b.tokens for b in batches) + sum(plans[i].tokens for i in long)
        if log_fn:
            log_fn(f"forward: {len(batches)} micro-batches, {tokens} tokens, budget {budget}")

        def launch(mb):
            """Queue a micro-batch on the GPU; its head outputs come back to the host without waiting."""
            batch = pack([p.job for p in mb.pieces], self.backbone.device)
            # Splitting a plan's branches can leave the piece with the save points reading only early layers.
            if batch.marks and FINAL not in batch.reads and self.backbone.num_layers not in batch.reads:
                batch.marks.clear()
            shape = budget
            while shape < mb.tokens:
                shape *= 2
            try:
                if self.sessions is not None and self.sessions.store is not None and batch.marks:
                    # the store's rows for every save point, before the forward writes them (a save without room is skipped)
                    keep = [e for _, e, _ in batch.resumes]
                    for j in list(batch.marks):
                        m = max(batch.marks[j])
                        rows = self.sessions.reserve(self.backbone.session_rows(m), keep=keep)
                        if rows is None:
                            del batch.marks[j]
                        else:
                            batch.saved[j] = {"states": {m: {}}, "kv": rows}
                hidden = self.backbone.forward(batch, pad_to=shape)
            except BaseException:
                for saved in batch.saved.values():
                    getattr(saved["kv"], "free", lambda: None)()
                raise
            if self.sessions is not None and batch.saved:
                for j, saved in batch.saved.items():
                    # in a store the tokens it keeps, so an agent's next save replaces it
                    upto = max(saved["states"]) if self.sessions.store is not None else None
                    resume = mb.pieces[j].job.resume   # a chunk's state stands for the entry its plan resumed from
                    self.sessions.insert(self._entry(plans[mb.pieces[j].request], (saved["states"], saved["kv"]), upto),
                                         parent=getattr(resume, "origin", resume))
            ys = []
            for g in batch.groups:
                h = hidden[g.layer][g.start: g.end]
                y = self.heads[g.head](h) if g.head is not None else h
                ys.append(self._host(y, g.head))
            # what collect needs: where each piece's branches go, not its jobs (a resumed job holds its state)
            owners = [(q.request, q.branches) for q in mb.pieces]
            return owners, batch.groups, ys, copies_done(self.backbone.device)

        def collect(item):
            owners, groups, ys, done_ev = item
            if done_ev is not None:
                done_ev.synchronize()
            branch_rows: dict[int, dict[int, list]] = {}
            for g, y in zip(groups, ys):
                rows = y.tolist()
                at = 0
                for br, r, n in g.owners:
                    branch_rows.setdefault(br, {})[r] = rows[at: at + n]
                    at += n
            br = 0
            for request, branches in owners:
                for b in branches:
                    reads = branch_rows.get(br, {})
                    outputs[request][b] = [reads[r] for r in range(len(reads))]
                    br += 1

        if warmup:
            t0 = time.perf_counter()
            for mb in batches[len(batches) // 2: len(batches) // 2 + warmup]:
                collect(launch(mb))
            synchronize(self.backbone.device)
            if log_fn:
                log_fn(f"warmup: {warmup} micro-batches in {time.perf_counter() - t0:.1f}s (not timed below)")
        chunks = [0]   # tokens the chunks of the long prefixes ran

        def work():
            """The micro-batches, then each long prefix in turn: its chunks, then its own micro-batches, so one
            prefix's chunk states are held at a time."""
            yield from batches
            for i in long:
                s, ran = self._prefill(plans[i], (sessions or {}).get(i))
                chunks[0] += ran
                yield from group_pieces(split_plan(i, plans[i], budget, s), budget, slots)
                s = None   # this prefix's state goes before the next prefix's chunks run

        t_start = time.perf_counter()
        step = max(1, (len(batches) + len(long)) // 10)
        done = n = 0
        pending = None
        try:
            # the next micro-batch is queued before the last one's outputs are read, so the GPU never waits for the host
            for mb in work():
                item = launch(mb)
                done += mb.tokens
                n += 1
                mb = None   # its jobs (and a resumed one's state) go once launched
                if pending is not None:
                    collect(pending)
                pending = item
                if log_fn and n % step == 0:
                    log_fn(f"forward {n} micro-batches, {(done + chunks[0]) / max(tokens, 1):.0%} of tokens")
            if pending is not None:
                collect(pending)
        finally:
            if self.sessions is not None:
                self.sessions.unpin()
        synchronize(self.backbone.device)
        stats = {"tokens": done + chunks[0], "micro_batches": n, "forward_s": time.perf_counter() - t_start}
        return outputs, stats

    def _kept(self, head) -> bool:
        return head is not None and getattr(self.heads[head], "on_device", False)

    def _host(self, y, head):
        """Head outputs copied to the host, or left on the device for a head with `on_device` (env.async_copies: on CUDA
        the copy does not wait, and env.copies_done marks its end)."""
        return _Kept(y) if self._kept(head) else y.float().to("cpu", non_blocking=async_copies(self.backbone.device))

    @staticmethod
    def _spots(plan: Plan):
        """Where a plan of one branch, read once after the final layer at positions other than its last token, is read:
        positions in its one sequence (the prefix, then the branch); else None."""
        if len(plan.suffixes) != 1 or _reads_last(plan):
            return None
        at = _places(plan)
        return None if at is None else at[0]

    @staticmethod
    def _branch_spots(plan: Plan):
        """Where a plan of several branches, each read once after the final layer by the same head, is read when some
        branch is read at positions other than its last token: per branch, positions in it; else None (also when a read
        falls in the prefix)."""
        if len(plan.suffixes) < 2 or _reads_last(plan):
            return None
        P, at = len(plan.prefix), _places(plan)
        if at is None or any(a < P for own in at for a in own):
            return None
        return tuple(tuple(a - P for a in own) for own in at)

    def _counts(self, plan: Plan) -> list[int] | None:
        """Graph head outputs per branch of a plan read at several positions (`_spots`, `_branch_spots`, attention
        "set"), else None."""
        if plan.attention == "set":
            return [len(plan.branch_reads(b)[0].positions) for b in range(len(plan.suffixes))]
        spots = self._spots(plan)
        if spots is not None:
            return [len(spots)]
        spots = self._branch_spots(plan)
        return None if spots is None else [len(s) for s in spots]

    def _layout(self, plan: Plan, rows: list) -> list:
        """Graph head outputs per branch and read: a row per branch, or every row of a branch in its one read when the
        plan is read at several positions (`_counts`)."""
        return _split(rows, self._counts(plan))

    def _eager(self, plan: Plan) -> bool:
        """A plan run packed rather than from the graphs: a state and its branches of `eager_tokens` or more that the
        session cache does not take (the session graphs resume it, which saves far more), not under the batch-invariant
        products. Sequences of their own (no prefix) keep the graphs, each short however many there are, except on a
        backbone whose own sequences run long (its `alone_eager_tokens`: from that many tokens in all, packed at their
        exact lengths beats flat rounds padded to the graph ladder)."""
        if not plan.prefix and not settings.batch_invariant:
            return self.alone_tokens is not None and plan.tokens >= self.alone_tokens
        if self.eager_tokens is None or settings.batch_invariant or not plan.prefix or plan.tokens < self.eager_tokens:
            return False
        return not (self.sessions is not None and len(plan.prefix) >= self.sessions.min_tokens and self._session_ok(plan))

    def _session_ok(self, plan: Plan) -> bool:
        """Whether the session cache is on and takes this plan (`_resumable`)."""
        return self.sessions is not None and self._resumable(plan)

    def _resumable(self, plan: Plan) -> bool:
        """A plan whose prefix may resume from a saved state: causal, every read inside the branches, on a backbone that
        saves and resumes states; its pictures known by their keys (Plan.media_keys), on session graphs that take
        them."""
        if plan.branch_media is not None or plan.adapter is not None:   # a saved state is the checkpoint's own
            return False
        if _has_media(plan) and not (plan.media_keys and getattr(self._graphs(), "session_media", False)):
            return False
        if not getattr(self.backbone, "session_states", True):
            return False
        if getattr(self.backbone, "midloop", None) is not None:
            return False
        if _blocks(plan):
            return False
        if not plan.prefix:
            return False
        shortest = min(len(s) for s in plan.suffixes)
        return all(p < 0 and -p <= shortest for b in range(len(plan.suffixes)) for r in plan.branch_reads(b)
                   for p in r.positions)

    def _graphs(self):
        """The backbone's CUDA graphs, None when it runs without."""
        return getattr(self.backbone, "request_graphs", lambda: None)()

    def _entry(self, plan: Plan, saved, upto: int | None = None) -> Entry:
        """What the session cache keeps of a plan's prefix (its first `upto` tokens, all when None): (states, kv)."""
        return Entry(plan.prefix[:upto], *saved, media=plan.media_keys, blocks=chain(plan))

    def _lend(self, plans) -> None:
        """Plans asking about a vLLM request's conversation (`vllm_ref`, formats.next_token) get its keys and values in
        the session cache first, on the thread that runs the GPU (integrations.vllm_kv). When that fails the plan still
        runs, computing the conversation whole."""
        for p in plans:
            ref = getattr(p, "vllm_ref", None)
            if ref is None:
                continue
            p.vllm_ref = None
            try:
                from ..integrations import vllm_kv

                t = time.perf_counter()
                n = len(vllm_kv.lend(self, vllm_kv.source(), ref))
                log.debug("vllm_ref %s: %d tokens lent in %.1f ms", ref, n, (time.perf_counter() - t) * 1000)
            except Exception as exc:
                log.warning("vllm_ref %s: %s; the conversation is computed whole", ref, exc)

    @_holding(switch=False)
    def cost(self, plan: Plan) -> int:
        """Tokens a plan computes: all of them, less the start of its prefix a saved session state covers."""
        self._lend([plan])
        plan = _rooted(plan)
        if not self._session_ok(plan):
            return plan.tokens
        return plan.tokens - self.sessions.peek(plan.prefix, plan.media_keys, chain(plan))

    def _long(self, plans) -> frozenset:
        """Indices of the plans whose prefix runs a chunk at a time (`_prefill`)."""
        return frozenset(i for i, p in enumerate(plans) if p is not None and len(p.prefix) > self.prefill_chunk
                         and not _has_media(p) and self._resumable(p))

    def _prefill(self, p, session: dict | None) -> tuple[dict | None, int]:
        """A long prefix a chunk at a time (`prefill_chunk` tokens): computed up to its last chunk boundary one chunk
        per forward, each resuming from the state the one before saved, so a forward's activations are bounded by the
        chunk; the plan's own forward then resumes from that boundary. Boundaries are multiples of the chunk, itself
        a multiple of Gated DeltaNet's 64-token chunks, so with the batch-invariant products the answers are the bits
        a whole prefill gives. A chunk's forward carries a branch of one token, read at the last layer so every layer
        runs and saves, and dropped. The session cache's save points stay in the plan's own forward: the last
        boundary moves back to the one before the first of them, so that forward runs at most a chunk and two strides
        of the cache. Returns the plan's session (where it resumes from) and the tokens the chunks ran."""
        C = self.prefill_chunk
        s = dict(session or {"start": 0, "resume": None, "marks": ()})
        at, entry, last = s["start"], s["resume"], (len(p.prefix) - 1) // C * C
        if s["marks"]:
            last = min(last, (min(s["marks"]) - 1) // C * C)
        ran = 0
        while (at // C + 1) * C <= last:
            nxt = (at // C + 1) * C
            job = Job(p.prefix[: nxt + 1], [[p.prefix[nxt]]], [(Read(None),)], start=at, resume=entry, marks=(nxt,))
            batch = pack([job], self.backbone.device)
            self.backbone.forward(batch)
            ran += job.tokens
            saved = batch.saved[0]
            entry, at = Entry(p.prefix[:nxt], saved["states"], saved["kv"]), nxt
            entry.origin = s["resume"]   # the cached entry the plan resumed from, if any
        if at == s["start"]:
            return session, ran
        return {**s, "start": at, "resume": entry}, ran

    def _stream_part(self, p: Plan) -> dict:
        """A live stream's next part (formats.base.Plan.stream) made ready to run: its branch runs after the tokens the
        stream holds, from the state its last part left, and saves the state before its last token (the last part saves
        nothing); the next part computes that token again. Raises ValueError for a part the stream refuses."""
        s = p.stream
        if not getattr(self.backbone, "chunked_prefill", False):
            raise ValueError("this backbone does not run live streams")
        if len(p.suffixes) != 1 or not p.prefix or _blocks(p) or p.vision is not None or p.positions is not None \
                or p.offset:
            raise ValueError("a live stream's part is one branch after a text start, causal")
        if p.branch_media is not None:
            _check_media(p, self.backbone)
        if self.streams is None:
            from .session import Streams

            self.streams = Streams(self.stream_bytes)
        held = self.streams.get(s.key)
        if held is not None and held[0] != list(p.prefix):
            raise ValueError(f"stream {s.key!r}: a part's start must be the one the stream was opened with")
        pre, start, entry = (held[1], len(held[1]) - 1, held[2]) if held is not None else (list(p.prefix), 0, None)
        new = p.suffixes[0]
        tokens = pre + list(new)
        if s.limit and len(tokens) > s.limit:
            raise ValueError(f"stream {s.key!r}: {len(tokens)} tokens, past its {s.limit}")
        reads = p.branch_reads(0)
        if any(q >= 0 or -q > len(new) for r in reads for q in r.positions):
            raise ValueError("a live stream reads inside its new part, at positions negative from its end")
        media = p.branch_media[0] if p.branch_media is not None else None
        if media is not None:
            media = (tuple((a + len(pre), rows) for a, rows in media[0]), media[1])
        P = len(tokens)
        one = len(reads) == 1 and reads[0].layer is FINAL   # the graphs read the final layer under one head
        return {"plan": p, "pre": pre, "start": start, "entry": entry, "tokens": tokens, "reads": reads, "media": media,
                "mark": None if s.end else P - 1,
                "graph": (tokens, start, entry, None if s.end else P - 1, media, [P + q for q in reads[0].positions])
                if one else None}

    def _stream_packed(self, part: dict) -> tuple:
        """One part, packed, with a dummy branch of one token (the reads shifted into the prefix): (head outputs on their
        way to the host with their owners, (states, kv) at its mark or None)."""
        reads, mark, tokens = part["reads"], part["mark"], part["tokens"]
        job = Job(tokens, [[tokens[-1]]], [tuple(Read(r.head, r.layer, tuple(q - 1 for q in r.positions))
                                                for r in reads)],
                  start=part["start"], resume=part["entry"], marks=() if mark is None else (mark,),
                  prefix_media=part["media"])
        batch = pack([job], self.backbone.device)
        hidden = self.backbone.forward(batch)
        ys = [self._host(self.heads[g.head](hidden[g.layer][g.start: g.end]) if g.head is not None
                         else hidden[g.layer][g.start: g.end], g.head) for g in batch.groups]
        saved = None if mark is None else (batch.saved[0]["states"], batch.saved[0]["kv"])
        return list(zip([g.owners for g in batch.groups], ys)), saved

    @_giving_way
    def _run_live(self, parts: list):
        """Parts of streams in one replay of the graphs (`run_live`)."""
        return self._graphs().run_live([part["graph"] for part in parts])

    @_giving_way
    def _stream_reads(self, part: dict, res, y=None) -> tuple:
        """What `_stream_packed` gives of a part, from the graphs' `res` (hidden states at its reads, the state at its
        mark), or packed when None. `y`: its head's outputs when that head ran once over its whole replay (`_together`).
        The stream does not hold the part yet, so it may run again."""
        if res is None:
            return self._stream_packed(part)
        (hidden, saved), read = res, part["reads"][0]
        if y is None:
            y = self.heads[read.head](hidden) if read.head is not None else hidden
        return [([(0, 0, len(read.positions))], self._host(y, read.head))], saved

    def _together(self, parts: list, got) -> list:
        """Per part of one replay (`_run_live`'s `got`, None when the round did not fit), its head's outputs when that
        head takes the replay's rows in one call, else None. A head whose `rows_together` is True promises that the
        bits of each output row depend on its own input row alone, however many rows come with it: it is called once
        on the hidden rows of every part that reads with it, in part order, and each part gets its own rows of the
        output back. When that call fails, or does not give one row per input row, those parts run their head on
        their own (`_stream_reads`), so a part that fails fails alone. Other heads run once per part."""
        ys: list = [None] * len(parts)
        if got is None:
            return ys
        by_head: dict = {}
        for k, part in enumerate(parts):
            head = part["reads"][0].head
            if head is not None and getattr(self.heads.get(head), "rows_together", False) is True:   # (missing: per part)
                by_head.setdefault(head, []).append(k)
        for head, ks in by_head.items():
            sizes = [got[k][0].shape[0] for k in ks]
            try:
                y = self._rows_together(head, [got[k][0] for k in ks])
                if y.shape[0] != sum(sizes):
                    raise ValueError(f"head {head!r} gave {y.shape[0]} rows for {sum(sizes)}")
            except Exception as exc:   # each part on its own then
                _logged(exc, "a head over a replay of live streams' parts failed; its parts run it one at a time")
                continue
            at = 0
            for k, n in zip(ks, sizes):
                ys[k], at = y[at: at + n], at + n
        return ys

    @_giving_way
    def _rows_together(self, head, rows: list):
        """The head `head` over `rows` (hidden states [n, hidden] of parts in order) in one call: a part alone in its
        replay hands the head its own rows, as `_stream_reads` would."""
        return self.heads[head](rows[0] if len(rows) == 1 else torch.cat(rows))

    def _stream_done(self, part: dict, outs, saved) -> list:
        """A part's reads on the host, its stream held on or ended: the branch's reads and then the tokens the stream
        held before."""
        rows: dict[int, list] = {}
        for own, y in outs:
            got, at = y.tolist(), 0
            for _, r, n in own:
                rows[r] = got[at: at + n]
                at += n
        s, tokens = part["plan"].stream, part["tokens"]
        if s.end:
            self.streams.end(s.key)
        else:
            self.streams.put(s.key, list(part["plan"].prefix), tokens, Entry(tokens[: len(tokens) - 1], *saved))
        return [[rows[r] for r in range(len(rows))], len(part["pre"])]

    def _streams(self, plans: Sequence[Plan]) -> list:
        """Parts of live streams in the order given: per part (its output or the error it was refused with, "graph" or
        "packed"). A stream's parts run one after another; parts of different streams that the graphs take run
        together, one replay a round, only beside parts that alone would take the same graph, so a part's numbers never
        depend on what runs beside it. The others run packed, one at a time."""
        graphs = self._graphs()
        live = hasattr(graphs, "live_shape")
        out: list = [None] * len(plans)
        todo = list(range(len(plans)))
        while todo:
            wave, keys = [], set()   # the next part of each stream
            for i in todo:
                if plans[i].stream.key not in keys:
                    keys.add(plans[i].stream.key)
                    wave.append(i)
            todo = [i for i in todo if i not in wave]
            rounds: dict = {}   # graph length -> rounds of (index, part)
            for i in wave:
                try:
                    part = self._stream_part(plans[i])
                except Exception as exc:   # this part's refusal
                    out[i] = (exc, "packed")
                    continue
                T = graphs.live_shape([part["graph"]]) if live and part["graph"] is not None else None
                if T is None:
                    out[i] = self._stream_one(part, None)
                    continue
                for r in rounds.setdefault(T, []):
                    if graphs.live_shape([q["graph"] for _, q in r] + [part["graph"]]) == T:
                        r.append((i, part))
                        break
                else:
                    rounds[T].append([(i, part)])
            for T, rs in rounds.items():
                for r in rs:
                    try:
                        got = self._run_live([q for _, q in r])
                    except Exception as exc:   # the round's error, each of its parts'
                        exc = _logged(exc, "a replay of live streams' parts failed")
                        for i, _ in r:
                            out[i] = (exc, "graph")
                        continue
                    ys = self._together([q for _, q in r], got)
                    for (i, part), res, y in zip(r, got if got is not None else [None] * len(r), ys):
                        out[i] = self._stream_one(part, res, y)
        return out

    def _stream_one(self, part: dict, res, y=None) -> tuple:
        """A part's output from the graphs' `res` (with `y`, its head's outputs from `_together`), or packed when None
        (`_stream_reads`): (output or error, path)."""
        way = "packed" if res is None else "graph"
        try:
            outs, saved = self._stream_reads(part, res, y)
            self.live_paths[way] += 1
            done = copies_done(self.backbone.device)
            if done is not None:
                done.synchronize()
            return self._stream_done(part, outs, saved), way
        except Exception as exc:   # this part's error
            return _logged(exc, "a live stream's part failed"), way

    def _sessions_for(self, plans) -> dict | None:
        """Per plan index: where its prefix resumes from and where to save states (text-only packed sessions)."""
        if self.sessions is None:
            return None
        out = {}
        for i, p in enumerate(plans):
            if p is None or _has_media(p) or not self._session_ok(p):
                continue
            entry, start = self.sessions.match(p.prefix, None, chain(p))
            # A saved prefix can be reused by deeper reads. Only save it if this plan computes every layer.
            full = any(r.layer is FINAL or r.layer == self.backbone.num_layers
                       for b in range(len(p.suffixes)) for r in p.branch_reads(b))
            marks = self.sessions.marks(len(p.prefix), start) if full else ()
            if start or marks:
                out[i] = {"start": start, "resume": entry, "marks": marks}
        return out

    @_holding(switch=False)
    def flush_caches(self) -> None:
        """Empty what this engine keeps between requests (the session cache, live streams, what the backbone and the
        format keep of their own, such as pictures): /flush_cache. With requests in flight it waits for its turn between
        two rounds."""
        if self.sessions is not None:
            self.sessions.clear()
        if self.streams is not None:
            self.streams.clear()
        for keeper in (self.backbone, getattr(self, "format", None)):   # the format's own: pictures its planners keep
            flush = getattr(keeper, "flush_caches", None)
            if flush is not None:
                flush()

    def _auto_cache(self) -> int:
        """The "auto" session cache's bytes, said in the log."""
        dev = self.backbone.device
        if torch.device(dev).type != "cuda":
            return 0
        torch.cuda.synchronize(dev)
        free, total = torch.cuda.mem_get_info(dev)
        n = auto_bytes(free, total, torch.cuda.memory_reserved(dev), torch.cuda.memory_allocated(dev),
                       torch.cuda.max_memory_allocated(dev))
        log.info("session cache %.2f GiB (auto)%s", n / 2 ** 30, "" if n else ": too little memory left, so it saves nothing")
        return self._attach_store(n) if n and hasattr(self.backbone, "kv_arena") else n

    def _attach_store(self, nbytes: int) -> int:
        """The session cache's store in `nbytes` (a backbone whose saved state is its keys and values alone: the
        entries keep rows of it, and its graphs read and write them in place). Returns the budget it gives."""
        store = self.backbone.kv_arena(nbytes)
        self.sessions.attach(store)
        graphs = self._graphs()
        if graphs is not None and hasattr(graphs, "set_store"):
            graphs.set_store(store, self.sessions, capture=self._capture_on)
        return self.sessions.budget

    def _graph_hidden(self, plan: Plan, lazy: bool = True):
        """Head outputs at the last token of every branch from CUDA graphs (still on the device): a flat graph (one
        replay), else the sequence and branch graphs, or the session graphs for long prefixes the cache takes; None when
        the plan or its shape does not fit them (reads other than the last token after the final layer, or lengths
        beyond the graph ladders). `lazy=False` uses sequence and branch graphs only when they were captured already."""
        graphs = self._graphs()
        set_media = plan.attention == "set" and getattr(graphs, "set_media", False)   # pictures heading set sequences
        if graphs is None or (plan.vision is not None and not graphs.media and not set_media) or self._eager(plan):
            return None
        if plan.branch_media is not None:   # flat graphs only
            item = self._flat_item(plan, graphs) if hasattr(graphs, "run_flat") else None
            hidden = None if item is None else graphs.run_flat([item], media=[plan.branch_media])
            if hidden is None:
                return None
            head = plan.branch_reads(0)[0].head
            return self.heads[head](hidden) if head is not None else hidden
        if plan.attention == "set":   # one replay of all its sequences, read at every slot, on graphs that run "set"
            reads = [plan.branch_reads(b) for b in range(len(plan.suffixes))]
            if (not getattr(graphs, "set_attention", False) or (plan.vision is not None and not set_media)
                    or any(len(r) != 1 or r[0].layer is not FINAL or r[0].head != reads[0][0].head for r in reads)):
                return None
            media = {} if plan.vision is None else {"media": plan.vision}
            hidden = graphs.run_set(plan.suffixes, plan.segments, [r[0].positions for r in reads], lazy=lazy, **media)
            if hidden is None:
                return None
            head = reads[0][0].head
            return self.heads[head](hidden) if head is not None else hidden
        if not plan.prefix:   # sequences of their own: flat graphs under block attention (`_alone_items`), else none
            items = self._alone_items(plan, graphs) if hasattr(graphs, "run_flat") else None
            if items is None:
                return None
            hs = []
            for sel in self._flat_rounds(graphs, items):
                h = graphs.run_flat([items[k] for k in sel])
                if h is None:
                    return None
                hs.append(h)

            hidden = hs[0] if len(hs) == 1 else torch.cat(hs)
            head = plan.branch_reads(0)[0].head
            return self.heads[head](hidden) if head is not None else hidden
        blocks = _blocks(plan)
        if blocks and not getattr(graphs, _capability(plan), False):
            return None
        if self._branch_spots(plan) is not None:   # flat graphs only
            item = self._flat_item(plan, graphs) if hasattr(graphs, "run_flat") else None
            hidden = None if item is None else graphs.run_flat([item])
            if hidden is None:
                return None
            head = plan.branch_reads(0)[0].head
            return self.heads[head](hidden) if head is not None else hidden
        reads = {plan.branch_reads(b) for b in range(len(plan.suffixes))}
        if len(reads) != 1:
            return None
        (read,) = reads
        spots = self._spots(plan)
        if len(read) != 1 or read[0].layer is not FINAL or read[0].positions != (-1,) and spots is None:
            return None
        if (spots is None and self.sessions is not None
                and len(plan.prefix) >= self.sessions.min_tokens and self._session_ok(plan)):
            if hasattr(graphs, "run_session") or hasattr(graphs, "run_sflat"):
                # long prefixes resume from and save session states
                item = self._session_item(plan, *self.sessions.match(plan.prefix, plan.media_keys, chain(plan)))
                out = None
                if hasattr(graphs, "run_sflat"):
                    out = graphs.run_sflat([item])
                    if out is not None:
                        out = (out[0], out[1][0])   # a list of (position, snapshot), the earlier mark first
                if out is None and item.media is None and hasattr(graphs, "run_session"):
                    out = graphs.run_session(plan.prefix, plan.suffixes, item.entry, item.start, item.mark, item.earlier)
                if out is None:
                    return None
                hidden, snaps = out
                for pos, snap in session_saves(snaps, item.mark):
                    self.sessions.insert(self._entry(plan, snap, pos), parent=item.entry)
                head = read[0].head
                return self.heads[head](hidden) if head is not None else hidden
        item = self._flat_item(plan, graphs) if hasattr(graphs, "run_flat") else None
        if item is not None:
            hidden = graphs.run_flat([item])
            if hidden is not None:
                head = read[0].head
                return self.heads[head](hidden) if head is not None else hidden
        if spots is not None or blocks or not graphs.fits(len(plan.prefix), [len(s) for s in plan.suffixes]):
            return None
        if plan.vision is not None:
            if not hasattr(graphs, "run_media"):
                return None
            if plan.positions is None:
                plan.positions, plan.offset = self.backbone.vision_positions(plan.prefix, plan.vision)
            hidden = graphs.run_media(plan.prefix, plan.suffixes, plan.vision, plan.positions, plan.offset, lazy=lazy)
        else:
            hidden = graphs.run(plan.prefix, plan.suffixes, lazy=lazy)
        if hidden is None:
            return None
        head = read[0].head
        return self.heads[head](hidden) if head is not None else hidden

    def _flat_item(self, plan: Plan, graphs):
        """(prefix, branches, media) of a plan the flat graphs take, else None: every branch read at its last token
        after the final layer by the same head, text or media the backbone embeds, not one the session cache takes. A
        plan with block attention gets a fourth field, True, on graphs with `block_attention`; a plan read at several
        positions of its one branch (`_spots`) or of its branches (`_branch_spots`), on graphs with `read_spots`, a
        fourth (block attention) and a fifth (the positions)."""
        if not plan.suffixes or not plan.prefix or self._eager(plan):
            return None
        if plan.branch_media is not None and not self._media_graphs(plan, graphs):
            return None
        blocks = _blocks(plan)
        if blocks and not getattr(graphs, _capability(plan), False):
            return None
        bspots = self._branch_spots(plan)
        if bspots is not None:   # the session cache reads last tokens only
            if not getattr(graphs, "read_spots", False):
                return None
            tail = (_flag(plan) if blocks else False, bspots)
        else:
            reads = {plan.branch_reads(b) for b in range(len(plan.suffixes))}
            if len(reads) != 1:
                return None
            (read,) = reads
            spots = self._spots(plan)
            if spots is not None and (settings.batch_invariant or not getattr(graphs, "read_spots", False)):
                return None
            if len(read) != 1 or read[0].layer is not FINAL or read[0].positions != (-1,) and spots is None:
                return None
            if self.sessions is not None and len(plan.prefix) >= self.sessions.min_tokens and self._session_ok(plan):
                return None
            tail = (_flag(plan) if blocks else False, spots) if spots is not None else (_flag(plan),) if blocks else ()
        if plan.vision is None:
            if plan.positions is not None or plan.offset:
                return None
            return (plan.prefix, plan.suffixes, None) + tail
        if not graphs.media:
            return None
        if plan.positions is None:
            plan.positions, plan.offset = self.backbone.vision_positions(plan.prefix, plan.vision)
        return (plan.prefix, plan.suffixes, (plan.vision, plan.positions, plan.offset)) + tail

    def _media_graphs(self, plan: Plan, graphs) -> bool:
        """Whether the flat graphs take a plan with media inside its branches: a valid one, on graphs that write media
        rows (`branch_media`) of a backbone that embeds them."""
        try:
            _check_media(plan, self.backbone)
        except ValueError:
            return False
        return getattr(graphs, "branch_media", False)

    def _alone_items(self, plan: Plan, graphs):
        """Flat graph items of a plan without a prefix under block attention, one per branch: its whole sequence as the
        prefix, a copy of its last token as the branch, read at the sequence's last token (on graphs with
        `read_spots` or `alone_reads`), or wherever the branch is (on graphs with `read_rows`); None when the plan is
        not one of those or reads elsewhere."""
        if (plan.prefix or not _blocks(plan) or plan.attention == "set" or settings.batch_invariant or plan.branch_media
                or self._eager(plan)):
            return None
        if not ((getattr(graphs, "read_spots", False) or getattr(graphs, "alone_reads", False))
                and getattr(graphs, "block_attention", False)):
            return None
        if plan.vision is not None and not graphs.media:
            return None
        at = _places(plan)
        if at is None or not (_reads_last(plan) or getattr(graphs, "read_rows", False)):
            return None
        if plan.vision is None:
            return [(s, [s[-1:]], None, True, own) for s, own in zip(plan.suffixes, at)]
        if plan.positions is None:
            plan.positions, plan.offset = self._media_positions(plan)
        each = plan.vision if isinstance(plan.vision, list) else [plan.vision] * len(plan.suffixes)   # one per sequence
        return [(s, [s[-1:]], (v, pos, off), True, own)
                for s, v, pos, off, own in zip(plan.suffixes, each, plan.positions, plan.offset, at)]

    def _media_positions(self, plan: Plan):
        """Rotary positions of a plan holding media: its prefix's [3, P] and the offset after it; for a plan without a
        prefix, a list of each per sequence, the media in the head they share (the token types `vision` gives cover
        that head, the rest is text)."""
        if plan.prefix:
            return self.backbone.vision_positions(plan.prefix, plan.vision)
        pos, off = [], []
        for b, s in enumerate(plan.suffixes):
            v = plan.vision[b] if isinstance(plan.vision, list) else plan.vision   # "set": a list, one per sequence
            types = None if v is None else v.get("mm_token_type_ids")
            if types is not None:
                head = types.reshape(1, -1)
                v = dict(v, mm_token_type_ids=head.new_zeros(1, len(s)))
                v["mm_token_type_ids"][:, :head.shape[1]] = head
            p, o = self.backbone.vision_positions(s, v)
            pos.append(p)
            off.append(o)
        return pos, off

    @staticmethod
    def _flat_rounds(graphs, items) -> list[list[int]]:
        """Indices of flat graph items cut into rounds, in order, as many per replay as fit."""
        rounds, cur, size = [], [], None
        whole = getattr(graphs, "whole", lambda item: False)   # a request read at every position runs alone
        for k, item in enumerate(items):
            cost = graphs.flat_cost(item)
            grown = cost if size is None else tuple(x + y for x, y in zip(size, cost))
            if cur and (graphs.flat_rung(len(cur) + 1, *grown) is None or whole(item) or whole(items[cur[0]])):
                rounds.append(cur)
                cur, grown = [], cost
            cur.append(k)
            size = grown
        if cur:
            rounds.append(cur)
        return rounds

    def _run_flat(self, plans, skip=()) -> dict:
        """Plans of a round through flat graphs: as many per replay as fit, in order (a plan without a prefix under block
        attention as one item per branch, `_alone_items`); plans in `skip` are left out."""
        graphs = self._graphs()
        if graphs is None or not hasattr(graphs, "run_flat"):
            return {}
        entries = []
        for i, p in enumerate(plans):
            if i in skip:
                continue
            item = self._flat_item(p, graphs)
            if item is not None:
                entries.append((i, item))
            else:
                entries.extend((i, it) for it in self._alone_items(p, graphs) or ())
        parts, failed = {}, set()
        for sel in self._flat_rounds(graphs, [it for _, it in entries]):
            media = [plans[entries[k][0]].branch_media for k in sel]
            h = graphs.run_flat([entries[k][1] for k in sel], **({"media": media} if any(media) else {}))
            if h is None:
                failed.update(entries[k][0] for k in sel)
                continue
            at = 0
            for k in sel:
                i, item = entries[k]
                n = len(plans[i].suffixes) if len(item) < 5 else len(item[4]) if len(item[1]) == 1 else sum(map(len, item[4]))
                parts.setdefault(i, []).append(h[at: at + n])
                at += n

        out = {}
        for i, hs in parts.items():
            if i in failed:
                continue
            y = hs[0] if len(hs) == 1 else torch.cat(hs)
            head = plans[i].branch_reads(0)[0].head
            out[i] = self.heads[head](y) if head is not None else y
        return out

    def _sflat_reads_ok(self, p: Plan) -> bool:
        """A plan the session flat graphs can read: one the session cache takes (`_session_ok`), every branch read once,
        at its last token, after the final layer, by the same head."""
        if not p.suffixes or not self._session_ok(p):
            return False
        reads = {p.branch_reads(b) for b in range(len(p.suffixes))}
        if len(reads) != 1:
            return False
        (read,) = reads
        return len(read) == 1 and read[0].layer is FINAL and read[0].positions == (-1,)

    def shares_starts(self, plan: Plan) -> bool:
        """Whether a round runs a start this plan has in common with others of it once (`_shared_starts`): not a live
        stream's part, and only on session graphs that run as the engine is set (Gemma 4's do not under the
        batch-invariant products): those that take the smallest request there is."""
        graphs = self._graphs()
        return (plan.stream is None and self._sflat_reads_ok(plan) and hasattr(graphs, "run_sflat")
                and graphs.sflat_shape([SessionItem(plan.prefix[:1], [plan.prefix[:1]])]) is not None)

    def _session_item(self, plan: Plan, entry, start: int, trunk: int | None = None, cuts=()) -> SessionItem:
        """A plan as the session graphs take it, resuming from `entry` at `start`, or starting there from request `trunk`
        of its round. `cuts`: where other requests of the round start from it, saved as its own save points are."""
        graphs, media = self._graphs(), None
        if plan.vision is not None:
            if plan.positions is None:
                plan.positions, plan.offset = self._media_positions(plan)
            media = (plan.vision, plan.positions, plan.offset)
        shared = getattr(graphs, "shared_starts", False)
        if not cuts:
            marks = self.sessions.marks(len(plan.prefix), start, plan.media_keys)
            marks = marks if trunk is None else marks[-1:]
        elif shared and len(cuts) == 1 and trunk is None:   # room for a save point of its own beside the cut
            own = self.sessions.mark(len(plan.prefix), start, plan.media_keys) or 0
            marks = (*cuts, own) if own > cuts[0] else cuts   # the cut holds what one before it would
        else:
            marks = cuts
        return SessionItem(plan.prefix, plan.suffixes, entry, start, marks[-1] if marks else None,
                           marks[0] if shared and len(marks) > 1 else None, trunk, media)

    def _shared_starts(self, plans, skip=()) -> tuple[dict, dict]:
        """The starts plans of a batch round share beyond what the session cache holds of them (merge.shared_starts), in
        two levels on graphs with `shared_starts`, in one on others; none without the session cache, whose graphs carry
        the states."""
        takes = {i: p for i, p in enumerate(plans) if i not in skip and self.shares_starts(p)}
        held = {i: self.sessions.peek(p.prefix, p.media_keys, chain(p)) for i, p in takes.items()}
        return shared_starts(takes, held, 2 if getattr(self._graphs(), "shared_starts", False) else 1)

    def _run_sflat(self, plans, skip, shared=({}, {})) -> dict:
        """Plans of a round that the session cache takes through session flat graphs, as many per replay as fit: each
        resumes from the furthest state saved of its prefix and saves its own. A start several of them share (`shared`,
        `_shared_starts`) is computed once: a plan starts from its carrier's state inside the replay they share, and from
        what the carrier saved when it runs in a later one (always, on graphs without `shared_starts`)."""
        graphs = self._graphs()
        if self.sessions is None or not hasattr(graphs, "run_sflat"):
            return {}
        up, cuts = shared
        below: dict = {}
        for i, (a, _) in up.items():
            below.setdefault(a, []).append(i)

        def under(i):   # a carrier, those that start from it, those that start from them
            todo = [i]
            for j in todo:
                todo += sorted(below.get(j, ()), key=lambda m: up[m][1])
            return todo

        floor = self.sessions.min_tokens   # a prefix shorter than this is never looked up
        brief = {i for i in cuts if all(len(plans[j].prefix) < floor for j in under(i))}
        order, found = [], {}
        for i, p in enumerate(plans):
            if i in skip or i in up or not self._sflat_reads_ok(p):
                continue
            if i in cuts or len(p.prefix) >= floor:
                found[i] = self.sessions.match(p.prefix, p.media_keys, chain(p))
                order += under(i)
        # a save in one replay must not take away what a later replay of this round resumes from
        self.sessions.pinned.update(id(entry) for entry, _ in found.values() if entry is not None)
        out, saved, cur = {}, {}, {}   # head outputs, the entry each plan saved, the replay being filled
        depth = {}   # cuts before each plan of the replay in it: a request's prefix has two in all (SessionItem)

        def item(i):
            """Plan i as the replay being filled takes it. None when what it starts from is still to run or did not, and
            when the cuts leave it no save point MERGE_MIN_TOKENS or more past them: a later replay does."""
            p, own, depth[i] = plans[i], cuts.get(i, ()), 0
            if i in found:
                return self._session_item(p, *found[i], cuts=own)
            a, n = up[i]
            if a in cur and getattr(graphs, "shared_starts", False):
                depth[i] = depth[a] + cuts[a].index(n) + 1
                mark = self.sessions.mark(len(p.prefix), n, p.media_keys) or 0
                if depth[i] + len(own) < 2 or mark - max(own, default=n) < MERGE_MIN_TOKENS:
                    return self._session_item(p, None, n, trunk=list(cur).index(a), cuts=own)
            elif a in saved and n in saved[a].states:
                return self._session_item(p, saved[a], n, cuts=own)
            return None

        def replay():
            res = graphs.run_sflat(list(cur.values())) if cur else None
            if res is not None:
                self._sflat_done(plans, cur, shared, brief, res, out, saved)
            for i in cur:   # an entry its own request has replaced goes before the next replay saves
                found.pop(i, None)
            cur.clear()

        try:
            while order:
                later = []
                for i in order:
                    it = item(i)
                    if cur and it is not None and graphs.sflat_shape([*cur.values(), it]) is None:
                        replay()
                        it = item(i)
                    if it is None:
                        later.append(i)
                    else:
                        cur[i] = it
                replay()
                order = later if len(later) < len(order) else []   # none could run: what they start from did not
        finally:
            self.sessions.unpin()
        return out

    def _sflat_done(self, plans, cur, shared, brief, res, out, saved) -> None:
        """A replay's results: each plan's save points into the cache and into `saved`, its head outputs into `out`. What
        carriers in `brief` saved serves this round alone: no request of their group is long enough to look it up."""
        (up, cuts), (h, snaps) = shared, res
        for (i, it), snap in zip(cur.items(), snaps):   # before a head can fail: what they saved has an owner
            if i in up:   # it found its start in the round, not by a lookup (`SessionCache.match` counts those)
                self.sessions.hits += 1
                self.sessions.saved_tokens += it.start
            for pos, state in snap:
                entry = self._entry(plans[i], state, pos if self.sessions.store is not None else None)
                entry.shared = i in cuts
                if i in brief:
                    self.sessions.held.append(entry)
                else:
                    self.sessions.insert(entry, parent=it.entry)
                saved[i] = entry
                self.sessions.pinned.add(id(entry))   # plans of its group may resume from it in the next replay
        at = 0
        for i in cur:
            n = len(plans[i].suffixes)
            head = plans[i].branch_reads(0)[0].head
            out[i] = self.heads[head](h[at: at + n]) if head is not None else h[at: at + n]
            at += n

    def _graph_outputs(self, plan: Plan):
        y = self._graph_hidden(plan)
        if y is None:
            return None
        return self._layout(plan, y if self._kept(plan.branch_reads(0)[0].head) else y.float().cpu().tolist())

    def forward(self, plans: Sequence[Plan], mode: str = "graphs") -> tuple[list, list[str]]:
        """Head outputs of several plans in one round. "graphs" replays each plan's graphs back to back (one host sync
        at the end) and packs only the plans that do not fit them; "batch" runs the plans the flat graphs take together,
        one replay for as many as fit (no padding between them), and the rest as "graphs"; "packed" runs one packed
        forward over all of them; "alone" is "graphs" with every plan that does not fit packed by itself, so no plan's
        numbers depend on which others share the round (bit for bit the same answers at any load)."""
        outs, paths = self.forward_collect(self.forward_launch(plans, mode))
        for out in outs:
            if isinstance(out, Exception):
                raise out
        return outs, paths

    @_holding()
    def forward_launch(self, plans: Sequence[Plan], mode: str = "graphs"):
        """The first half of `forward`: the round's graphs are queued on the GPU and their head outputs start coming
        back to the host, without waiting (plans that do not fit the graphs are computed here, packed). The online
        batcher queues the next round before collecting this one, so the GPU does not wait for the host. In "batch",
        plans of the round with the same prefix run as one plan of all their branches (merge.py), the prefix once, and
        `forward_collect` hands each its own branches back (the same bits under the batch-invariant products, rounding
        otherwise, as any batching). With the session cache on, plans whose prefixes only start alike share the start
        (`_shared_starts`).
        Parts of live streams run first (`_streams`); one a stream refuses gets its error as its output. What runs with
        different LoRA adapters runs one adapter after another (`_parts`). When one of those rounds fails, each of its
        plans gets the error as its output, and the others their answers: a stream holds a part that ran."""
        apart = _parts(plans)
        if apart is not None:
            return _Apart([(places, self._launch_beside(parts, mode)) for places, parts in apart], len(plans))
        live = [i for i, p in enumerate(plans) if p is not None and p.stream is not None]
        if not live:
            return self._round(plans, mode)
        outs, ways = zip(*self._streams([plans[i] for i in live]))   # an error here is its request's, not its round's
        rounds = [([(i, 0) for i in live], (outs, ways, None, None))]
        rest = [i for i in range(len(plans)) if i not in live]
        if rest:
            rounds.append(([(i, 0) for i in rest], self._launch_beside([plans[i] for i in rest], mode)))
        return _Apart(rounds, len(plans))

    def _launch_beside(self, plans, mode: str):
        """One round of several (`_Apart`), launched or failed."""
        try:
            return self.forward_launch(plans, mode)
        except Exception as exc:
            return _failed(exc, len(plans))

    @_giving_way
    def _round(self, plans, mode: str):
        """`forward_launch` of plans that run in one round: no part of a live stream, which must not run twice."""
        self._lend(plans)
        merged = None
        if mode == "batch" and sum(p is not None for p in plans) > 1:
            groups = self._worth_merging(group(plans), plans)
            if any(len(parts) > 1 for _, parts in groups):
                merged, plans = (groups, len(plans)), [g for g, _ in groups]
        plans = [_rooted(p) for p in plans]
        outs: list[Any] = [None] * len(plans)
        paths = ["packed"] * len(plans)
        rest = list(range(len(plans)))
        copies = None
        if mode in ("graphs", "alone", "batch"):
            ys, rest = {}, []
            batched = {}
            if mode == "batch":
                shared = self._shared_starts(plans)
                batched = self._run_flat(plans, skip={*shared[0], *shared[1]})
                batched.update(self._run_sflat(plans, batched, shared))
            ys.update(batched)
            for i, p in enumerate(plans):
                if i in batched:
                    continue
                # with the batch-invariant products a plan the flat graphs do not take is packed: the sequence and
                # branch graphs cut their key blocks where their padding ends
                y = None if settings.batch_invariant else self._graph_hidden(p, lazy=mode != "batch")
                if y is None:
                    rest.append(i)
                else:
                    ys[i] = y
            if ys:
                copies = {i: self._host(y, plans[i].branch_reads(0)[0].head) for i, y in ys.items()}
                copies = (copies, copies_done(self.backbone.device), {i: self._counts(plans[i]) for i in ys})
                for i in ys:
                    paths[i] = "graph"
        if rest and mode == "alone":
            for i in rest:
                outs[i] = self.run_plans([plans[i]])[0][0]
        elif rest:
            before = self._inside_counts()
            packed, _ = self.run_plans([plans[i] for i in rest])
            path = self._inside_path(before)
            for i, br in zip(rest, packed):
                outs[i] = br
                paths[i] = path
        return outs, paths, copies, merged

    def _worth_merging(self, groups: list, plans: list) -> list:
        """merge.group's groups with those left apart whose merged plan the graphs of one replay would not take while
        each of its plans would: a short shared prefix saves less than the graphs do (with no graphs, merging always
        saves)."""
        graphs = self._graphs()
        if graphs is None or not hasattr(graphs, "run_flat"):
            return groups

        def fits(p) -> bool:
            p = _rooted(p)
            item = self._flat_item(p, graphs)
            if item is not None:
                return graphs.flat_shape([item]) is not None
            return (hasattr(graphs, "sflat_shape") and self._sflat_reads_ok(p)
                    and graphs.sflat_shape([SessionItem(p.prefix, p.suffixes)]) is not None)

        out = []
        for g, parts in groups:
            if len(parts) > 1 and not fits(g) and all(fits(plans[i]) for i, _ in parts):
                out.extend((plans[i], [(i, n)]) for i, n in parts)
            else:
                out.append((g, parts))
        return out

    @_holding(switch=False)
    def forward_collect(self, launched) -> tuple[list, list[str]]:
        """The second half of `forward`: wait for the round's head outputs and lay them out per branch and read."""
        if isinstance(launched, _Apart):
            got, paths = {}, ["graph"] * launched.n
            for places, part in launched.rounds:
                try:
                    outs, ways = self.forward_collect(part)
                except Exception as exc:
                    outs, ways, *_ = _failed(exc, len(places))
                got.update(zip(places, outs))
                for (i, _), way in zip(places, ways):
                    paths[i] = way if way != "graph" else paths[i]
            return _whole(got, launched.n), paths
        outs, paths, copies, merged = launched
        if copies is not None:
            host, done, counts = copies
            if done is not None:
                done.synchronize()
            for i, y in host.items():
                outs[i] = _split(y.tolist(), counts[i])
        if merged is not None:   # each plan of a merged group its own branches and its group's path
            groups, n = merged
            outs = split(outs, groups, n)
            paths = _group_paths(paths, groups, n)
        return outs, paths

    @_holding(switch=False)
    def _run_one(self, plan):
        self._lend([plan])
        plan = _rooted(plan)
        if plan.stream is not None:
            before = self.live_paths["graph"]
            out = self.run_plans([plan])[0][0]
            return out, "graph" if self.live_paths["graph"] > before else "packed"
        if settings.batch_invariant or plan.also:
            outs, paths = self.forward([plan], "batch" if settings.batch_invariant else "graphs")
            return outs[0], paths[0]
        branches = self._alone([plan])
        if branches is None:
            before = self._inside_counts()
            out = self.run_plans([plan])[0][0]
            return out, self._inside_path(before)
        return branches, "graph"

    @_holding()
    def _alone(self, plans):
        """The one plan of `plans` from the graphs (`_graph_outputs`), None when they do not take it."""
        return self._graph_outputs(plans[0])

    def _inside_counts(self):
        """The micro-batches a backbone that replays graphs inside its own forward has run each way, or None."""
        counts = getattr(self.backbone, "forward_counts", None)
        return dict(counts) if counts is not None else None

    def _inside_path(self, before) -> str:
        """"graph" when every micro-batch since `before` (`_inside_counts`) came from the backbone's graphs."""
        now = self._inside_counts()
        if before is not None and now["packed"] == before["packed"] and now["graph"] > before["graph"]:
            return "graph"
        return "packed"

    def decide(self, request, **options):
        """Answer one request (a SystemOneRequest): (the response, the server's record of it). The record's `path` is
        `graph` when the request ran in a CUDA graph, and `timing` splits its time into planning and the forward.
        `options` go to the family's `plan` and `finish`."""
        t0 = time.perf_counter()
        # the vision tower is queued as soon as the format has the images (one request at a time: the online batcher's
        # planner threads do not touch the device), so it runs while the host tokenizes and stages the request
        start = getattr(self.backbone, "start_vision", None)
        if self.sessions is not None:   # the cache may hold the pictures already: the round runs the others
            start = None
        check_limits(self.format, request)
        plan = self.format.plan(request, start_vision=start, **options)
        if start is not None and plan.vision is not None and not isinstance(plan.vision, list):
            start(plan.vision)
        t1 = time.perf_counter()
        branches, path = self._run_one(plan)
        while (nxt := self.format.follow_up(request, plan, branches, **options)) is not None:
            plan = nxt
            branches, path = self._run_one(plan)
        t2 = time.perf_counter()
        response, meta = self.format.finish(request, plan, branches, **options)
        meta["timing"] = {"plan_s": t1 - t0, "forward_s": t2 - t1, "total_s": time.perf_counter() - t0}
        meta["path"] = path
        return response, meta

# SPDX-License-Identifier: Apache-2.0
