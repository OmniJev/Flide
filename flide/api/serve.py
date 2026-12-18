"""`flide serve`: load a checkpoint and serve the System One API.

Options a family does not use are left out of its constructor, so one
command line serves every family.
"""
from __future__ import annotations

import argparse
import functools
import gc
import inspect
import logging
import os
import shutil
import subprocess
from pathlib import Path

from ..runtime.env import default_device, visible_devices
from ..runtime.session import cache_size as _cache_size
from ..runtime.offline import parse_kv

log = logging.getLogger("flide.serve")


def _family_options(cls, options: dict) -> dict:
    params = inspect.signature(cls.__init__).parameters
    if any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values()):
        return options
    dropped = sorted(k for k in options if k not in params)
    if dropped:
        log.info("format %s does not take %s", cls.name, ", ".join(dropped))
    return {k: v for k, v in options.items() if k in params}


def default_name(model: str) -> str:
    """Directory name for a local path, the model's own for a snapshot in the Hub cache; for a Hub id, the parts after
    the owner (Qwen/Qwen3.5-4B -> Qwen3.5-4B)."""
    if Path(model).exists():
        p = Path(model.rstrip("/"))
        if p.parent.name == "snapshots" and p.parent.parent.name.startswith("models--"):
            return "--".join(p.parent.parent.name.split("--")[2:])
        return p.name
    parts = model.split("/")
    return "-".join(parts[1:]) if len(parts) > 1 else model


def lora_dirs(specs: list[str], model_dir: str, taken: set[str]) -> dict[str, str]:
    """`--lora NAME=PATH` as {name: the directory the adapter runs from}, each a peft adapter whose base checkpoint is
    `model_dir`'s (the same files): the processes share those weights. `taken`: names already served."""
    from .. import lora
    from ..runtime.engine import resolve_model

    if (Path(model_dir) / lora.SUB / lora.CONFIG).is_file():
        raise SystemExit("--lora: --model is itself a LoRA adapter; give its base checkpoint as --model")
    out = {}
    for spec in specs:
        name, sep, path = spec.partition("=")
        if not sep or not name or not path:
            raise SystemExit(f"--lora {spec!r}: give NAME=PATH")
        if name in out or name in taken:
            raise SystemExit(f"--lora {name}: the name is already served")
        d = resolve_model(path)
        if not (Path(d) / lora.SUB / lora.CONFIG).is_file():
            raise SystemExit(f"--lora {name}: {path} holds no LoRA adapter ({lora.CONFIG})")
        if not _same_checkpoint(d, model_dir):
            raise SystemExit(f"--lora {name}: its base model is not the checkpoint of --model {model_dir} (give --model "
                             "as the adapter's adapter_config.json names it)")
        out[name] = d
    return out


def _same_checkpoint(adapter_dir: str, model_dir: str) -> bool:
    """Whether an adapter's directory reads `model_dir`'s configuration and weight files (it links its base's)."""
    files = [Path(model_dir) / "config.json", *Path(model_dir).glob("*.safetensors*")]
    return all(os.path.realpath(Path(adapter_dir) / f.name) == os.path.realpath(f) for f in files)


def freeze_heap() -> None:
    """Collect once, then keep every object alive after loading (module wrappers, tokenizer tables, captured graphs)
    out of the collector's view. A full collection then visits only what requests make: a few milliseconds where it
    took close to 300 under load, all of it with the GPU thread waiting for the interpreter and the GPU idle."""
    gc.collect()
    gc.freeze()


def build_batcher(engine_options: dict, batcher_options: dict):
    """Load the model and start its batcher (in the GPU process of a replica)."""
    from ..runtime.engine import Engine
    from ..runtime.online import Batcher, RadixBatcher

    cls = RadixBatcher if engine_options.get("experimental_prefix_tree") else Batcher
    batcher = cls(Engine(**engine_options), **batcher_options)
    freeze_heap()
    return batcher


def _gpus(replicas: int, tp: int, device: str) -> list[str]:
    """The device mask of each replica: `tp` consecutive GPUs of those visible, from `device` (cuda:N) on."""
    ids = visible_devices()
    if ids is None:

        out = (subprocess.run(["nvidia-smi", "--query-gpu=index", "--format=csv,noheader"], capture_output=True,
                              text=True) if shutil.which("nvidia-smi") else None)
        ids = out.stdout.split() if out is not None and out.returncode == 0 else None
    if ids is None:   # no nvidia-smi (ROCm) or it failed: torch's count, which needs no context on the GPU
        import torch

        ids = [str(i) for i in range(torch.cuda.device_count())]
    first = int(device.partition(":")[2] or 0)
    ids = ids[first:]
    if len(ids) < replicas * tp:
        raise SystemExit(f"--replicas {replicas} with --tp {tp} needs {replicas * tp} GPUs from {device} on; "
                         f"{len(ids)} visible")
    return [",".join(ids[i * tp:(i + 1) * tp]) for i in range(replicas)]


def run(args) -> None:
    import uvicorn

    from .. import formats, settings
    from ..runtime.engine import Engine, model_config, resolve_model
    from .admission import Admission
    from .server import create_app

    if args.max_queued_requests is not None and args.max_running_requests is None:
        raise SystemExit("--max-queued-requests requires --max-running-requests")
    admission = (Admission(args.max_running_requests, args.max_queued_requests)
                 if args.max_running_requests is not None else None)
    if args.max_media_mb is not None:   # in the environment too, for the planning processes of --frontends
        if not args.max_media_mb > 0:
            raise SystemExit("--max-media-mb is a positive number")
        os.environ["FLIDE_MAX_MEDIA_MB"] = str(args.max_media_mb)
        settings.max_media_bytes = int(args.max_media_mb * 2 ** 20)
    if args.api_key:   # in the environment too, for the processes of --frontends (FLIDE_API_KEY works alone)
        os.environ["FLIDE_API_KEY"] = args.api_key
    if args.no_meta:
        os.environ["FLIDE_NO_META"] = "1"
    if args.vllm_kv:   # in the environment too, for the planning processes of --frontends
        from ..integrations.vllm_kv import ENV

        os.environ[ENV] = os.path.abspath(args.vllm_kv)
        if not args.session_cache_gb:   # vLLM's keys and values go to the session cache
            args.session_cache_gb = "auto"
        if args.session_min_tokens is None:   # agent conversations are often shorter than the default floor
            args.session_min_tokens = 256
    try:
        settings.validate_prefix_tree_options(
            args.experimental_prefix_tree, args.session_mark_dtype, args.batch_invariant
        )
    except ValueError as exc:
        raise SystemExit(str(exc)) from None
    model_dir = resolve_model(args.model)
    family = formats.detect(model_dir, model_config(model_dir), args.format)
    if args.replicas > 1:
        refused = [flag for on, flag in ((not args.device.startswith("cuda"), f"--device {args.device}"),
                                         (args.vllm_kv, "--vllm-kv")) if on]
        if refused:
            raise SystemExit(f"--replicas does not run with {', '.join(refused)}")
    loras = {}
    if args.lora:
        refused = [flag for on, flag in ((args.frontends > 0, "--frontends"), (args.replicas > 1, "--replicas"),
                                         (args.tp > 1, "--tp"),
                                         (args.vllm_kv, "--vllm-kv"), (args.quantize == "int8", "--quantize int8"),
                                         (args.experimental_prefix_tree, "--prefix-tree"),
                                         (args.session_cache_gb, "--session-cache-gb")) if on]
        if refused:
            raise SystemExit(f"--lora does not run with {', '.join(refused)} yet")
        if family.merge_lora:
            raise SystemExit(f"--lora: the {family.name} release serves adapters merged into its weights")
        taken = {args.name or default_name(args.model), "jev-latest", *family.aliases}
        loras = lora_dirs(args.lora, model_dir, taken)
    if args.experimental_prefix_tree and not args.session_cache_gb:
        args.session_cache_gb = "auto"
    options = {"calibration": args.calibration, "max_branch_tokens": args.max_branch_tokens,
               "max_request_tokens": args.max_request_tokens, "media_root": args.media_root,
               "allow_media_urls": args.allow_media_urls or None,
               **parse_kv(args.format_arg)}
    options = {k: v for k, v in options.items() if v is not None}
    name = args.name or default_name(args.model)
    exp_kw = (
        {"experimental": {"prefix_tree": True, "session_mark_dtype": args.session_mark_dtype}}
        if args.experimental_prefix_tree
        else {}
    )
    if args.replicas > 1:   # one GPU process per replica, each loading the model on its own GPUs
        from . import frontend

        gpus = _gpus(args.replicas, args.tp, args.device)
        fronts = frontend.start(args.frontends or 2 * args.replicas, model_dir, family.name,
                                _family_options(family, options), name, args.host, args.port, args.planners,
                                args.access_log, replicas=args.replicas, slack=args.route_slack,
                                admission=admission is not None, **exp_kw)
        engine_options = dict(model=model_dir, format=family.name, device="cuda:0", dtype=args.dtype, budget=args.budget,
                              backbone_options={"cuda_graphs": not args.no_cuda_graphs, "quantize": args.quantize,
                                                "tp": args.tp},
                              session_cache_gb=args.session_cache_gb, session_min_tokens=args.session_min_tokens,
                              prefill_chunk=args.prefill_chunk, batch_invariant=args.batch_invariant,
                              stream_cache_gb=args.stream_cache_gb,
                              experimental_prefix_tree=args.experimental_prefix_tree,
                              session_mark_dtype=args.session_mark_dtype,
                              **_family_options(family, options))
        batcher_options = dict(planners=args.planners, window_ms=args.batch_window_ms, gather_ms=args.gather_ms)
        limits = (args.max_running_requests, args.max_queued_requests) if admission is not None else None
        return frontend.serve_replicas(functools.partial(build_batcher, engine_options, batcher_options), gpus, fronts,
                                       limits)
    fronts = None
    if args.frontends > 0:   # the front ends load their tokenizers while the GPU process loads the model
        from . import frontend

        fronts = frontend.start(args.frontends, model_dir, family.name, _family_options(family, options), name,
                                args.host, args.port, args.planners, args.access_log, admission=admission is not None,
                                **exp_kw)
    union = None
    if loras:   # the adapters' LoRA beside the base weights, read once, one adapter in their slots at a time
        from .. import lora

        read_on = args.device if str(args.device).startswith("cuda") else "cpu"   # a platform's device: safetensors
        union = lora.Union({n: lora.Adapter(d, read_on) for n, d in loras.items()})   # reads on torch's devices only
        log.info("serving %d LoRA adapters on %s: %s", len(loras), name, ", ".join(loras))
    shared = {}
    if args.vllm_kv:   # the vLLM process's weights too, where the backbone builds on them (backbones/load.share_into)
        from .. import backbones

        kind = model_config(model_dir).model_type
        try:
            takes = getattr(backbones.get(kind), "vllm_weights", False)
        except ValueError:
            takes = False
        if takes:
            shared = {"vllm_weights": os.path.abspath(args.vllm_kv)}
        else:
            log.info("--vllm-kv: %s reads its own copy of the weights; vLLM's are shared with dense Qwen2.5 and Qwen3", kind)
    engine = Engine(model_dir, format=family.name, device=args.device, dtype=args.dtype, budget=args.budget,
                    backbone_options={"cuda_graphs": not args.no_cuda_graphs, "quantize": args.quantize, "tp": args.tp,
                                      **shared},
                    session_cache_gb=args.session_cache_gb, session_min_tokens=args.session_min_tokens,
                    prefill_chunk=args.prefill_chunk, batch_invariant=args.batch_invariant, adapters=union,
                    stream_cache_gb=args.stream_cache_gb,
                    experimental_prefix_tree=args.experimental_prefix_tree,
                    session_mark_dtype=args.session_mark_dtype,
                    **_family_options(family, options))
    from ..runtime.online import Batcher, RadixBatcher

    batcher_cls = RadixBatcher if args.experimental_prefix_tree else Batcher
    batcher = batcher_cls(engine, planners=args.planners, window_ms=args.batch_window_ms, gather_ms=args.gather_ms)
    others = {}
    for n, d in loras.items():   # each with its own family, prompts and heads; the calibration file next to it
        fam = formats.detect(d, model_config(d), None)
        eng = Engine(d, format=fam.name, device=args.device, budget=args.budget, share=engine, adapter=n,
                     **_family_options(fam, {**options, "calibration": None}))
        others[n] = (eng, Batcher(eng, planners=args.planners, window_ms=args.batch_window_ms,
                                  gather_ms=args.gather_ms))
    freeze_heap()
    if fronts is not None:
        return frontend.serve(batcher, fronts, admission)
    app = create_app(engine, model_name=name, batcher=batcher, admission=admission, others=others or None)
    uvicorn.run(app, host=args.host, port=args.port, log_level="info", access_log=args.access_log)


def _nonnegative_int(value: str) -> int:
    number = int(value)
    if number < 0:
        raise argparse.ArgumentTypeError("must be zero or greater")
    return number


def _positive_int(value: str) -> int:
    number = int(value)
    if number <= 0:
        raise argparse.ArgumentTypeError("must be greater than zero")
    return number


def add_parser(sub) -> None:
    s = sub.add_parser("serve", help="start the System One API server", description=__doc__)
    s.add_argument("--model", required=True, help="local directory or Hub repository id")
    s.add_argument("--format", default=None, help="model family (default: detected from the checkpoint)")
    s.add_argument("--format-arg", action="append", metavar="KEY=VALUE", help="family option")
    s.add_argument("--name", default=None, help="model name reported by the API (default: from --model)")
    s.add_argument("--lora", action="append", metavar="NAME=PATH",
                   help="also serve this LoRA adapter (peft, on --model's checkpoint) as model NAME; repeat for several. "
                        "The base weights are read once and the adapters take turns: a GPU round runs one of them")
    s.add_argument("--calibration", default=None, help="calibration.json (default: the one next to the weights)")
    s.add_argument("--device", default=default_device(),
                   help="cuda:N, or mlx: the GPU of a Mac with Apple silicon through MLX (the default there), or "
                        "NAME:N, the device of a platform a package registers as NAME")
    s.add_argument("--dtype", default=None, help="default: the family's own, else bfloat16; float16 on a Mac with --quantize int8")
    s.add_argument("--media-root", default=None,
                   help="directory that local media paths in requests resolve against (without it, only base64)")
    s.add_argument("--allow-media-urls", action="store_true",
                   help="fetch media that requests give as http(s) URLs; the server then reaches any address it can")
    s.add_argument("--max-media-mb", type=float, default=None,
                   help="largest image or video a request may carry, in MiB once decoded (default 64)")
    s.add_argument("--no-cuda-graphs", action="store_true", help="run every request eagerly")
    s.add_argument("--batch-invariant", action="store_true",
                   help="batch-invariant products: every request gets the same bits at any load (slower)")
    s.add_argument("--quantize", default=None, choices=["fp8", "int8"],
                   help="decoder weights in 8 bits with per-row scales, inputs scaled per token: fp8 (compute capability "
                        "8.9+) or int8 (8.0+); on a Mac, int8 is 8-bit weights in groups of 64; changes the numbers a "
                        "little")
    s.add_argument("--tp", type=int, default=1,
                   help="tensor parallel over this many GPUs, --device and the ones after it (Qwen2, Qwen3, Qwen3.5 and "
                        "Gemma 4 dense models)")
    s.add_argument("--replicas", type=_positive_int, default=1,
                   help="one copy of the model on each of this many GPUs, --device and the ones after it (--tp GPUs "
                        "each); a request goes to the replica that served the start of its state, so an agent's next "
                        "step resumes from its saved state (front ends default to 2 per replica)")
    s.add_argument("--route-slack", type=_nonnegative_int, default=8,
                   help="with --replicas: send a request to the replica that served the start of its state unless "
                        "that one holds this many more requests in flight than the least busy")
    s.add_argument("--budget", type=_positive_int, default=None,
                   help="tokens per micro-batch (default 65536, or 16384 on a card of 24 GB or less)")
    s.add_argument("--max-branch-tokens", type=int, default=None)
    s.add_argument("--max-request-tokens", type=int, default=None)
    s.add_argument("--session-cache-gb", type=_cache_size, default=0.0,
                   help="GPU memory for saved prefix states; a request that extends an earlier prefix resumes from it; auto: the memory left once the model is up")
    s.add_argument("--stream-cache-gb", type=float, default=2.0,
                   help="GPU memory for the states of live streams (stream_id); past it the streams fed least recently are let go")
    s.add_argument("--session-min-tokens", type=int, default=None,
                   help="shortest prefix the session cache saves (default: by model size, 2048 to 256)")
    s.add_argument("--prefix-tree", dest="experimental_prefix_tree", action="store_true",
                   help="[experimental] enable single-pass prefix-tree forking and Patricia RadixKVArena (default off; "
                        "keeps default 2-span kernels untouched and stores bit-exact fp32 checkpoints)")
    s.add_argument("--session-mark-dtype", default="fp32", choices=["fp32", "bf16"],
                   help="[experimental] Gated DeltaNet checkpoint precision for --prefix-tree: fp32 "
                        "(default, bit-exact) or bf16 (opt-in, 2x smaller mark HBM; refused with --batch-invariant)")
    s.add_argument("--prefill-chunk", type=int, default=0,
                   help="run a prefix longer than this many tokens in chunks of it on the packed path, so a forward's activations stay bounded (a multiple of 64; 0, the default: whole). Qwen3.5 without --tp; with CUDA graphs on, the packed path takes prefixes past 16384 tokens. LFM2 and LFM3 run a prefix whole and its per-token work in chunks of it")
    s.add_argument("--vllm-kv", default=None, metavar="DIR",
                   help="the directory of a vLLM server's FlideConnector on this GPU: a request's vllm_ref asks its "
                        "questions after that vLLM request's conversation, from vLLM's keys and values; Qwen2.5 and "
                        "Qwen3 also run on vLLM's copy of the weights")
    s.add_argument("--planners", type=int, default=4, help="CPU threads that render and tokenize requests")
    s.add_argument("--frontends", type=int, default=0,
                   help="HTTP front-end processes (each plans and finishes requests with its own planners); 0 serves "
                        "from the GPU process itself")
    s.add_argument("--max-running-requests", type=_positive_int,
                   help="maximum admitted states from planning through finishing, shared by all HTTP front ends")
    s.add_argument("--max-queued-requests", type=_nonnegative_int,
                   help="maximum states waiting for a running slot; return HTTP 429 when full; requires "
                        "--max-running-requests (zero disables waiting)")
    s.add_argument("--batch-window-ms", type=float, default=0.0,
                   help="wait this long after the first waiting request for more to join its GPU round")
    s.add_argument("--gather-ms", type=float, default=None,
                   help="wait up to this long for requests still being planned to join a round (default 2)")
    s.add_argument("--api-key", default=None,
                   help="require 'Authorization: Bearer KEY' on every route but /health (or set FLIDE_API_KEY)")
    s.add_argument("--no-meta", action="store_true", help="answers without the family's metadata and timings")
    s.add_argument("--host", default="0.0.0.0")
    s.add_argument("--port", type=int, default=8000)
    s.add_argument("--access-log", action="store_true",
                   help="log every request (off by default: at hundreds of requests a second the lines cost CPU)")
    s.set_defaults(func=run)

# SPDX-License-Identifier: Apache-2.0
