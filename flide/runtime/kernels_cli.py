"""`flide kernels`: export, seed, merge, pack and inspect kernel bundles (runtime/kcache.py). Export warms
models through the engine, which itself reads bundles at start, so the command sits above both."""
from __future__ import annotations

import gc
import logging
import os
import shutil
import tarfile
import tempfile
import time
from pathlib import Path

from .kcache import (_Calls, _pack, _Recorder, cache_dir, hold_picks, info, merge, pack, seed, warm_blocks, warm_counts,
                     warm_requests)

log = logging.getLogger("flide.kernels")


def export(args) -> None:
    """Warm each model in a fresh cache directory and pack every kernel that ran; the directory goes once they are packed
    (or the export stops)."""
    tmp = tempfile.mkdtemp(prefix="flide-kernels-")
    try:
        _export(args, tmp)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def _export(args, tmp: str) -> None:
    os.environ["TRITON_CACHE_DIR"] = tmp
    os.environ["TRITON_STORE_BINARY_ONLY"] = "1"
    os.environ["TRITON_DISABLE_LINE_INFO"] = "1"   # line tables name this machine's source paths
    import torch
    from triton import knobs

    from .engine import Engine

    if args.tuning:
        held = hold_picks(args.tuning)
        if not held:
            raise SystemExit(f"--tuning {args.tuning}: no bundle there for this GPU and Triton")
        log.info("%d autotuner picks held from %s", held, args.tuning)
    rec = _Recorder()
    knobs.runtime.jit_post_compile_hook = rec
    for model in args.model:
        t0 = time.perf_counter()
        opts = {"cuda_graphs": True, "quantize": args.quantize}
        if args.no_weights:
            opts["loader"] = "none"
        with _Calls() as calls:
            eng = Engine(model, format=args.format, device=args.device, dtype=args.dtype, capture=True,
                         session_cache_gb=1.0 if args.sessions or args.prefix_tree else 0.0,
                         experimental_prefix_tree=args.prefix_tree, backbone_options=opts)
            warm_blocks(eng)
            warm_requests(eng)
        n = len(rec.seen)
        warm_counts(calls, eng.budget)
        own = getattr(eng.backbone, "warm_counts", None)   # a backbone's own kernels that take a round's counts
        if own is not None:
            own()
        log.info("%s warm in %.1fs, %d kernels so far (%d of them at other counts)", model, time.perf_counter() - t0,
                 len(rec.seen), len(rec.seen) - n)
        del eng, calls, own   # `own` is bound to the backbone: kept, it holds the model through the next one's load
        gc.collect()
        torch.cuda.empty_cache()
    knobs.runtime.jit_post_compile_hook = None
    n, missing = _pack(rec, Path(args.out))
    out = Path(args.out)
    print(f"{out}: {n} kernels, {out.stat().st_size / 1e6:.1f} MB" + (f", {missing} not found in the cache" if missing else ""))
    marks = {str(Path.home()).encode(), b"site-packages", os.getcwd().encode()} - {b"/", b""}
    with tarfile.open(out, "r:*") as tar:
        named = [m.name for m in tar.getmembers() if m.isfile() and any(x in tar.extractfile(m).read() for x in marks)]
    if named:
        print(f"{len(named)} files name a path of this machine, e.g. {named[0]}")


def add_parser(sub) -> None:
    k = sub.add_parser("kernels", help="kernel bundles: compile once, start without compiling elsewhere")
    ks = k.add_subparsers(dest="kernels_command", required=True)
    e = ks.add_parser("export", help="warm models in a fresh cache and pack the compiled kernels")
    e.add_argument("--model", required=True, action="append")
    e.add_argument("--out", required=True)
    e.add_argument("--format", default=None)
    e.add_argument("--device", default="cuda:0")
    e.add_argument("--dtype", default=None, help="default: the family's own, else bfloat16")
    e.add_argument("--sessions", action="store_true", help="also compile the session (save / resume) path")
    e.add_argument("--prefix-tree", action="store_true",
                   help="also compile the prefix tree's kernels (serve --prefix-tree, the session cache with it)")
    e.add_argument("--no-weights", action="store_true", help="build each model from its config, weights unread")
    e.add_argument("--quantize", default=None, choices=["fp8", "int8"], help="the kernels of 8-bit serving")
    e.add_argument("--tuning", default=None, metavar="BUNDLES",
                   help="start the autotuners from these bundles' picks (files or directories, ':'-separated)")
    e.set_defaults(func=export)
    s = ks.add_parser("seed", help="file a bundle's kernels into this machine's kernel cache")
    s.add_argument("bundle")
    s.set_defaults(func=lambda a: print(f"{seed(a.bundle)} kernels added to {cache_dir()}"))
    m = ks.add_parser("merge", help="unite bundles made with the same Triton on the same GPU")
    m.add_argument("out")
    m.add_argument("bundles", nargs="+")
    m.set_defaults(func=merge)
    p = ks.add_parser("pack", help="one archive from the bundles of several GPUs and Triton versions")
    p.add_argument("out")
    p.add_argument("bundles", nargs="+")
    p.set_defaults(func=lambda a: print(f"{a.out}: {pack(Path(a.out), a.bundles)} kernels, "
                                        f"{Path(a.out).stat().st_size / 1e6:.1f} MB"))
    i = ks.add_parser("info", help="what a bundle holds")
    i.add_argument("bundle")
    i.set_defaults(func=info)

# SPDX-License-Identifier: Apache-2.0
