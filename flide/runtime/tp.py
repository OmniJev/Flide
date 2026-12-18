"""Tensor parallelism over the GPUs of one machine.

Every rank holds the whole model except the decoder's projections, which are cut by heads (attention and Gated
DeltaNet) and by columns (MLP): the products that read a layer's input keep their rank's output rows, the products
that write the residual stream (MLP down, Gated DeltaNet out, attention o) keep the matching input columns and add
their partial sums across ranks (one all-reduce each, inside the CUDA graphs too). Everything else (embeddings,
norms, the vision tower, the head) is the same on every rank, so every rank computes the same residual stream.

Rank 0 is the engine. Its backbone and request graphs are wrapped so that every call that runs the model (forward,
graph replays, captures) is first sent to the other ranks, which make the same call on their own shard with the same
arguments, then run on rank 0; the collectives inside meet in the same order. A packed forward is sent as its jobs
(each rank packs them again). Calls are serialized by a lock, so threads cannot reorder them between ranks.
"""
from __future__ import annotations

import inspect
import logging
import socket
import threading
import traceback
from importlib import metadata

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from .. import backbones, settings
from ..backbones.parallel import RowParallel, capture_mode, split, world  # noqa: F401
from ..kernels import launcher
from . import kcache
from ..backbones.pack import pack

log = logging.getLogger("flide.tp")
GROUP = "flide.tp"   # entry points: a device type's tensor-parallel launcher, from its backbone plugin

MIRRORED_GRAPH_CALLS = {"run", "run_flat", "run_sflat", "run_media", "run_session", "capture", "capture_all",
                        "capture_flat", "capture_sessions", "capture_sflat", "capture_tree", "reset", "restore",
                        "extend"}


class _Mirror:
    """Rank 0's object (backbone or request graphs), with the calls in `calls` sent to the other ranks first."""

    def __init__(self, local, target: str, calls, link: "_Link"):
        object.__setattr__(self, "_local", local)
        object.__setattr__(self, "_target", target)
        object.__setattr__(self, "_calls", calls)
        object.__setattr__(self, "_link", link)

    def __getattr__(self, name):
        attr = getattr(self._local, name)
        if name not in self._calls or not callable(attr):
            return attr
        link, target = self._link, self._target

        def call(*args, **kwargs):
            with link.lock:
                link.send(target, name, args, kwargs)
                return attr(*args, **kwargs)
        return call

    def __setattr__(self, name, value):
        setattr(self._local, name, value)


class TPBackbone(_Mirror):
    def __init__(self, local, link: "_Link"):
        super().__init__(local, "bb", (), link)
        object.__setattr__(self, "_graphs", None)

    def forward(self, b, pad_to=None):
        with self._link.lock:
            self._link.send("bb", "forward", (b.jobs,), {"pad_to": pad_to})
            return self._local.forward(b, pad_to=pad_to)

    def request_graphs(self):
        if self._graphs is None:
            with self._link.lock:
                self._link.send("bb", "request_graphs", (), {})
                g = self._local.request_graphs()
            object.__setattr__(self, "_graphs", None if g is None else _Mirror(g, "graphs", MIRRORED_GRAPH_CALLS,
                                                                                self._link))
        return self._graphs

    def radix_apply_step_plan(self, step_plan) -> None:
        """Broadcast Rank 0's compact chronological int32 RadixKVArena StepPlan to all worker ranks in lockstep."""
        payload = (
            step_plan.ops,
            step_plan.page_table,
            step_plan.write_pages,
            step_plan.mark_slots,
            getattr(step_plan, "step_id", 0),
            bool(getattr(step_plan, "reset", False)),
        )
        with self._link.lock:
            self._link.send("bb", "radix_apply_step_plan", (payload,), {})
            local_fn = getattr(self._local, "radix_apply_step_plan", None)
            if callable(local_fn):
                local_fn(step_plan)

    def close(self) -> None:
        self._link.close()


class _Link:
    def __init__(self, conns, procs):
        self.conns = conns
        self.procs = procs
        self.lock = threading.RLock()

    def send(self, target, name, args, kwargs) -> None:
        for c in self.conns:
            c.send((target, name, args, kwargs))

    def close(self) -> None:
        for c in self.conns:
            try:
                c.send(None)
            except (OSError, BrokenPipeError):
                pass
        for p in self.procs:
            p.join(timeout=30)


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _init(rank: int, size: int, port: int, device: torch.device) -> None:
    torch.cuda.set_device(device)
    dist.init_process_group("nccl", init_method=f"tcp://127.0.0.1:{port}", rank=rank, world_size=size,
                            device_id=device)


def _worker(rank, size, port, model_type, model_dir, device, dtype, options, batch_invariant, conn,
            experimental_prefix_tree=False, session_mark_dtype="fp32"):
    settings.batch_invariant = batch_invariant
    settings.experimental_prefix_tree = experimental_prefix_tree
    settings.session_mark_dtype = session_mark_dtype
    logging.basicConfig(level=logging.INFO, format=f"%(asctime)s tp{rank} %(name)s %(message)s")
    launcher.install()
    kcache.seed()
    try:
        device = torch.device(device)
        _init(rank, size, port, device)
        bb = backbones.get(model_type).load(model_dir, device=str(device), dtype=dtype, tp=(rank, size), **options)
        kcache.tune()
        conn.send("ready")
    except Exception:
        conn.send(("error", traceback.format_exc()))
        raise
    objs = {"bb": bb}
    with torch.inference_mode():
        while True:
            try:
                msg = conn.recv()
            except EOFError:   # rank 0 exited without closing
                break
            if msg is None:
                break
            target, name, args, kwargs = msg
            try:
                if target == "bb" and name == "forward":
                    bb.forward(pack(args[0], bb.device), **kwargs)
                elif target == "bb" and name == "radix_apply_step_plan":
                    from .radix_arena import StepPlan

                    raw = args[0]
                    ops, pt, wp, ms = raw[:4]
                    step_id = int(raw[4]) if len(raw) > 4 else 0
                    reset = bool(raw[5]) if len(raw) > 5 else False
                    fn = getattr(bb, "radix_apply_step_plan", None)
                    if callable(fn):
                        fn(StepPlan(ops, pt, wp, ms, step_id=step_id, reset=reset))
                else:
                    out = getattr(objs[target], name)(*args, **kwargs)
                    if name == "request_graphs":
                        objs["graphs"] = out
            except Exception:
                log.error("tensor parallel rank %d failed in %s.%s:\n%s", rank, target, name, traceback.format_exc())
                raise


def plugin_launcher(kind: str):
    """The tensor-parallel launcher a package registers for a device type other than CUDA: the entry point of `GROUP`
    named after the type, called as `launch` is."""
    for ep in metadata.entry_points(group=GROUP):
        if ep.name == kind:
            return ep.load()
    raise ValueError(f"tensor parallel on {kind}: no package registers a {GROUP} entry point named {kind!r}")


def launch(
    model_type: str,
    model_dir: str,
    device: str,
    dtype: str,
    size: int,
    options: dict,
    experimental_prefix_tree: bool = False,
    session_mark_dtype: str = "fp32",
) -> TPBackbone:
    """Rank 0's backbone on `device` and size - 1 worker processes on the next GPUs, every one holding its shard. On
    another accelerator, the launcher its plugin registers (`plugin_launcher`)."""
    dev0 = torch.device(device)
    if dev0.type != "cuda":
        launcher_fn = plugin_launcher(dev0.type)
        if experimental_prefix_tree:
            params = inspect.signature(launcher_fn).parameters
            has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
            extra = {}
            if has_var_kw or "experimental_prefix_tree" in params:
                extra["experimental_prefix_tree"] = True
            if has_var_kw or "session_mark_dtype" in params:
                extra["session_mark_dtype"] = session_mark_dtype
            if extra:
                return launcher_fn(model_type, model_dir, device, dtype, size, options, **extra)
        return launcher_fn(model_type, model_dir, device, dtype, size, options)
    first = dev0.index or 0
    if first + size > torch.cuda.device_count():
        raise ValueError(f"tensor parallel over {size} GPUs from cuda:{first}: only {torch.cuda.device_count()} visible")
    port = _free_port()
    ctx = mp.get_context("spawn")
    conns, procs = [], []
    for r in range(1, size):
        a, b = ctx.Pipe()
        p = ctx.Process(target=_worker, args=(r, size, port, model_type, model_dir, f"cuda:{first + r}", dtype, options,
                                             settings.batch_invariant, b, bool(experimental_prefix_tree),
                                             session_mark_dtype), daemon=True)
        p.start()
        conns.append(a)
        procs.append(p)
    _init(0, size, port, dev0)
    local = backbones.get(model_type).load(model_dir, device=device, dtype=dtype, tp=(0, size), **options)
    for r, c in enumerate(conns, 1):
        msg = c.recv()
        if msg != "ready":
            raise RuntimeError(f"tensor parallel rank {r} did not start:\n{msg[1] if isinstance(msg, tuple) else msg}")
    log.info("tensor parallel over %d GPUs (cuda:%d to cuda:%d)", size, first, first + size - 1)
    return TPBackbone(local, _Link(conns, procs))

# SPDX-License-Identifier: Apache-2.0
