"""Offline run over a file of System One requests.

    flide run --model M --rows R.jsonl[.gz] ... --out DIR [--gpus N] [--resume]

Three phases, timed separately: plan (CPU workers render and tokenize with the family's own code),
forward (packed micro-batches on the GPU), finish (the family turns head outputs into answers).

A row is a request (`state`, `questions`) or a results row that carries one under `payload`. Every other
key of the row is kept and written back next to the answer, so evaluation kits (Decision Index:
`_evaluation`) can score the output file as it is. results.jsonl is in input order.

`--gpus N` runs N processes, one a GPU, row i in shard i mod N under DIR/shard_<i>, and merges their results in
input order once all are done. `--resume` continues a run that stopped: a results file's complete rows are kept (a
last row cut short is dropped) and the run goes on after them, shard by shard; DIR/run.json holds the run's
arguments, and a resume with other ones is refused. Rows are read as the planning workers take them, at most
`--max-pending` ahead of the GPU (two blocks by default), so a file larger than memory runs too. A run ends with a
summary line (rows a second, tokens a second in the forward, a row's share of the forward at the median and the 99th
percentile, peak GPU memory, the session cache's hits), and DIR/timing.json holds the same and more.
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import gzip
import importlib
import json
import multiprocessing as mp
import os
import pickle
import resource
import subprocess
import sys
import time
from collections import deque
from datetime import datetime, timezone
from itertools import islice
from pathlib import Path

from .. import formats
from .env import default_device, device_mask, visible_devices
from .session import cache_size as _cache_size
from ..formats.base import check_limits
from ..formats.schema import INPUTS, MISNAMED
from . import kcache

_worker = None
_DROP = ("payload", "response", "raw_output", "status", "error", "started_utc", "completed_utc", "total_wall_ms",
         "model_request_wall_ms", "engine")


def stamp() -> str:
    return datetime.now(timezone.utc).isoformat()


def iter_rows(paths, every: int = 1, limit: int | None = None):
    """The files' rows in order, each read when it is asked for: every `every`-th non-empty line, at most `limit`."""
    n = kept = 0
    for path in paths:
        opener = gzip.open if str(path).endswith(".gz") else open
        with opener(path, "rt", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                if n % every == 0:
                    r = json.loads(line)
                    if "_evaluation" not in r and "payload" in r:
                        ev = {k: v for k, v in r.items() if k not in _DROP}
                        r = {"state": r["payload"]["state"], "questions": r["payload"]["questions"], "_evaluation": ev}
                    yield r
                    kept += 1
                    if limit and kept >= limit:
                        return
                n += 1


def read_rows(paths, every: int = 1, limit: int | None = None) -> list[dict]:
    return list(iter_rows(paths, every, limit))


def count_rows(paths, every: int = 1, limit: int | None = None) -> int:
    """How many rows `iter_rows` gives, from the count of non-empty lines (nothing parsed)."""
    n = 0
    for path in paths:
        opener = gzip.open if str(path).endswith(".gz") else open
        with opener(path, "rb") as f:
            n += sum(1 for line in f if line.strip())
    kept = (n + every - 1) // every
    return min(kept, limit) if limit else kept


def parse_kv(items) -> dict:
    out = {}
    for item in items or []:
        k, _, v = item.partition("=")
        try:
            out[k.replace("-", "_")] = json.loads(v)
        except json.JSONDecodeError:
            out[k.replace("-", "_")] = v
    return out


HALVES = "backslashreplace"   # half of a character in a row's own fields (an id cut inside an emoji) goes out as an escape


def _response(name: str, resp) -> dict:
    """A row's answers, and a streamed request's steps (`stream`) as the server gives them."""
    out = {"model": name, "answers": resp.model_dump()["answers"]}
    stream = getattr(resp, "stream", None)
    if stream is not None:
        out["stream"] = stream.model_dump() if hasattr(stream, "model_dump") else stream
    return out


def _request(row):
    from ..formats.schema import SystemOneRequest

    if row.get("stream_id") is not None:
        raise ValueError("stream_id: live streams, a part at a time, run on `flide serve`; a row here is a whole request")
    req = {"model": "flide", "state": row.get("state"), "questions": row["questions"]}
    for key in (*INPUTS, *MISNAMED):   # as `serve` reads the request: a false or 0 is given, a null or an empty list is not
        if row.get(key) is not None and row[key] != [] and row[key] != {}:
            req[key] = row[key]
    return SystemOneRequest.model_validate(req, context=True)


def _init_worker(name: str, module: str, model_dir: str, format_args: dict, plan_args: dict):
    """A planning process: the family built from the folder it runs from (`Format.run_dir`), as the engine builds it, its
    module imported first, so a family registered by an import rather than an entry point is known here too. A failure is
    kept for the first row to raise: a pool whose initializer raises starts new workers forever, and the run would hang."""
    global _worker
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    try:
        importlib.import_module(module)
        cls = formats.get(name)
        _worker = (cls(cls.run_dir(model_dir), **format_args), plan_args)
    except Exception as exc:
        _worker = exc


def _plan_row(row: dict):
    if isinstance(_worker, Exception):
        raise RuntimeError(f"a planning worker could not load the family: {type(_worker).__name__}: {_worker}")
    family, plan_args = _worker
    try:
        request = _request(row)
        check_limits(family, request)
        return "ok", family.plan(request, **plan_args), None
    except ValueError as exc:
        status = "unsupported" if ("limit is" in str(exc) or "slots" in str(exc)) else "error"
        return status, None, str(exc)
    except Exception as exc:  # recorded per row, like the Decision Index runner does
        return "error", None, f"{type(exc).__name__}: {exc}"


def _plan_rows(rows: list) -> list:
    return [_plan_row(r) for r in rows]


def _sent(result) -> bytes:
    """A worker's result as bytes, its tensors' data in them. A tensor sent as it is reaches the main process as a handle
    on shared memory, open for as long as the plan is held: one for every planned row with an image or a clip, and past
    the open-file limit the pool stops taking results and the run hangs."""
    return pickle.dumps(result, protocol=pickle.HIGHEST_PROTOCOL)


def _plan_row_sent(row: dict) -> bytes:
    return _sent(_plan_row(row))


def _plan_rows_sent(rows: list) -> bytes:
    return _sent(_plan_rows(rows))


def plan_iter(rows, name, model_dir, workers, format_args, plan_args, ahead: int | None = None):
    """(row, (status, plan, error)) per row, in row order, planned by `workers` processes ahead of the consumer: at
    most `ahead` rows read and sent to them before it takes them (None: no bound). Returns (iterator, pool or None);
    close the pool when done."""
    args = (name, formats.get(name).__module__, model_dir, format_args, plan_args)
    if workers <= 1:
        _init_worker(*args)
        return ((row, _plan_row(row)) for row in rows), None
    pool = mp.get_context("spawn").Pool(workers, initializer=_init_worker, initargs=args)
    return _ahead(pool, iter(rows), ahead), pool


def _ahead(pool, rows, ahead: int | None):
    """Rows sent to the pool in chunks of up to 8 while fewer than `ahead` wait to be taken; past that, reading
    waits for the consumer."""
    size = 8 if ahead is None else max(1, min(8, ahead))
    waiting, n = deque(), 0
    while True:
        while ahead is None or n < ahead:
            chunk = list(islice(rows, size if ahead is None else min(size, ahead - n)))
            if not chunk:
                break
            waiting.append((chunk, pool.apply_async(_plan_rows_sent, (chunk,))))
            n += len(chunk)
        if not waiting:
            return
        chunk, res = waiting.popleft()
        n -= len(chunk)
        yield from zip(chunk, pickle.loads(res.get()))


def plan_all(rows, name, model_dir, workers, format_args, plan_args, log):
    plans, status = [None] * len(rows), [("ok", None)] * len(rows)
    args = (name, formats.get(name).__module__, model_dir, format_args, plan_args)
    step = max(1, len(rows) // 10)
    if workers <= 1:
        _init_worker(*args)
        it, pool = map(_plan_row, rows), None
    else:
        pool = mp.get_context("spawn").Pool(workers, initializer=_init_worker, initargs=args)
        it = map(pickle.loads, pool.imap(_plan_row_sent, rows, chunksize=8))
    try:
        for i, (st, plan, err) in enumerate(it):
            if st == "ok":
                plans[i] = plan
            else:
                status[i] = (st, err)
            if (i + 1) % step == 0:
                log(f"plan {i + 1}/{len(rows)}")
    finally:
        if pool is not None:
            pool.close()
            pool.join()
    return plans, status


def _device_name(device) -> str:
    """The name of the card the run used (`--device`, not GPU 0), or the device itself off CUDA."""
    import torch

    d = str(device or "cuda:0")
    return torch.cuda.get_device_name(torch.device(d)) if d.startswith("cuda") and torch.cuda.is_available() else d


def _dtype(engine) -> str | None:
    """The dtype the engine runs in (`--dtype` or the family's own), as a name."""
    d = getattr(engine.backbone, "dtype", None)
    return None if d is None else str(d).removeprefix("torch.").removeprefix("mlx.core.")


def _result(row, st, err, plan, output, engine, args, plan_args, ms):
    result = {k: v for k, v in row.items() if k not in ("state", "questions", "_evaluation")}
    result.update(row.get("_evaluation", {}))
    result.update(started_utc=stamp(), engine="flide")
    if st == "ok":
        try:
            resp, _ = engine.format.finish(_request(row), plan, output, **plan_args)
            result.update(status="ok", response=_response(args.name, resp))
        except Exception as exc:
            result.update(status="error", error=f"{type(exc).__name__}: {exc}")
    else:
        result.update(status=st, error=err)
    result.update(completed_utc=stamp(), total_wall_ms=ms, model_request_wall_ms=ms)
    return result


def follow_ups(engine, rows, statuses, plans, outputs, plan_args) -> tuple[int, float]:
    """The rounds a family asks for after the first (`Format.follow_up`), each round's plans run together; `plans` and
    `outputs` end up holding every request's last round. Returns the extra rounds' tokens and forward seconds."""
    tokens, seconds = 0, 0.0
    while True:
        idx, nxt = [], []
        for i, row in enumerate(rows):
            if statuses[i][0] != "ok" or plans[i] is None:
                continue
            try:
                p = engine.format.follow_up(_request(row), plans[i], outputs[i], **plan_args)
            except Exception as exc:
                statuses[i] = ("error", f"{type(exc).__name__}: {exc}")
                continue
            if p is not None:
                idx.append(i)
                nxt.append(p)
        if not nxt:
            return tokens, seconds
        outs, stats = engine.run_plans(nxt)
        tokens, seconds = tokens + stats["tokens"], seconds + stats["forward_s"]
        for i, p, o in zip(idx, nxt, outs):
            plans[i], outputs[i] = p, o


def run_streamed(args, rows, total, name, model_dir, format_args, plan_args, out, log, append: bool = False) -> dict:
    """Plan, forward and finish overlapped: the planning pool starts before the model loads and keeps up to
    --max-pending rows ahead (two blocks by default), the GPU takes the rows block by block as soon as a block is
    planned, a writer thread finishes and writes each block in row order while the next one is on the GPU. `rows` is
    read as it goes; `total` is how many it holds."""
    from .engine import Engine
    t_wall = time.perf_counter()
    ahead = args.max_pending or 2 * args.stream_block
    it, pool = plan_iter(rows, name, model_dir, args.workers, format_args, plan_args, ahead=ahead)
    t0 = time.perf_counter()
    engine = Engine(model_dir, format=name, device=args.device, dtype=args.dtype, budget=args.budget,
                    session_cache_gb=args.session_cache_gb, session_min_tokens=args.session_min_tokens,
                    prefill_chunk=args.prefill_chunk,
                    backbone_options={"quantize": args.quantize}, capture=False, batch_invariant=args.batch_invariant,
                    **format_args)
    t_load = time.perf_counter() - t0
    # the kernels of the packed path, and the autotuner picks the kernel bundle holds, before the blocks are timed:
    # the first block would otherwise pay for them and report a tokens/s that is not a steady state
    kcache.tune()
    t_warm = time.perf_counter()
    engine.warmup()
    log(f"model loaded in {t_load:.1f}s (planning meanwhile), packed path warmed in {time.perf_counter() - t_warm:.1f}s")
    counts: dict[str, int] = {}
    row_ms: list[float] = []
    tokens = micro = taken = 0
    t_forward = t_wait = 0.0
    writer = cf.ThreadPoolExecutor(1)
    f = (out / "results.jsonl").open("a" if append else "w", encoding="utf-8", errors=HALVES)

    def write(block, statuses, plans, outputs, fwd, ntok):
        for row, (st, err), plan, output in zip(block, statuses, plans, outputs):
            ms = (plan.tokens / ntok) * fwd * 1000 if plan is not None and ntok else 0.0
            r = _result(row, st, err, plan, output, engine, args, plan_args, ms)
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
            counts[r["status"]] = counts.get(r["status"], 0) + 1
            if plan is not None:
                row_ms.append(ms)

    pending, finished = None, False
    try:
        while True:
            t0 = time.perf_counter()
            pairs = list(islice(it, args.stream_block))
            t_wait += time.perf_counter() - t0
            if not pairs:
                break
            block = [row for row, _ in pairs]
            planned = [x for _, x in pairs]
            taken += len(block)
            plans = [p if st == "ok" else None for st, p, _ in planned]
            statuses = [("ok", None) if st == "ok" else (st, err) for st, _, err in planned]
            outputs, stats = engine.run_plans(plans)
            extra_tokens, extra_s = follow_ups(engine, block, statuses, plans, outputs, plan_args)
            t_forward += stats["forward_s"] + extra_s
            tokens += stats["tokens"] + extra_tokens
            micro += stats["micro_batches"]
            if pending is not None:
                pending.result()
            pending = writer.submit(write, block, statuses, plans, outputs, stats["forward_s"] + extra_s,
                                    stats["tokens"] + extra_tokens)
            log(f"rows {taken}/{total}: waited {t_wait:.1f}s for plans, forward {t_forward:.1f}s, "
                f"{stats['tokens'] / max(stats['forward_s'], 1e-9):.0f} tokens/s in this block")
        t0 = time.perf_counter()
        if pending is not None:
            pending.result()
        t_tail = time.perf_counter() - t0
        finished = True
    finally:
        writer.shutdown()   # a block being written ends before the file closes
        f.close()
        if pool is not None:
            if finished:
                pool.close()
            else:
                pool.terminate()   # a run that stopped drops the rows still being planned
            pool.join()
    wall = time.perf_counter() - t_wall
    return {"rows": taken, "tokens": tokens, "micro_batches": micro, "budget": engine.budget, "streamed": True,
            "stream_block": args.stream_block, "max_pending": ahead, "load_s": t_load, "plan_wait_s": t_wait,
            "forward_s": t_forward, "finish_tail_s": t_tail, "wall_s": wall, "total_excl_load_s": wall - t_load,
            "dtype": _dtype(engine),
            "tokens_per_s_forward": tokens / max(t_forward, 1e-9), **row_report(row_ms, args.device),
            "workers": args.workers, "counts": counts,
            "sessions": engine.sessions.stats() if engine.sessions is not None else None}


def row_report(row_ms: list, device) -> dict:
    """A planned row's share of the forward (its tokens' share of its block's forward time) at the median and the 99th
    percentile, the peak GPU memory the run allocated, and this process's peak resident memory on the host."""
    import torch

    ms = sorted(row_ms)
    pick = (lambda q: ms[min(len(ms) - 1, int(q * len(ms)))]) if ms else (lambda q: None)
    peak = None
    if str(device).startswith("cuda") and torch.cuda.is_available():
        peak = torch.cuda.max_memory_allocated(torch.device(device)) / 2 ** 30
    host = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (2 ** 30 if sys.platform == "darwin" else 2 ** 20)
    return {"row_ms_p50": pick(0.5), "row_ms_p99": pick(0.99), "peak_memory_gib": peak, "peak_host_gib": host}


def run(args) -> None:
    import torch

    from .. import settings
    from .engine import Engine, model_config, resolve_model

    format_args, plan_args = parse_kv(args.format_arg), parse_kv(args.plan_arg)
    if args.max_media_mb is not None:
        if not args.max_media_mb > 0:
            raise SystemExit("--max-media-mb is a positive number")
        os.environ["FLIDE_MAX_MEDIA_MB"] = str(args.max_media_mb)
        settings.max_media_bytes = int(args.max_media_mb * 2 ** 20)
    options = {"calibration": args.calibration, "max_branch_tokens": args.max_branch_tokens,
               "max_request_tokens": args.max_request_tokens, "media_root": args.media_root,
               "allow_media_urls": args.allow_media_urls or None}
    # the family options the server takes too, so an offline run reproduces a served one; --format-arg still wins
    format_args = {**{k: v for k, v in options.items() if v is not None}, **format_args}
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    t_start = time.perf_counter()
    tag = f"shard {args.shard[0]}/{args.shard[1]} " if args.shard else ""

    def log(msg):
        print(f"[{tag}{time.perf_counter() - t_start:8.1f}s] {msg}", flush=True)

    if args.workers is None:
        from .env import default_workers

        args.workers = default_workers()
    if args.gpus > 1 and not args.shard:
        return run_shards(args, out, log)
    check_run(args, out)
    total = count_rows(args.rows, args.every, args.limit)
    rows = iter_rows(args.rows, args.every, args.limit)
    if args.shard:
        k, n = args.shard
        rows, total = islice(rows, k, None, n), len(range(k, total, n))
    log(f"{total} rows from {len(args.rows)} file(s)")
    done = complete_rows(out / "results.jsonl") if args.resume else 0
    if done:
        log(f"resuming after the {done} rows {out / 'results.jsonl'} holds")
        rows, total = islice(rows, done, None), max(0, total - done)
    if not total:
        log("nothing left to run")
        return
    log(f"{args.workers} planning worker(s)")
    model_dir = resolve_model(args.model)
    family = formats.detect(model_dir, model_config(model_dir), args.format)
    name = family.name
    family.run_dir(model_dir)   # a folder the family lays out is made here, once, and not by every planning worker
    if args.stream_block > 0:
        timing = run_streamed(args, rows, total, name, model_dir, format_args, plan_args, out, log, append=done > 0)
        env = {"engine": "flide", "format": name, "quantize": args.quantize, "batch_invariant": args.batch_invariant,
               "session_cache_gb": args.session_cache_gb, "session_min_tokens": args.session_min_tokens,
               "prefill_chunk": args.prefill_chunk,
               "model": model_dir, "dtype": timing["dtype"], "format_args": format_args, "plan_args": plan_args,
               "device": _device_name(args.device),
               "torch": torch.__version__, "rows": [str(x) for x in args.rows], "every": args.every,
               "limit": args.limit, "latency": "batched; per-request times are the block's forward time split by "
               "token share", "argv": sys.argv}
        (out / "timing.json").write_text(json.dumps(timing, indent=2))
        (out / "environment.json").write_text(json.dumps(env, indent=2))
        log(json.dumps(timing))
        log(summary(timing["rows"], timing["wall_s"], timing["tokens"], timing["forward_s"], timing["load_s"], timing))
        return

    rows = list(rows)
    t0 = time.perf_counter()
    plans, status = plan_all(rows, name, model_dir, args.workers, format_args, plan_args, log)
    t_plan = time.perf_counter() - t0
    log(f"plan done in {t_plan:.1f}s, {sum(p is not None for p in plans)} ok")

    t0 = time.perf_counter()
    engine = Engine(model_dir, format=name, device=args.device, dtype=args.dtype, budget=args.budget,
                    session_cache_gb=args.session_cache_gb, session_min_tokens=args.session_min_tokens,
                    prefill_chunk=args.prefill_chunk,
                    backbone_options={"quantize": args.quantize}, batch_invariant=args.batch_invariant, **format_args)
    t_load = time.perf_counter() - t0
    log(f"model loaded in {t_load:.1f}s")
    outputs, stats = engine.run_plans(plans, log_fn=log, warmup=args.warmup)
    extra_tokens, extra_s = follow_ups(engine, rows, status, plans, outputs, plan_args)
    tokens, t_forward = stats["tokens"] + extra_tokens, stats["forward_s"] + extra_s
    log(f"forward done in {t_forward:.1f}s, {tokens / t_forward:.0f} tokens/s")

    t0 = time.perf_counter()
    counts: dict[str, int] = {}
    row_ms: list[float] = []
    with (out / "results.jsonl").open("a" if done else "w", encoding="utf-8", errors=HALVES) as f:
        for i, row in enumerate(rows):
            result = {k: v for k, v in row.items() if k not in ("state", "questions", "_evaluation")}
            result.update(row.get("_evaluation", {}))
            result.update(started_utc=stamp(), engine="flide")
            st, err = status[i]
            if st == "ok":
                try:
                    resp, _ = engine.format.finish(_request(row), plans[i], outputs[i], **plan_args)
                    result.update(status="ok", response=_response(args.name, resp))
                except Exception as exc:
                    result.update(status="error", error=f"{type(exc).__name__}: {exc}")
            else:
                result.update(status=st, error=err)
            share = (plans[i].tokens / tokens) if plans[i] is not None and tokens else 0.0
            ms = share * t_forward * 1000
            if plans[i] is not None:
                row_ms.append(ms)
            result.update(completed_utc=stamp(), total_wall_ms=ms, model_request_wall_ms=ms)
            f.write(json.dumps(result, ensure_ascii=False) + "\n")
            counts[result["status"]] = counts.get(result["status"], 0) + 1
    t_finish = time.perf_counter() - t0
    log(f"finish done in {t_finish:.1f}s, {counts}")

    timing = {"rows": len(rows), "tokens": tokens, "micro_batches": stats["micro_batches"], "budget": engine.budget,
              "plan_s": t_plan, "load_s": t_load, "forward_s": t_forward, "finish_s": t_finish,
              "total_excl_load_s": t_plan + t_forward + t_finish, "tokens_per_s_forward": tokens / t_forward,
              **row_report(row_ms, args.device), "workers": args.workers, "counts": counts,
              "sessions": engine.sessions.stats() if engine.sessions is not None else None}
    env = {"engine": "flide", "format": name, "quantize": args.quantize, "batch_invariant": args.batch_invariant,
           "session_cache_gb": args.session_cache_gb, "session_min_tokens": args.session_min_tokens,
           "prefill_chunk": args.prefill_chunk, "model": model_dir, "dtype": _dtype(engine), "format_args": format_args, "plan_args": plan_args,
           "device": _device_name(args.device), "torch": torch.__version__,
           "rows": [str(x) for x in args.rows], "every": args.every, "limit": args.limit,
           "latency": "batched; per-request times are the forward wall time split by token share", "argv": sys.argv}
    (out / "timing.json").write_text(json.dumps(timing, indent=2))
    (out / "environment.json").write_text(json.dumps(env, indent=2))
    log(json.dumps(timing))
    log(summary(len(rows), time.perf_counter() - t_start, tokens, t_forward, t_load, timing))


def summary(rows: int, wall: float, tokens: int, forward: float, load: float, report: dict | None = None) -> str:
    line = (f"{rows} rows in {wall:.1f}s: {rows / max(wall, 1e-9):.1f} rows/s, {tokens / max(forward, 1e-9):.0f} "
            f"tokens/s in the forward ({forward:.1f}s), model load {load:.1f}s")
    report = report or {}
    if report.get("row_ms_p50") is not None:
        line += f", a row's share of the forward {report['row_ms_p50']:.2f} ms (p50) {report['row_ms_p99']:.2f} ms (p99)"
    if report.get("peak_memory_gib") is not None:
        line += f", peak GPU memory {report['peak_memory_gib']:.1f} GiB"
    s = report.get("sessions")
    if s and s["hits"] + s["misses"]:
        line += (f", session cache hits {100 * s['hits'] / (s['hits'] + s['misses']):.0f}% of lookups "
                 f"({s['saved_tokens']} tokens not recomputed)")
    return line


# the arguments a resumed run must share with the run it continues
RUN_KEYS = ("model", "rows", "every", "limit", "format", "format_arg", "plan_arg", "calibration", "max_branch_tokens",
            "max_request_tokens", "name", "dtype", "quantize", "batch_invariant", "gpus", "shard")


def check_run(args, out: Path) -> None:
    """DIR/run.json: the run's arguments, written on a fresh start; a resume with other ones is refused."""
    mine = json.loads(json.dumps({k: getattr(args, k, None) for k in RUN_KEYS}))
    f = out / "run.json"
    if args.resume and f.is_file():
        old = json.loads(f.read_text())
        diff = [k for k in RUN_KEYS if old.get(k) != mine[k]]
        if diff:
            raise SystemExit(f"--resume: {out} holds a run with other {', '.join(diff)}; start it in another --out")
    f.write_text(json.dumps(mine, indent=2))


def complete_rows(path: Path) -> int:
    """Rows a results file holds whole; a last row a stop cut short is dropped from the file."""
    if not path.is_file():
        return 0
    keep = n = 0
    with path.open("rb") as f:   # a line at a time: the file may be larger than memory
        for line in f:
            if not line.endswith(b"\n"):
                break
            try:
                json.loads(line)
            except ValueError:
                break
            keep += len(line)
            n += 1
    if keep != path.stat().st_size:
        with path.open("r+b") as f:
            f.truncate(keep)
    return n


def merge_shards(files: list, rows: int, dest: Path) -> None:
    """Row i of the input is line i // n of shard i % n: the shards' lines interleaved into `dest`, a line at a time
    (the files may be larger than memory). A shard with no rows writes no file."""
    n = len(files)
    counts = []
    for f in files:
        if not f.is_file():
            counts.append(0)
            continue
        with f.open("rb") as h:
            counts.append(sum(1 for _ in h))
    if counts != [len(range(k, rows, n)) for k in range(n)]:
        raise SystemExit(f"the shards hold {sum(counts)} results for {rows} rows ({counts})")
    handles = [f.open("rb") if f.is_file() else None for f in files]
    try:
        with dest.open("wb") as out:
            for i in range(rows):
                out.write(handles[i % n].readline())
    finally:
        for h in handles:
            if h is not None:
                h.close()


def _child_argv(argv: list, k: int, n: int, out: Path, workers: int) -> list:
    """This run's arguments for shard k of n: its own --out, one GPU (the only one it sees), its share of workers."""
    drop = {"--gpus", "--out", "--device", "--workers"}
    keep, i = [], 0
    while i < len(argv):
        a = argv[i]
        if a.split("=", 1)[0] in drop:
            i += 1 if "=" in a else 2
            continue
        keep.append(a)
        i += 1
    return keep + ["--out", str(out / f"shard_{k}"), "--device", "cuda:0", "--workers", str(workers),
                   "--gpus", str(n), "--shard", f"{k}/{n}"]


def run_shards(args, out: Path, log) -> None:
    """--gpus N: one process a GPU over rows k, k + N, ... (each under DIR/shard_<k>, resumable on its own), then
    their results merged in input order into DIR/results.jsonl."""
    import torch

    n = args.gpus
    if not str(args.device or "cuda").startswith("cuda"):
        raise SystemExit(f"--gpus runs one process a CUDA or ROCm GPU; on {args.device} run one `flide run` a device")
    devices = visible_devices() or [str(i) for i in range(torch.cuda.device_count())]
    if len(devices) < n:
        raise SystemExit(f"--gpus {n}: {len(devices)} GPU(s) visible")
    check_run(args, out)
    t0 = time.perf_counter()
    rows = count_rows(args.rows, args.every, args.limit)
    argv = sys.argv[sys.argv.index("run"):] if "run" in sys.argv else ["run"] + sys.argv[1:]
    workers = max(1, args.workers // n)
    procs = []
    for k in range(n):
        cmd = [sys.executable, "-m", __name__] + _child_argv(argv, k, n, out, workers)
        procs.append(subprocess.Popen(cmd, env={**os.environ, **device_mask(devices[k])}))
    log(f"{rows} rows on {n} GPUs ({', '.join(devices[:n])}), {workers} planning worker(s) each")
    failed = [k for k, p in enumerate(procs) if p.wait() != 0]
    if failed:
        raise SystemExit(f"shard(s) {failed} stopped; the same command with --resume continues them")
    merge_shards([out / f"shard_{k}" / "results.jsonl" for k in range(n)], rows, out / "results.jsonl")
    timings = [json.loads((out / f"shard_{k}" / "timing.json").read_text())
               if (out / f"shard_{k}" / "timing.json").is_file() else {} for k in range(n)]
    wall = time.perf_counter() - t0
    tokens = sum(t.get("tokens", 0) for t in timings)
    forward = max((t.get("forward_s", 0.0) for t in timings), default=0.0)
    load = max((t.get("load_s", 0.0) for t in timings), default=0.0)
    peaks = [t["peak_memory_gib"] for t in timings if t.get("peak_memory_gib") is not None]
    caches = [t["sessions"] for t in timings if t.get("sessions")]
    sessions = {k: sum(c[k] for c in caches) for k in ("hits", "misses", "saved_tokens")} if caches else None
    timing = {"rows": rows, "gpus": n, "wall_s": wall, "rows_per_s": rows / max(wall, 1e-9), "tokens": tokens,
              "forward_s_slowest_shard": forward, "load_s_slowest_shard": load,
              "peak_memory_gib": max(peaks) if peaks else None, "sessions": sessions, "shards": timings}
    (out / "timing.json").write_text(json.dumps(timing, indent=2))
    log(summary(rows, wall, tokens, forward, load, {"peak_memory_gib": timing["peak_memory_gib"], "sessions": sessions})
        + f", {n} GPUs")


def add_parser(sub) -> None:
    p = sub.add_parser("run", help="answer a file of requests offline", description=__doc__)
    p.add_argument("--model", required=True)
    p.add_argument("--rows", nargs="+", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--format", default=None, help="model family (default: detected from the checkpoint)")
    p.add_argument("--format-arg", action="append", metavar="KEY=VALUE", help="family option, e.g. max_branch_tokens=131072")
    p.add_argument("--plan-arg", action="append", metavar="KEY=VALUE", help="per-request option, e.g. debias=1")
    p.add_argument("--calibration", default=None, help="calibration.json (default: the one next to the weights)")
    p.add_argument("--max-branch-tokens", type=int, default=None)
    p.add_argument("--max-request-tokens", type=int, default=None)
    p.add_argument("--media-root", default=None,
                   help="directory that local media paths in a row resolve against (without it, only base64)")
    p.add_argument("--allow-media-urls", action="store_true",
                   help="fetch media that rows give as http(s) URLs; the run then reaches any address it can")
    p.add_argument("--max-media-mb", type=float, default=None,
                   help="largest image or video a row may carry, in MiB once decoded (default 64)")
    p.add_argument("--name", default="flide", help="model name written into each response")
    p.add_argument("--every", type=int, default=1, help="keep every n-th row")
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--budget", type=int, default=None,
                   help="tokens per micro-batch (default 65536, or 16384 on a card of 24 GB or less)")
    p.add_argument("--session-cache-gb", type=_cache_size, default=0.0,
                   help="GPU memory for saved prefix states; a row that extends an earlier one resumes from it "
                        "(a block is scheduled whole, so --stream-block decides how often that can happen)")
    p.add_argument("--session-min-tokens", type=int, default=None,
                   help="shortest prefix the session cache saves (default: by model size, 2048 to 256)")
    p.add_argument("--prefill-chunk", type=int, default=0,
                   help="run a prefix longer than this many tokens in chunks of it on the packed path, so a forward's activations stay bounded (a multiple of 64; 0, the default: whole). Qwen3.5; LFM2 and LFM3 run a prefix whole and its per-token work in chunks of it")
    p.add_argument("--workers", type=int, default=None,
                   help="processes that render and tokenize (default: usable CPUs less two, within free memory)")
    p.add_argument("--dtype", default=None, help="default: the family's own, else bfloat16; float16 on a Mac with --quantize int8")
    p.add_argument("--device", default=default_device(), help="cuda:N, or mlx on a Mac (the default there), or NAME:N, the "
                   "device of a platform a package registers as NAME")
    p.add_argument("--batch-invariant", action="store_true",
                   help="batch-invariant products: every request gets the same bits whatever it is batched with")
    p.add_argument("--quantize", default=None, choices=["fp8", "int8"],
                   help="decoder weights in 8 bits with per-row scales, inputs scaled per token: fp8 (compute capability "
                        "8.9+) or int8 (8.0+)")
    p.add_argument("--warmup", type=int, default=0, help="micro-batches run once before the timed forward")
    p.add_argument("--stream-block", type=int, default=20000,
                   help="rows per GPU block while planning continues (0: plan everything, then forward, then finish)")
    p.add_argument("--max-pending", type=_positive, default=None,
                   help="rows read and planned ahead of the GPU at most (default: two blocks); reading waits there")
    p.add_argument("--gpus", type=int, default=1,
                   help="GPUs to run on, one process each over every N-th row; results merged in input order")
    p.add_argument("--resume", action="store_true",
                   help="continue a run that stopped in --out: its complete rows are kept, the rest run")
    p.add_argument("--shard", type=_shard, default=None, help=argparse.SUPPRESS)
    p.set_defaults(func=run)


def _positive(text: str) -> int:
    n = int(text)
    if n < 1:
        raise ValueError(text)
    return n


def _shard(text: str) -> tuple[int, int]:
    k, n = (int(x) for x in text.split("/"))
    if not 0 <= k < n:
        raise ValueError(text)
    return k, n


if __name__ == "__main__":   # a shard of --gpus: this module's own entry, so the runner needs nothing above it
    parser = argparse.ArgumentParser(prog="run")
    add_parser(parser.add_subparsers(dest="command", required=True))
    ns = parser.parse_args()
    ns.func(ns)

# SPDX-License-Identifier: Apache-2.0
