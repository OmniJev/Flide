"""HTTP server for the TypeSafe-compatible System One API.

    POST /v1/systemone   answer typed questions about a state; {"requests": [...]} answers several in one body
    GET  /v1/models      served model, its aliases and the LoRA adapters served beside it
    GET  /health
    POST /flush_cache    empty the session cache and let live streams go
    GET  /               playground

Requests that arrive together share a GPU round (`flide.runtime.online.Batcher`); planning and
finishing run on CPU threads, so /health stays responsive while a long request is on the GPU.
"""
from __future__ import annotations

import asyncio
import concurrent.futures as cf
import functools
import logging
import os
import re
import threading
import time
import uuid
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, JSONResponse
from pydantic import ValidationError

from .. import __version__
from ..formats.base import check_limits
from ..formats.schema import ModelMetadata, ModelMetadataList, SystemOneRequest

log = logging.getLogger("flide.server")


MAX_BATCH = 1024   # requests in one {"requests": [...]} body, as Nace's drex serve.py takes them
SURROGATE = re.compile(rb"\\u[dD][89a-fA-F]")   # half of a character, as JSON writes it: only then is a body looked through
# Seconds an idle connection stays open, as nginx keeps its clients'. A request sent just as the server closes is lost, so this
# is longer than clients and proxies hold theirs: httpx 5 s (uvicorn's own default too), nginx and AWS's load balancers 60.
KEEP_ALIVE = 75


class _Overloaded(Exception):
    pass


def _overloaded() -> JSONResponse:
    return JSONResponse(status_code=429, content={"detail": "request queue is full"})


async def _until_disconnect(request: Request, work):
    """Race inference against the ASGI disconnect after the request body has been read."""
    async def disconnect():
        while (await request.receive())["type"] != "http.disconnect":
            pass

    worker = asyncio.create_task(work)
    listener = asyncio.create_task(disconnect())
    try:
        done, _ = await asyncio.wait((worker, listener), return_when=asyncio.FIRST_COMPLETED)
        if worker in done:
            return worker.result()
        listener.result()
        return None
    finally:
        for task in (worker, listener):
            if not task.done():
                task.cancel()
        await asyncio.gather(worker, listener, return_exceptions=True)


async def _stage(future: cf.Future | asyncio.Future, cancel=None, discard=None):
    """Cancel pending work, or drain a stage that has already started before releasing its slot."""
    pending = asyncio.wrap_future(future)
    try:
        return await asyncio.shield(pending)
    except asyncio.CancelledError:
        if cancel is None:
            future.cancel()
        else:
            cancel(future)
        while not pending.done():
            try:
                await asyncio.shield(pending)
            except asyncio.CancelledError:
                continue
            except Exception:
                break
        if not pending.cancelled() and pending.exception() is None:
            result = pending.result()
            if discard is not None and result is not None:
                discard(result)
        raise


async def respond(batcher, request, plan, **options):
    """A planned request to its answer: the plan's forward, the family's further rounds (`Format.follow_up`) and
    `Format.finish`. The record names the last round's path and size and the seconds of them all."""
    t0 = time.perf_counter()
    branches, info = await _stage(batcher.forward(plan), cancel=batcher.cancel_forward)
    queue_s, forward_s = info["queue_s"], info["forward_s"]
    while (nxt := await _stage(batcher.follow_up(request, plan, branches, **options),
                               discard=batcher.discard_plan)) is not None:
        plan = nxt
        branches, info = await _stage(batcher.forward(plan), cancel=batcher.cancel_forward)
        queue_s, forward_s = queue_s + info["queue_s"], forward_s + info["forward_s"]
    waited = time.perf_counter() - t0
    response, meta = await _stage(batcher.finish(request, plan, branches, **options))
    meta["timing"] = {"queue_s": queue_s, "forward_s": forward_s, "gpu_wait_s": waited}
    meta.update({k: info[k] for k in ("path", "round", "replica") if k in info})
    return response, meta


def _validation_error(exc: ValidationError, loc: tuple = ("body",)) -> JSONResponse:
    detail = [{"loc": [*loc, *[str(x) for x in e["loc"]]], "msg": e["msg"], "type": e["type"]} for e in exc.errors()]
    return JSONResponse(status_code=422, content={"detail": detail})


def _value_error(loc: list, msg: str) -> JSONResponse:
    return JSONResponse(status_code=422, content={"detail": [{"loc": loc, "msg": msg, "type": "value_error"}]})


class _Stamp:
    """Request id and server time headers, as a plain ASGI middleware (Starlette's `@app.middleware` runs every
    request through extra tasks and streams, which costs CPU the GPU thread and the planners need under load)."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        rid = next((v for k, v in scope.get("headers", ()) if k == b"x-typesafe-request-id"), None)
        rid = rid or f"flide-{uuid.uuid4().hex[:16]}".encode()
        t0 = time.perf_counter()

        async def stamped(message):
            if message["type"] == "http.response.start":
                headers = list(message.get("headers", ()))
                headers.append((b"x-typesafe-request-id", rid))
                headers.append((b"x-flide-server-time-ms", f"{(time.perf_counter() - t0) * 1000:.1f}".encode()))
                message = {**message, "headers": headers}
            await send(message)

        await self.app(scope, receive, stamped)


def _query_options(params, debias: int) -> dict:
    """`debias` (a whole number) and `debug` (1, true, yes or on; 0, false, no or off) from the query string;
    ValueError for anything else."""
    flag = params.get("debug", "0").lower()
    if flag not in ("1", "true", "yes", "on", "0", "false", "no", "off", ""):
        raise ValueError(f"debug is true or false, not {params.get('debug')!r}")
    raw = params.get("debias", str(debias))
    if not raw.isascii() or not raw.isdigit():
        raise ValueError(f"debias is a whole number, not {raw!r}")
    return {"debias": int(raw), "debug": flag in ("1", "true", "yes", "on")}


def create_app(engine, model_name: str, description: str = "", release_date: str = "", batcher=None,
               ready=None, api_key: str | None = None, with_meta: bool | None = None, admission=None,
               others: dict | None = None) -> FastAPI:
    """`ready`, when given, is asked by /health (503 "loading" until it says yes): front ends start before the model
    has loaded. `api_key`: every route but /health takes `Authorization: Bearer <key>` (auth.py). `with_meta` False:
    answers leave out the family's metadata and timings. Both default to the environment (FLIDE_API_KEY,
    FLIDE_NO_META), which is how `serve` hands them to its front-end processes. `others`: {name: (engine,
    batcher)} served beside the model under their own names (serve --lora); a request's `model` picks one."""
    if api_key is None:
        api_key = os.environ.get("FLIDE_API_KEY") or None
    if with_meta is None:
        with_meta = os.environ.get("FLIDE_NO_META", "") not in ("1", "true", "yes", "on")
    family = engine.format
    aliases = set(family.aliases) | {"jev-latest"}   # the API's default model name, whatever the family
    models_ = {model_name: (engine, batcher), **(others or {})}
    app = FastAPI(title="flide", version=__version__)
    app.state.engine = engine
    app.state.debias = 1
    lock = threading.Lock()
    playground = Path(__file__).parent / "playground" / "index.html"
    released = release_date
    t_start = time.perf_counter()

    def decide(eng, req, **options):
        with lock:
            return eng.decide(req, **options)

    def pick(requested):
        """(name, engine, batcher) of a request's `model`, the model itself for its aliases; None if not served."""
        if not isinstance(requested, str):
            return None
        if requested in aliases:
            requested = model_name
        return (requested, *models_[requested]) if requested in models_ else None

    streams: dict = {}   # (model, stream_id) -> [a lock, the parts holding or awaiting it]

    async def answer(req, use, **options):
        """The parts of a live stream one after another, in the order they came (asyncio's lock wakes its waiters
        first come, first served): each part continues the state the one before it left."""
        key = getattr(req, "stream_id", None)
        if key is None:
            return await _answer(req, use, **options)
        held = streams.setdefault((use[0], key), [asyncio.Lock(), 0])
        held[1] += 1
        try:
            async with held[0]:
                return await _answer(req, use, **options)
        finally:
            held[1] -= 1
            if not held[1]:
                streams.pop((use[0], key), None)

    async def _answer(req, use, **options):
        _, eng, batcher = use
        if batcher is None:
            # Cancelling to_thread does not stop its thread; keep the slot until it returns.
            work = asyncio.create_task(asyncio.to_thread(decide, eng, req, **options))
            return await _stage(work, cancel=lambda future: None)
        t0 = time.perf_counter()
        plan = await _stage(batcher.plan(req, **options), discard=batcher.discard_plan)
        t1 = time.perf_counter()
        response, meta = await getattr(batcher, "respond", functools.partial(respond, batcher))(req, plan, **options)
        meta["timing"] = {"plan_s": t1 - t0, **meta["timing"], "total_s": time.perf_counter() - t0}
        return response, meta

    async def answer_many(reqs, options):
        """`reqs`: (request, (name, engine, batcher)) pairs."""
        if admission is None:
            return await asyncio.gather(*(answer(req, use, **options) for req, use in reqs), return_exceptions=True)
        tickets = admission.reserve(len(reqs))

        async def answer_reserved(req, use, ticket):
            try:
                if not await asyncio.shield(asyncio.wrap_future(ticket)):
                    raise _Overloaded
                return await answer(req, use, **options)
            finally:
                admission.release(ticket)

        try:
            return await asyncio.gather(*(answer_reserved(req, use, ticket) for (req, use), ticket in zip(reqs, tickets)),
                                        return_exceptions=True)
        finally:
            for ticket in tickets:
                admission.release(ticket)

    def not_served(requested) -> JSONResponse:
        more = f", LoRA adapters {sorted(others)}" if others else ""
        return JSONResponse(status_code=404, content={
            "detail": f"model {requested!r} is not served; available: {model_name} plus aliases {sorted(aliases)}{more}"})

    def payload_of(response, info, use) -> dict:
        response.model = use[0]
        payload = response.model_dump()
        if with_meta:
            payload[use[1].format.meta_key] = info
        return payload

    async def batch(request: Request, body: dict, halves: bool) -> JSONResponse:
        """Several requests in one body, `{"requests": [...]}` with an optional `model`, as Nace's drex serve.py takes
        them: every item is checked before any runs, the items share GPU rounds as concurrent requests do, and one
        that fails fails the whole batch. `results` holds each item's answer as a single request gets it, without
        `model`."""
        items = body["requests"]
        if "state" in body or "questions" in body:
            return _value_error(["body"], "a batch cannot also contain state or questions")
        if not isinstance(items, list) or not items:
            return _value_error(["body", "requests"], "requests must be a non-empty list")
        if len(items) > MAX_BATCH:
            return _value_error(["body", "requests"], f"requests exceeds {MAX_BATCH} items")
        requested = body.get("model") or "jev-latest"
        use = pick(requested)
        if use is None:
            return not_served(requested)
        try:
            options = _query_options(request.query_params, app.state.debias)
        except ValueError as exc:
            return _value_error(["query"], str(exc))
        reqs = []
        for i, item in enumerate(items):
            loc = ["body", "requests", i]
            try:
                req = SystemOneRequest.model_validate(item, context=halves)
            except ValidationError as exc:
                return _validation_error(exc, tuple(loc))
            mine = pick(req.model) if "model" in item else use
            if mine is None:
                return not_served(req.model)
            try:
                check_limits(mine[1].format, req)
            except ValueError as exc:
                return _value_error(loc, str(exc))
            reqs.append((req, mine))
        outs = await _until_disconnect(request, answer_many(reqs, options))
        if outs is None:
            return JSONResponse(status_code=499, content={"detail": "client disconnected"})
        for i, out in enumerate(outs):
            if isinstance(out, _Overloaded):
                return _overloaded()
            if isinstance(out, ValueError):
                return _value_error(["body", "requests", i], str(out))
            if isinstance(out, ImportError):
                return JSONResponse(status_code=500, content={"detail": str(out)})
            if isinstance(out, BaseException):
                raise out
        results = []
        for (response, meta), (_, mine) in zip(outs, reqs):
            item = payload_of(response, meta, mine)
            if mine[0] == use[0]:
                item.pop("model", None)
            results.append(item)
        return JSONResponse(content={"model": use[0], "results": results})

    if api_key:   # inside _Stamp, so a refused request still gets its request id
        from .auth import BearerKey

        app.add_middleware(BearerKey, key=api_key)
    app.add_middleware(_Stamp)

    @app.get("/health")
    async def health():
        if ready is not None and not ready():
            return JSONResponse({"status": "loading", "model": model_name}, status_code=503)
        return {"status": "ok", "model": model_name, "format": family.name, "engine": "flide",
                "version": __version__}

    @app.get("/v1/models")
    async def models() -> ModelMetadataList:
        items = [ModelMetadata(name=model_name, description=description or f"{family.name} decision model",
                               release_date=released)]
        items += [ModelMetadata(name=a, description=f"alias for {model_name}", release_date=released)
                  for a in sorted(aliases)]
        items += [ModelMetadata(name=n, description=f"{e.format.name} decision model, a LoRA adapter on {model_name}",
                                release_date=released) for n, (e, _) in (others or {}).items()]
        return ModelMetadataList(models=items)

    @app.post("/v1/systemone")
    async def systemone(request: Request):
        if admission is not None and ready is not None and not ready():
            return JSONResponse(status_code=503, content={"detail": "model is loading"})
        try:
            body = await request.json()
        except Exception:
            return JSONResponse(status_code=422,
                                content={"detail": [{"loc": ["body"], "msg": "invalid JSON", "type": "json_invalid"}]})
        halves = SURROGATE.search(await request.body()) is not None
        if isinstance(body, dict) and "requests" in body:
            return await batch(request, body, halves)
        try:
            req = SystemOneRequest.model_validate(body, context=halves)
        except ValidationError as exc:
            return _validation_error(exc)
        requested = req.model or "jev-latest"
        use = pick(requested)
        if use is None:
            return not_served(requested)
        try:
            options = _query_options(request.query_params, app.state.debias)
        except ValueError as exc:
            return JSONResponse(status_code=422,
                                content={"detail": [{"loc": ["query"], "msg": str(exc), "type": "value_error"}]})
        try:
            check_limits(use[1].format, req)
            outs = await _until_disconnect(request, answer_many([(req, use)], options))
            if outs is None:
                return JSONResponse(status_code=499, content={"detail": "client disconnected"})
            if isinstance(outs[0], BaseException):
                raise outs[0]
            response, info = outs[0]
        except _Overloaded:
            return _overloaded()
        except ValueError as exc:
            return JSONResponse(status_code=422,
                                content={"detail": [{"loc": ["body"], "msg": str(exc), "type": "value_error"}]})
        except ImportError as exc:   # a package the request needs and the server lacks (torchvision for images)
            return JSONResponse(status_code=500, content={"detail": str(exc)})
        return JSONResponse(content=payload_of(response, info, use))

    @app.api_route("/flush_cache", methods=["GET", "POST"])
    async def flush_cache():
        """Empty the session cache (nothing to do without one) and let live streams go, as SGLang's /flush_cache, e.g.
        between benchmark runs. A front end asks the GPU process to. An engine at work flushes between two rounds, so the
        wait is a thread's."""
        remote = getattr(batcher, "flush_sessions", None)
        if remote is not None:
            return {"status": "ok", "sessions": await asyncio.wrap_future(remote())}
        sessions = getattr(engine, "sessions", None)
        for eng, _ in models_.values():
            await asyncio.to_thread(eng.flush_caches)
        return {"status": "ok", "sessions": sessions.stats() if sessions is not None else None}

    @app.get("/stats")
    async def stats():
        """What the server has done since it started: rounds, requests, where the GPU thread's time went, and what
        the session cache holds. Read-only, unlike /flush_cache."""
        remote = getattr(batcher, "stats", None)
        payload = remote() if remote is not None else {}
        if isinstance(payload, cf.Future):
            payload = await asyncio.wrap_future(payload)
        # several replicas: one dict each
        payload = {"replicas": payload} if isinstance(payload, list) else dict(payload)
        if admission is not None and admission is not batcher:
            payload.update(admission.stats())
        if "sessions" not in payload and "replicas" not in payload:
            sessions = getattr(engine, "sessions", None)
            payload["sessions"] = sessions.stats() if sessions is not None else None
        payload.update(model=model_name, format=family.name, engine="flide", version=__version__,
                       uptime_s=round(time.perf_counter() - t_start, 3))
        if others:
            payload["lora"] = {n: b.stats() if b is not None else None for n, (_, b) in others.items()}
        return JSONResponse(content=payload)

    @app.get("/", response_class=HTMLResponse)
    async def index() -> str:
        if playground.exists():
            return playground.read_text()
        return "<h1>flide</h1><p>POST /v1/systemone</p>"

    return app

# SPDX-License-Identifier: Apache-2.0
