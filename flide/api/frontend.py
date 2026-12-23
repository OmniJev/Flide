"""Several HTTP front ends for one GPU.

Under load one Python process runs out of interpreter: parsing and validating requests, rendering and tokenizing
them, finishing answers and the GPU thread's own work all take the same lock. With `--frontends N` the process that
loads the model keeps only the GPU side (the batcher and a thread that feeds it), and N front-end processes, each with
the family alone (tokenizer, prompt rendering, answer rules) and no model, serve the API on the same port (the kernel
spreads connections over them, SO_REUSEPORT). A front end plans a request, sends the plan to the GPU process, gets the
head outputs back and finishes the answer. Requests still being planned are counted in the GPU process too, so a
round can wait for them as it does in one process. The front ends start before the model loads (they need the
tokenizer only) and answer /health with "loading" until the GPU process is ready. A family that reads its head outputs on
the device (`Format.on_device`) has them there alone: the request goes along with its plan, and the GPU process makes the
answer too.

With several replicas one GPU process per GPU holds a copy of the model, and the front ends pick a replica for every
request (`route.Router`): an agent's next step goes where its saved state is, unless that replica is much busier.
"""
from __future__ import annotations

import asyncio
import atexit
import concurrent.futures as cf
import dataclasses
import itertools
import logging
import multiprocessing as mp
import os
import queue
import signal
import socket
import sys
import threading
import time
import types
from multiprocessing.connection import wait

from fastapi import HTTPException

from ..runtime.env import device_mask
from ..runtime.online import PlannerPool
from ..runtime.session import hashed
from .. import formats
from .route import Router, drop, shared
from .server import KEEP_ALIVE, _stage, create_app, respond

log = logging.getLogger("flide.frontend")
POLL = 0.05   # seconds between looks at the other replicas' counts while slots of an exited front end are held


class _PipeOutbox:
    """Send on a private pipe without blocking HTTP or GPU threads on pipe I/O."""

    def __init__(self, writer):
        self._writer = writer
        self._messages = queue.SimpleQueue()
        self._lock = threading.Lock()
        self._closed = False
        threading.Thread(target=self._send, name="flide-ipc-send", daemon=True).start()

    def put(self, message) -> None:
        with self._lock:
            if not self._closed:
                self._messages.put(message)

    def close(self) -> None:
        with self._lock:
            if not self._closed:
                self._closed = True
                try:
                    while True:
                        self._messages.get_nowait()
                except queue.Empty:
                    self._messages.put(None)

    def _send(self) -> None:
        try:
            with self._writer:
                while (message := self._messages.get()) is not None:
                    self._writer.send(message)
                    del message
        except OSError:
            pass
        finally:
            self.close()


class _ReplyInbox:
    def __init__(self, readers):
        self._readers = list(readers)

    def get(self):
        try:
            return wait(self._readers)[0].recv()
        except (EOFError, OSError) as exc:
            for reader in self._readers:
                reader.close()
            raise EOFError from exc


def _stream_of(request) -> str | None:
    """A live stream's name (its stream_id), or None."""
    return getattr(request, "stream_id", None)


class RemoteBatcher:
    """The batcher's interface (plan, forward, finish) inside a front end: plan and finish here, forward in a GPU
    process (`requests` holds one queue per replica, `router` picks among them)."""

    def __init__(self, family, fid: int, requests, replies, planners: int, router=None, on_disconnect=None,
                 sessions: bool = False):
        self.family = family
        self.fid = fid
        self.requests = requests
        self.replies = replies
        self.router = router
        self._sessions = sessions   # the GPU process has a session cache
        self._replica: dict[int, int] = {}   # id(plan) -> its replica, from plan to forward
        self._sent: dict[cf.Future, tuple[int, int]] = {}
        self._reserved: dict[cf.Future, int] = {}
        self._local = threading.local()
        self._planners = PlannerPool(planners, self._init_planner)
        self._ids = itertools.count()
        self._waiting: dict[int, cf.Future] = {}
        self._lock = threading.Lock()
        self._disconnected = threading.Event()
        self._on_disconnect = on_disconnect
        threading.Thread(target=self._read, name="flide-replies", daemon=True).start()

    def connected(self) -> bool:
        return not self._disconnected.is_set()

    def _check_connected(self) -> None:
        if not self.connected():
            raise HTTPException(status_code=503, detail="GPU process is unavailable")

    def _disconnect(self) -> None:
        with self._lock:
            self._disconnected.set()
            waiting = list(self._waiting.values())
            self._waiting.clear()
            self._sent.clear()
            self._reserved.clear()
        if self._on_disconnect is not None:
            self._on_disconnect()
        for future in waiting:
            if future.set_running_or_notify_cancel():
                future.set_exception(HTTPException(status_code=503, detail="GPU process is unavailable"))
        for outbox in self.requests:
            if isinstance(outbox, _PipeOutbox):
                outbox.close()

    def _init_planner(self):
        self._local.format = self.family.for_thread()
        self._local.format.prepare()

    def _format(self):
        return getattr(self._local, "format", None) or self.family

    def _hash(self, plan) -> None:
        """With a session cache, the prefix's block hashes are made here, on the planner's thread, and go to the GPU
        process with the plan."""
        if self._sessions:
            hashed(plan)

    def plan(self, request, **options) -> cf.Future:
        self._check_connected()
        r = self.router.pick(request.state, _stream_of(request)) if self.router is not None else 0
        self.requests[r].put(("begin", self.fid))

        def run():
            plan = self._format().plan(request, **options)
            self._hash(plan)
            with self._lock:
                self._replica[id(plan)] = r
            return plan

        fut = self._planners.submit(run)
        fut.add_done_callback(lambda f: (f.cancelled() or f.exception() is not None) and self._failed(r))
        return fut

    def _failed(self, r: int) -> None:
        self.requests[r].put(("fail", self.fid))
        if self.router is not None:
            self.router.done(r)

    def follow_up(self, request, plan, branches, **options) -> cf.Future:
        """The family's next plan for a request, routed as a new plan is, or None."""
        def run():
            nxt = self._format().follow_up(request, plan, branches, **options)
            if nxt is not None:
                self._hash(nxt)
                r = self.router.pick(request.state, _stream_of(request)) if self.router is not None else 0
                self.requests[r].put(("begin", self.fid))
                with self._lock:
                    self._replica[id(nxt)] = r
            return nxt

        return self._planners.submit(run)

    def finish(self, request, plan, branches, **options) -> cf.Future:
        return self._planners.submit(lambda: self._format().finish(request, plan, branches, **options))

    def discard_plan(self, plan) -> None:
        with self._lock:
            r = self._replica.pop(id(plan))
        self._failed(r)

    def forward(self, plan) -> cf.Future:
        return self._send(plan)

    async def respond(self, request, plan, **options):
        """`server.respond` for a request planned here: stage by stage, or all of it in the GPU process for a family that
        reads its outputs on the device."""
        if not getattr(self.family, "on_device", False):
            return await respond(self, request, plan, **options)
        return await _stage(self._send(plan, request, options), cancel=self.cancel_forward)

    def _send(self, plan, *asked) -> cf.Future:
        """A plan to its GPU process, for its head outputs, or with `asked` (its request and options) for the answer."""
        rid = next(self._ids)
        fut: cf.Future = cf.Future()
        with self._lock:
            r = self._replica.pop(id(plan))
            self._check_connected()
            self._waiting[rid] = fut
            self._sent[fut] = (rid, r)
        self.requests[r].put(("answer", self.fid, rid, plan, *asked) if asked else
                             ("plan", self.fid, rid, dataclasses.replace(plan, data=None)))
        return fut

    def cancel_forward(self, future: cf.Future) -> None:
        with self._lock:
            sent = self._sent.get(future)
        if sent is not None:
            rid, r = sent
            self.requests[r].put(("cancel", self.fid, rid))

    def reserve(self, count: int) -> list[cf.Future]:
        tickets = [cf.Future() for _ in range(count)]
        ids = [next(self._ids) for _ in tickets]
        with self._lock:
            self._check_connected()
            self._waiting.update(zip(ids, tickets))
            self._reserved.update(zip(tickets, ids))
        self.requests[0].put(("admit", self.fid, ids))
        return tickets

    def release(self, ticket: cf.Future) -> None:
        with self._lock:
            rid = self._reserved.pop(ticket, None)
            if rid is None:
                return
            self._waiting.pop(rid, None)
        ticket.cancel()
        self.requests[0].put(("release", self.fid, rid))

    def flush_sessions(self) -> cf.Future:
        """Empty the session cache of every replica, the routing table that sent states to them and what every front
        end's planners keep (pictures; each replica answers once the other front ends have emptied theirs); its stats
        after (a list with several replicas), or None without one."""
        if self.router is not None:
            self.router.forget()
        self._forget()
        return self._control("flush")

    def _forget(self) -> None:
        flush = getattr(self.family, "flush_caches", None)   # what this front end's planners keep (pictures)
        if flush is not None:
            flush()

    def stats(self) -> cf.Future:
        """The GPU process's numbers, one dict per replica it runs (a list when there are several)."""
        return self._control("stats")

    def _control(self, command: str) -> cf.Future:
        calls = {next(self._ids): cf.Future() for _ in self.requests}
        with self._lock:
            self._check_connected()
            self._waiting.update(calls)
        for outbox, rid in zip(self.requests, calls):
            outbox.put((command, self.fid, rid))
        futs = list(calls.values())
        if len(futs) == 1:
            return futs[0]
        out: cf.Future = cf.Future()
        pending = set(futs)
        lock = threading.Lock()

        def done(future) -> None:
            with lock:
                pending.remove(future)
                if pending:
                    return
            if out.set_running_or_notify_cancel():
                try:
                    results = [f.result() for f in futs]
                except Exception as exc:
                    out.set_exception(exc)
                else:
                    out.set_result(results)

        for f in futs:
            f.add_done_callback(done)
        return out

    def _read(self):
        while True:
            try:
                rid, result, error = self.replies.get()
            except EOFError:
                self._disconnect()
                return
            if rid is None:   # another front end's /flush_cache: empty this one's too, then say so to that replica
                _, replica, token = result
                self._forget()
                self.requests[replica].put(("flushed", self.fid, token))
                continue
            with self._lock:
                fut = self._waiting.pop(rid, None)
                sent = self._sent.pop(fut, None)
            if sent is not None and self.router is not None:
                self.router.done(sent[1])
            if fut is None or not fut.set_running_or_notify_cancel():
                continue
            if sent is not None and self.router is not None and error is None:
                result[1]["replica"] = sent[1]
            if error is None:
                fut.set_result(result)
            else:   # as one process answers it: a request the engine refuses (a live stream's part) a 422, a
                fut.set_exception(_error_of(error))   # package it lacks a 500 that says which


_PASSED = (ValueError, ImportError)   # the errors a front end answers as the server in one process does (server.py)


def _error_line(exc: BaseException) -> str:
    """An error of the GPU process as the line a front end gets: the class it answers by (a subclass of ValueError is
    a ValueError) and the message."""
    kind = next((k for k in _PASSED if isinstance(exc, k)), type(exc))
    return f"{kind.__name__}: {exc}"


def _error_of(line: str) -> BaseException:
    """The exception a front end raises for an error line of the GPU process."""
    for kind in _PASSED:
        if line.startswith(f"{kind.__name__}: "):
            return kind(line[len(kind.__name__) + 2:])
    return RuntimeError(line)


def run_frontend(fid: int, model_dir: str, family_name: str, family_options: dict, model_name: str, requests, replies,
                 host: str, port: int, planners: int, access_log: bool, ready=(), route=None, admission=False,
                 sessions: bool = False) -> None:
    import uvicorn

    cls = formats.get(family_name)
    family = cls(cls.run_dir(model_dir), **family_options)
    router = Router(*route[:2], fid, len(requests), *route[2:]) if route is not None else None
    server = None

    def stop_accepting():
        if server is not None:
            server.should_exit = True

    bridge = RemoteBatcher(family, fid, [_PipeOutbox(writer) for writer in requests], _ReplyInbox(replies), planners,
                           router, on_disconnect=stop_accepting, sessions=sessions)
    app = create_app(types.SimpleNamespace(format=family), model_name=model_name, batcher=bridge,
                     ready=lambda: bridge.connected() and all(e.is_set() for e in ready),
                     admission=bridge if admission else None)
    config = uvicorn.Config(app, log_level="warning", access_log=access_log, backlog=2048, timeout_keep_alive=KEEP_ALIVE)
    server = uvicorn.Server(config)
    # with the protocol named: asyncio turns Nagle's algorithm off only on such sockets, and with it on an answer's body
    # waits for the client to acknowledge its headers, 40 ms on a kept connection
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM, socket.IPPROTO_TCP) as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEPORT, 1)
        sock.bind((host, port))
        if bridge.connected():
            server.run(sockets=[sock])


class _Here(cf.Future):
    """A coroutine on an event loop of another thread, as a future: `cancel` asks it to stop, and the future is done when
    it has (a round on the GPU runs to its end), as the batcher's own are."""

    def __init__(self, loop, work):
        super().__init__()
        self._loop = loop
        loop.call_soon_threadsafe(self._start, work)

    def _start(self, work) -> None:
        self._task = self._loop.create_task(work)
        self._task.add_done_callback(self._settle)

    def cancel(self) -> bool:
        """One more turn of the loop puts it behind the task's first step: a coroutine stopped before that would neither
        hand its plan on nor drop it."""
        self._loop.call_soon_threadsafe(self._loop.call_soon, lambda: self._task.cancel())
        return False

    def _settle(self, task) -> None:
        if task.cancelled():
            super().cancel()
        elif task.exception() is not None:
            self.set_exception(task.exception())
        else:
            self.set_result(task.result())


def _event_loop() -> asyncio.AbstractEventLoop:
    loop = asyncio.new_event_loop()
    threading.Thread(target=loop.run_forever, name="flide-rounds", daemon=True).start()
    return loop


def dispatch(batcher, requests, replies, admission=None, left=None) -> None:
    """GPU process: plans from the front ends into the batcher, head outputs back to the front end that asked ("answer":
    a plan with its request, for the answer).
    `left` (counts, this replica, replicas) with several replicas: counts[fid * replicas + r] the forwards of the exited
    front end fid still running on replica r, -1 until r has seen it exit. The replica with the admission slots holds a
    slot of an exited front end for each of its forwards running on any replica, and looks at the others' counts every
    POLL seconds while it holds some (their forwards end in other processes)."""
    counts, me, n_replicas = left if left is not None else (None, 0, 1)

    pending: list[dict[int, cf.Future]] = [{} for _ in replies]
    pending_lock = threading.Lock()
    reserved: list[dict[int, cf.Future]] = [{} for _ in replies]
    planning = [0 for _ in replies]
    dead: set[int] = set()

    def send(fid, message):
        if fid not in dead:
            replies[fid].put(message)

    def running(fid):
        """The forwards of front end fid still running on every replica, None while a replica has not counted them."""
        with pending_lock:
            here = len(pending[fid])
        if counts is None:
            return here
        others = [counts[fid * n_replicas + r] for r in range(n_replicas) if r != me]
        return None if min(others, default=0) < 0 else here + sum(others)

    def reclaim_slots(fid):
        """After a frontend dies, its remaining forwards each need one slot until collected."""
        outstanding = running(fid)
        if outstanding is None:
            return
        tickets = reserved[fid]
        for _ in range(len(tickets) - outstanding):
            _, ticket = tickets.popitem()
            admission.release(ticket)

    def answer(f, fid, rid):
        with pending_lock:
            pending[fid].pop(rid)
            if fid in dead:
                if counts is not None:
                    counts[fid * n_replicas + me] = len(pending[fid])
                requests.put(("reclaim", fid))
                return
        if f.cancelled():
            send(fid, (rid, None, "request cancelled"))
            return
        exc = f.exception()
        send(fid, (rid, None, _error_line(exc)) if exc is not None else (rid, f.result(), None))

    loop = None   # where the rounds of an "answer" run, from the first on
    held = set()   # exited front ends whose slots wait on the other replicas' counts
    flushes: dict[int, list] = {}   # a flush: [front end that asked, its call, front ends still emptying theirs, stats]
    tokens = itertools.count()

    def flushed(token, fid):
        """Front end fid has emptied its caches (or exited): the flush answers once none is left."""
        f = flushes.get(token)
        if f is None:
            return
        f[2].discard(fid)
        if not f[2]:
            del flushes[token]
            send(f[0], (f[1], f[3], None))

    while True:
        try:
            msg = requests.get(timeout=POLL) if held else requests.get()
        except queue.Empty:
            msg = ("reclaim", None)
        command, fid = msg[:2]
        if command == "reclaim":
            for f in [fid] if fid is not None else list(held):
                reclaim_slots(f)
                if not reserved[f]:
                    held.discard(f)
        elif fid in dead:
            continue
        elif command == "frontend_exit":
            with pending_lock:
                dead.add(fid)
                outstanding = list(pending[fid].values())
                if counts is not None:
                    counts[fid * n_replicas + me] = len(outstanding)
            batcher._planned(-planning[fid])
            planning[fid] = 0
            for rid, ticket in list(reserved[fid].items()):
                if not ticket.done():
                    del reserved[fid][rid]
                    admission.release(ticket)
            for future in outstanding:
                batcher.cancel_forward(future)
            reclaim_slots(fid)
            if reserved[fid] and counts is not None:
                held.add(fid)
            for token in list(flushes):
                flushed(token, fid)
            if len(dead) == len(replies):
                return
        elif command == "begin":
            planning[fid] += 1
            batcher._planned(1)
        elif command == "fail":
            planning[fid] -= 1
            batcher._planned(-1)
        elif command == "admit":
            _, fid, ids = msg
            for rid, ticket in zip(ids, admission.reserve(len(ids))):
                if not ticket.done() or ticket.result():
                    reserved[fid][rid] = ticket
                ticket.add_done_callback(lambda f, fid=fid, rid=rid: send(fid, (rid, f.result(), None)))
        elif command == "release":
            _, fid, rid = msg
            ticket = reserved[fid].pop(rid, None)
            if ticket is not None:
                admission.release(ticket)
        elif command == "cancel":
            _, fid, rid = msg
            with pending_lock:
                fut = pending[fid].get(rid)
            if fut is not None:
                batcher.cancel_forward(fut)
        elif command == "stats":
            _, fid, rid = msg
            sessions = batcher.engine.sessions
            payload = batcher.stats()
            if admission is not None:
                payload.update(admission.stats())
            payload["sessions"] = sessions.stats() if sessions is not None else None
            replies[fid].put((rid, payload, None))
        elif command == "flush":   # the engine's caches, then every other front end's (they answer "flushed")
            _, fid, rid = msg
            sessions = batcher.engine.sessions
            batcher.engine.flush_caches()
            token = next(tokens)
            flushes[token] = [fid, rid, {f for f in range(len(replies)) if f != fid and f not in dead},
                              sessions.stats() if sessions is not None else None]
            for f in flushes[token][2]:
                send(f, (None, ("flush", me, token), None))
            flushed(token, fid)
        elif command == "flushed":
            _, fid, token = msg
            flushed(token, fid)
        elif command in ("plan", "answer"):
            _, fid, rid, plan, *asked = msg
            planning[fid] -= 1
            if command == "plan":
                fut = batcher.forward(plan)
            else:
                request, options = asked
                loop = loop or _event_loop()
                fut = _Here(loop, respond(batcher, request, plan, **options))
            with pending_lock:
                pending[fid][rid] = fut
            fut.add_done_callback(lambda f, fid=fid, rid=rid: answer(f, fid, rid))


def _dispatch_channels(batcher, channels, admission=None, left=None) -> None:
    engine = getattr(batcher, "engine", None)
    family, heads = getattr(engine, "format", None), getattr(engine, "heads", {})
    if not getattr(family, "on_device", False) and any(getattr(h, "on_device", False) for h in heads.values()):
        raise SystemExit(f"--frontends and --replicas: the {family.name} family reads head outputs on the device, so its "
                         "class has to say on_device = True (flide.formats.base.Format)")
    requests = queue.SimpleQueue()
    replies = [_PipeOutbox(writer) for _, writer in channels]

    def receive(fid, reader):
        try:
            with reader:
                while True:
                    requests.put(reader.recv())
        except (EOFError, OSError):
            pass
        finally:
            replies[fid].close()
            requests.put(("frontend_exit", fid))

    for fid, (reader, _) in enumerate(channels):
        threading.Thread(target=receive, args=(fid, reader), name="flide-ipc-recv", daemon=True).start()
    dispatch(batcher, requests, replies, admission, left)


def start(n: int, model_dir: str, family_name: str, family_options: dict, model_name: str, host: str, port: int,
          planners: int, access_log: bool, replicas: int = 1, slack: int = 8, admission: bool = False,
          sessions: bool = False):
    """Start n front ends for `replicas` GPU processes (they serve /health as "loading" until every replica is up);
    returns what `serve` or `serve_replicas` needs (the routing arrays last, None with one replica)."""
    ctx = mp.get_context("spawn")
    _exit_on_sigterm()   # from here on SIGTERM exits as Ctrl-C does, and at exit the front ends stop (below)
    channels = [[] for _ in range(replicas)]
    ready = [ctx.Event() for _ in range(replicas)]
    route = (*shared(ctx, replicas, n), n, slack) if replicas > 1 else None
    procs = []
    for fid in range(n):
        requests, replies = [], []
        for replica_channels in channels:
            request_reader, request_writer = ctx.Pipe(duplex=False)
            reply_reader, reply_writer = ctx.Pipe(duplex=False)
            requests.append(request_writer)
            replies.append(reply_reader)
            replica_channels.append((request_reader, reply_writer))
        proc = ctx.Process(target=run_frontend, name=f"flide-front-{fid}", daemon=True,
                           args=(fid, model_dir, family_name, family_options, model_name, requests, replies, host, port,
                                 planners, access_log, ready, route, admission, sessions))
        proc.start()
        procs.append(proc)
        for connection in requests + replies:
            connection.close()
    atexit.register(_stop, procs)   # also when the model fails to load, or SIGTERM comes, before `serve` runs
    log.info("%d front ends for %d replica%s on %s:%d", n, replicas, "s" if replicas > 1 else "", host, port)
    return procs, channels, ready, route


def _exit_on_sigterm() -> None:
    """SIGTERM (kill, docker stop) ends this process as Ctrl-C does, so the `finally` that stops its front ends and
    replicas runs."""
    if threading.current_thread() is threading.main_thread():
        signal.signal(signal.SIGTERM, lambda signum, frame: sys.exit(128 + signum))


def _stop(procs, grace: float = 30.0) -> None:
    """Terminate the processes and wait until they have exited (a front end frees the port as it does); kill those
    still running after `grace` seconds. A second SIGTERM meanwhile is ignored, so it cannot cut the waiting short."""
    if threading.current_thread() is threading.main_thread():
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
    for p in procs:
        p.terminate()
    deadline = time.monotonic() + grace
    for p in procs:
        p.join(max(0.0, deadline - time.monotonic()))
    for p in procs:
        if p.is_alive():
            p.kill()
            p.join(5)


def serve(batcher, fronts, admission=None) -> None:
    """Feed the batcher from the front ends `start` made until stopped."""
    procs, channels, ready = fronts[:3]
    _exit_on_sigterm()
    ready[0].set()
    try:
        _dispatch_channels(batcher, channels[0], admission)
    finally:
        _stop(procs)
    raise SystemExit("all HTTP front ends exited")


def run_replica(i: int, build, channels, ready, limits=None, counts=None) -> None:
    """One replica's GPU process: build its batcher (`build()`, which loads the model), then feed it. `limits`
    (max running, max queued): this replica keeps the admission slots of the whole server. `counts`: the forwards of
    exited front ends still running, per front end and replica (`dispatch`)."""
    logging.basicConfig(level=logging.INFO, format=f"%(asctime)s replica {i} %(name)s %(levelname)s %(message)s")
    _exit_on_sigterm()   # `_stop` ends a replica with SIGTERM: exiting through Python stops its --tp workers too
    admission = None
    if limits is not None:
        from .admission import Admission

        admission = Admission(*limits)
    batcher = build()
    ready.set()
    log.info("replica %d ready", i)
    _dispatch_channels(batcher, channels, admission,
                       (counts, i, len(counts) // len(channels)) if counts is not None else None)
    raise SystemExit("all HTTP front ends exited")


def serve_replicas(build, gpus: list[str], fronts, limits=None) -> None:
    """One GPU process per entry of `gpus` (the GPU ids its device mask shows), each running `build` and serving the
    front ends `start` made, until one of them stops (exit code 1). The first replica keeps the admission slots
    (`limits`): the front ends ask it for them. A front end that exits takes its requests in flight out of the
    routing counts."""
    procs, channels, ready = fronts[:3]
    route = fronts[3] if len(fronts) > 3 else None
    ctx = mp.get_context("spawn")
    workers = []
    counts = ctx.Array("i", [-1] * (len(gpus) * len(procs)), lock=False)
    _exit_on_sigterm()
    before = {name: os.environ.get(name) for name in ("CUDA_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES")}
    try:   # the replicas started so far stop too when SIGTERM or an error comes while the others start
        try:
            for i, devices in enumerate(gpus):
                os.environ.update(device_mask(devices))   # a spawned process takes the environment of its start
                w = ctx.Process(target=run_replica, name=f"flide-replica-{i}",
                                args=(i, build, channels[i], ready[i], limits if i == 0 else None, counts))
                w.start()
                workers.append(w)
                for channel in channels[i]:
                    for connection in channel:
                        connection.close()
        finally:
            for name, value in before.items():
                if value is None:
                    os.environ.pop(name, None)
                else:
                    os.environ[name] = value
        log.info("%d replicas on GPUs %s", len(gpus), " | ".join(gpus))
        stops = [w.sentinel for w in workers]
        fronts_up = {p.sentinel: fid for fid, p in enumerate(procs)}
        while True:
            ended = wait(stops + list(fronts_up))
            if any(s in stops for s in ended):
                break
            for s in ended:
                fid = fronts_up.pop(s)
                log.error("front end %d stopped (exit code %s)", fid, procs[fid].exitcode)
                if route is not None:
                    drop(route[1], fid, len(workers))
        for i, w in enumerate(workers):
            if w.exitcode is not None:
                log.error("replica %d stopped (exit code %s)", i, w.exitcode)
    finally:
        _stop(procs + workers)
    raise SystemExit(1)

# SPDX-License-Identifier: Apache-2.0
