"""Exercise online admission and cancellation with the real scheduler and a CPU stub model."""
import asyncio
import concurrent.futures as cf
import http.client
import itertools
import json
import multiprocessing as mp
import os
import queue
import socket
import struct
import threading
import time
import weakref
from dataclasses import dataclass
from types import SimpleNamespace

import pytest
import torch

from flide.api import frontend
from flide.api.admission import Admission
from flide.api.frontend import (RemoteBatcher, _dispatch_channels, _PipeOutbox, _ReplyInbox, dispatch,
                                     run_frontend, serve)
from flide.api.schema import SystemOneResponse, Usage
from flide.api.server import _stage, create_app
from flide.runtime.online import Batcher


@dataclass
class _Plan:
    state: str
    tokens: int
    data: object = None


class _Engine:
    budget = 100
    backbone = SimpleNamespace(device="cpu")
    sessions = None
    name = "fake"
    aliases = ()
    meta_key = "meta"

    def __init__(self):
        self.format = self
        self.planned = []
        self.launched = []
        self.unblock = threading.Event()

    def for_thread(self):
        return self

    def prepare(self):
        pass

    def plan(self, request, **options):
        self.planned.append(request.state)
        return _Plan(request.state, 1)

    def follow_up(self, request, plan, branches, **options):
        return None

    def finish(self, request, plan, branches, **options):
        return SystemOneResponse(model="fake", answers={}, usage=Usage(input_tokens=1, output_tokens=1)), {}

    def forward_launch(self, plans, *, mode):
        self.launched.append([plan.state for plan in plans])
        if any(plan.state == "hold" for plan in plans):
            assert self.unblock.wait(timeout=5)
        return plans

    def forward_collect(self, plans):
        return [None] * len(plans), ["packed"] * len(plans)


class _Family(_Engine):
    run_dir = staticmethod(str)

    def __init__(self, model_dir):
        super().__init__()


class _TracingBatcher(Batcher):
    def __init__(self, engine, **options):
        self.forwarded = {}
        super().__init__(engine, **options)

    def forward(self, plan):
        future = super().forward(plan)
        self.forwarded[plan.state] = future
        return future


def _request(app, body=None, *, path="/v1/systemone", method="POST", headers=()):
    messages = asyncio.Queue()
    messages.put_nowait({"type": "http.request", "body": json.dumps(body).encode()})
    status = None

    async def send(message):
        nonlocal status
        if message["type"] == "http.response.start":
            status = message["status"]

    async def run():
        await app({"type": "http", "method": method, "path": path, "headers": headers, "query_string": b""},
                  messages.get, send)
        return status

    return asyncio.create_task(run()), lambda: messages.put_nowait({"type": "http.disconnect"})


def _body(state):
    return {"state": state, "questions": {"flag": {"type": "noul", "instructions": "A question"}}}


async def _wait_for(predicate):
    while not predicate():
        await asyncio.sleep(0.001)


@pytest.mark.parametrize("remote", [False, True])
def test_online_limits_and_disconnect(monkeypatch, remote):
    monkeypatch.setattr(torch.cuda, "set_device", lambda device: None)
    engine = _Engine()
    batcher = _TracingBatcher(engine, planners=1, gather_ms=0)
    admission = Admission(max_running=2, max_queued=1)
    if remote:
        queue_to_gpu = queue.Queue()
        replies = [queue.Queue(), queue.Queue()]
        threading.Thread(target=dispatch, args=(batcher, queue_to_gpu, replies, admission), daemon=True).start()
        bridges = [RemoteBatcher(engine, index, [queue_to_gpu], reply, planners=1)
                   for index, reply in enumerate(replies)]
        app, other = [create_app(engine, "fake", batcher=bridge, admission=bridge) for bridge in bridges]
    else:
        app = other = create_app(engine, "fake", batcher=batcher, admission=admission)

    async def scenario():
        first, disconnect_first = _request(app, _body("hold"))
        await _wait_for(lambda: engine.launched == [["hold"]])
        second, disconnect_second = _request(other, _body("gpu queue"))
        await _wait_for(lambda: "gpu queue" in batcher.forwarded)
        rejected, _ = _request(other, {"requests": [_body("too"), _body("many")]})
        assert await rejected == 429
        queued, disconnect_queued = _request(app, _body("admission queue"))
        await _wait_for(lambda: admission.stats() == {"running_requests": 2, "queued_requests": 1})
        overflow, _ = _request(other, _body("overflow"))
        assert await overflow == 429
        disconnect_queued()
        assert await queued == 499
        disconnect_second()
        assert await second == 499
        assert batcher.forwarded["gpu queue"].cancelled()
        await _wait_for(lambda: admission.stats() == {"running_requests": 1, "queued_requests": 0})
        replacement, _ = _request(other, _body("replacement"))
        await _wait_for(lambda: "replacement" in batcher.forwarded)
        disconnect_first()
        await asyncio.sleep(0.02)
        assert admission.stats()["running_requests"] == 2
        assert not first.done()
        engine.unblock.set()
        assert await first == 499
        assert await replacement == 200
        assert engine.planned == ["hold", "gpu queue", "replacement"]
        assert engine.launched == [["hold"], ["replacement"]]
        await _wait_for(lambda: admission.stats() == {"running_requests": 0, "queued_requests": 0})
        assert batcher.stats()["planning"] == 0

    try:
        asyncio.run(asyncio.wait_for(scenario(), timeout=3))
    finally:
        engine.unblock.set()


def test_batch_token_budget_preserves_oversized_requests(monkeypatch):
    monkeypatch.setattr(torch.cuda, "set_device", lambda device: None)
    engine = _Engine()
    batcher = Batcher(engine, planners=1, max_round_tokens=10, gather_ms=0)
    batcher._planned(6)
    futures = [batcher.forward(_Plan("hold", 10))]
    try:
        futures += [batcher.forward(_Plan(str(tokens), tokens)) for tokens in (4, 5, 6, 14, 2)]
        engine.unblock.set()
        for future in futures:
            future.result(timeout=2)
        assert engine.launched == [["hold"], ["4", "5"], ["6"], ["14"], ["2"]]
    finally:
        engine.unblock.set()


def test_a_request_that_cannot_run_fails_alone(monkeypatch):
    """A round with a request the device has no memory for: the others run again, each in a round of its own, but for a
    live stream's part, which may have run already. The error keeps none of the failed round's memory."""
    monkeypatch.setattr(torch.cuda, "set_device", lambda device: None)

    class Memory:
        pass

    class Engine(_Engine):
        def forward_launch(self, plans, *, mode):
            held = Memory()
            self.held = weakref.ref(held)
            if any(plan.state == "big" for plan in super().forward_launch(plans, mode=mode)):
                raise torch.OutOfMemoryError("no memory")
            return plans

        def forward_collect(self, plans):
            return [plan.state for plan in plans], ["graph"] * len(plans)

    engine = Engine()
    batcher = Batcher(engine, planners=1, max_round_tokens=10, gather_ms=0)
    batcher._planned(6)
    futures = [batcher.forward(_Plan("hold", 10))]
    try:
        part = _Plan("part", 1)
        part.stream = SimpleNamespace(key="a stream")
        futures += [batcher.forward(p) for p in (_Plan("one", 1), _Plan("big", 1), part, _Plan("two", 1))]
        engine.unblock.set()
        cf.wait(futures, timeout=5)
        assert [f.exception() and str(f.exception()) for f in futures] == [None, None, "no memory", "no memory", None]
        assert [f.result()[0] for f in futures if not f.exception()] == ["hold", "one", "two"]
        assert engine.launched == [["hold"], ["one", "big", "part", "two"], ["one"], ["big"], ["two"]]
        assert futures[2].exception() is not None and engine.held() is None
        assert batcher.forward(_Plan("next", 1)).result(timeout=2)[0] == "next"
    finally:
        engine.unblock.set()


def test_a_request_the_engine_cannot_cost_fails_alone(monkeypatch):
    """With a session cache the GPU thread asks what a request costs before it takes it into a round: an error there is
    that request's, and the thread goes on."""
    monkeypatch.setattr(torch.cuda, "set_device", lambda device: None)

    class Engine(_Engine):
        sessions = object()

        def cost(self, plan):
            if plan.state == "odd":
                raise KeyError("no cost")
            return plan.tokens

        def shares_starts(self, plan):
            return False

    batcher = Batcher(Engine(), planners=1, gather_ms=0)
    futures = [batcher.forward(_Plan(state, 1)) for state in ("one", "odd", "two")]
    with pytest.raises(KeyError, match="no cost"):
        futures[1].result(timeout=5)
    assert futures[0].result(timeout=5) and futures[2].result(timeout=5)


@pytest.mark.parametrize("remote", [False, True])
@pytest.mark.parametrize("where, error", [("plan", SystemExit), *itertools.product(
    ("plan", "cost", "forward_launch", "forward_collect"), (StopIteration, cf.CancelledError))])
def test_an_error_no_await_takes_is_answered(monkeypatch, where, error, remote):
    """Raised where a request is planned or run: a 500 that names it, and its slot is free for the next. (0.2.5: after a
    StopIteration the request never ended, and kept its slot when its client had left.)"""
    monkeypatch.setattr(torch.cuda, "set_device", lambda device: None)
    engine = _Engine()
    engine.sessions, engine.cost, engine.shares_starts = object(), lambda plan: plan.tokens, lambda plan: False
    does = getattr(engine, where)

    def fails(got, **options):
        if got.state == "odd" if hasattr(got, "state") else any(p.state == "odd" for p in got):
            raise error("odd")
        return does(got, **options)

    setattr(engine, where, fails)
    batcher, admission = Batcher(engine, planners=1, gather_ms=0), Admission(1, 0)
    if remote:
        requests, replies = queue.Queue(), queue.Queue()
        threading.Thread(target=dispatch, args=(batcher, requests, [replies], admission), daemon=True).start()
        bridge = RemoteBatcher(engine, 0, [requests], replies, planners=1)
        app = create_app(engine, "fake", batcher=bridge, admission=bridge)
    else:
        app = create_app(engine, "fake", batcher=batcher, admission=admission)

    async def check():
        odd, _ = _request(app, _body("odd"))
        await asyncio.wait({odd}, timeout=5)
        assert odd.done(), "never answered"
        with pytest.raises(RuntimeError, match=f"{error.__name__}: odd"):   # which the server answers with a 500
            odd.result()
        await _wait_for(lambda: admission.stats()["running_requests"] == batcher.stats()["planning"] == 0)
        assert await _request(app, _body("next"))[0] == 200

    asyncio.new_event_loop().run_until_complete(check())   # asyncio.run would wait at its end for one that never ends


@pytest.mark.parametrize("body, loc", [
    ({"state": "cut \ud83d", "questions": {"q": {"type": "noul"}}}, ["body"]),
    ({"state": "s", "questions": {"\ud83d": {"type": "noul"}}}, ["body"]),
    ({"state": "s", "questions": {"q": {"type": "choice", "criteria": {"a": {"x": ["\ude00"]}, "b": None}}}}, ["body"]),
    ({"requests": [_body("whole \U0001f600"), _body("cut \ud83d"), _body("s")]}, ["body", "requests", 1])])
def test_a_text_cut_inside_a_character_is_refused(body, loc):
    """Half of a surrogate pair, as JavaScript's slice leaves of an emoji: a 422 that says so and where, before anything is
    planned. A whole pair is an emoji."""
    engine = _Engine()
    app = create_app(engine, "fake", batcher=Batcher(engine, planners=1, gather_ms=0))
    sent = []

    async def ask(what):
        messages = asyncio.Queue()
        messages.put_nowait({"type": "http.request", "body": json.dumps(what).encode()})

        async def send(message):
            sent.append(message)

        await app({"type": "http", "method": "POST", "path": "/v1/systemone", "headers": (), "query_string": b""},
                  messages.get, send)

    asyncio.run(ask(body))
    detail, = json.loads(sent[1]["body"])["detail"]
    assert sent[0]["status"] == 422 and detail["loc"] == loc and "half of a character" in detail["msg"]
    assert not engine.planned
    asyncio.run(asyncio.wait_for(ask({**_body("whole \U0001f600"), "note": "\\ud83d"}), timeout=5))
    assert sent[2]["status"] == 200 and engine.planned == ["whole \U0001f600"]


def test_limited_frontend_rejects_requests_before_model_ready():
    engine = _Engine()
    admission = Admission(max_running=1, max_queued=0)
    app = create_app(engine, "fake", admission=admission, ready=lambda: False)

    async def check():
        response, _ = _request(app, _body("loading"))
        assert await response == 503
        assert admission.stats() == {"running_requests": 0, "queued_requests": 0}

    asyncio.run(asyncio.wait_for(check(), timeout=2))


def test_api_key_optional_and_checked_before_admission():
    engine = _Engine()
    admission = Admission(max_running=1, max_queued=0)
    admission.reserve(1)
    open_app = create_app(engine, "fake")
    protected_app = create_app(engine, "fake", admission=admission, api_key="test-key")

    async def check():
        async def status(app, path, headers=()):
            method = "POST" if path == "/v1/systemone" else "GET"
            response, _ = _request(app, _body("example"), path=path, method=method, headers=headers)
            return await response

        correct = [(b"authorization", b"Bearer test-key")]
        wrong = [(b"authorization", b"Bearer bad-key")]
        assert await status(open_app, "/health") == 200
        assert await status(protected_app, "/health") == 200
        for path in ("/stats", "/v1/models", "/v1/systemone", "/flush_cache"):
            assert await status(protected_app, path) == 401
            assert await status(protected_app, path, wrong) == 401
        assert await status(protected_app, "/health", correct) == 200
        assert await status(protected_app, "/v1/systemone", correct) == 429
        assert admission.stats() == {"running_requests": 1, "queued_requests": 0}

    asyncio.run(asyncio.wait_for(check(), timeout=2))


def _crashing_frontend(writer, reader, sent):
    writer.send(("admit", 0, [0, 1, 2, 3]))
    for rid in range(3):
        assert reader.recv() == (rid, True, None)
    for rid, state in ((4, "hold"), (5, "abandoned")):
        writer.send(("begin", 0))
        writer.send(("plan", 0, rid, _Plan(state, 1)))
    writer.send(("begin", 0))
    os.write(writer.fileno(), struct.pack("!i", 100) + b"incomplete frame")
    sent.set()
    threading.Event().wait(15)


def test_frontend_death_reclaims_slots_and_isolates_partial_messages(monkeypatch):
    monkeypatch.setattr(torch.cuda, "set_device", lambda device: None)
    context = mp.get_context("spawn")
    dead_input, dead_writer = context.Pipe(duplex=False)
    dead_reader, dead_output = context.Pipe(duplex=False)
    live_input, live_writer = context.Pipe(duplex=False)
    live_reader, live_output = context.Pipe(duplex=False)
    sent = context.Event()
    process = context.Process(target=_crashing_frontend, args=(dead_writer, dead_reader, sent))
    process.start()
    dead_writer.close()
    dead_reader.close()
    engine = _Engine()
    batcher = _TracingBatcher(engine, planners=1, gather_ms=0, max_round_tokens=1)
    admission = Admission(max_running=3, max_queued=2)
    channels = [(dead_input, dead_output), (live_input, live_output)]
    threading.Thread(target=_dispatch_channels, args=(batcher, channels, admission), daemon=True).start()

    def reply():
        assert live_reader.poll(3), "the surviving front end did not receive a reply"
        return live_reader.recv()

    def stats_until(predicate):
        for revision in range(100):
            rid = 100 + revision
            live_writer.send(("stats", 1, rid))
            reply_id, stats, error = reply()
            assert reply_id == rid and error is None
            if predicate(stats):
                return stats
            time.sleep(0.01)
        pytest.fail(f"unexpected stats: {stats}")

    try:
        assert sent.wait(5)
        live_writer.send(("admit", 1, [40]))
        stats = stats_until(lambda stats: stats["queued_requests"] == 2 and stats["planning"] == 1 and
                            engine.launched == [["hold"]])
        assert stats["running_requests"] == 3
        process.kill()
        process.join(timeout=3)
        assert process.exitcode is not None and process.exitcode < 0

        assert reply() == (40, True, None)
        stats = stats_until(lambda stats: stats["queued_requests"] == 0 and stats["planning"] == 0)
        assert stats["running_requests"] == 2
        assert not batcher.forwarded["hold"].done()
        assert batcher.forwarded["abandoned"].cancelled()
        live_writer.send(("begin", 1))
        live_writer.send(("plan", 1, 41, _Plan("replacement", 1)))
        engine.unblock.set()
        reply_id, _, error = reply()
        assert reply_id == 41 and error is None
        live_writer.send(("release", 1, 40))
        stats = stats_until(lambda stats: stats["running_requests"] == stats["queued_requests"] == 0)
        assert stats["planning"] == 0
        assert engine.launched == [["hold"], ["replacement"]]
    finally:
        engine.unblock.set()
        if process.is_alive():
            process.kill()
        process.join(timeout=3)
        live_writer.close()
        live_reader.close()


@pytest.mark.parametrize("remote", [False, True])
def test_cancelled_planning_releases_input_before_worker_is_free(monkeypatch, remote):
    monkeypatch.setattr(torch.cuda, "set_device", lambda device: None)
    engine = _Engine()
    started = threading.Event()

    def plan(request, **options):
        if request.state == "hold":
            started.set()
            assert engine.unblock.wait(timeout=5)
        return _Plan(request.state, 1)

    engine.plan = plan
    batcher = (RemoteBatcher(engine, 0, [queue.Queue()], queue.Queue(), planners=1) if remote else
               Batcher(engine, planners=1))
    held = batcher.plan(SimpleNamespace(state="hold"))

    class Input:
        state = "cancelled"

    try:
        assert started.wait(2)
        for _ in range(12):
            request = Input()
            request.data = bytearray(1024 * 1024)
            reference = weakref.ref(request)
            future = batcher.plan(request)
            del request
            assert reference() is not None
            assert future.cancel()
            assert reference() is None
        assert not held.done()
        next_request = batcher.plan(SimpleNamespace(state="replacement"))
        engine.unblock.set()
        batcher.discard_plan(held.result(timeout=2))
        batcher.discard_plan(next_request.result(timeout=2))
        if not remote:
            assert batcher.stats()["planning"] == 0
    finally:
        engine.unblock.set()


def _stub_http_frontend(requests, replies, ready, port):
    from flide import formats

    formats.get = lambda name: _Family
    run_frontend(0, "unused", "fake", {}, "fake", [requests], [replies], "127.0.0.1", port, 1, False, [ready])


def _http_response(port, path, body=None, headers=None):
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=3)
    try:
        if body is None:
            connection.request("GET", path, headers=headers or {})
        else:
            connection.request("POST", path, json.dumps(body), {"Content-Type": "application/json", **(headers or {})})
        response = connection.getresponse()
        return response.status, json.loads(response.read())
    finally:
        connection.close()


def _http_status(port, path, body=None):
    return _http_response(port, path, body)[0]


def test_gpu_disconnect_fails_waiting_http_calls_and_stops_frontend():
    context = mp.get_context("spawn")
    request_reader, request_writer = context.Pipe(duplex=False)
    reply_reader, reply_writer = context.Pipe(duplex=False)
    ready = context.Event()
    ready.set()
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]
    proc = context.Process(target=_stub_http_frontend, args=(request_writer, reply_reader, ready, port))
    proc.start()
    request_writer.close()
    reply_reader.close()
    try:
        deadline = time.monotonic() + 5
        while True:
            try:
                assert _http_status(port, "/health") == 200
                break
            except ConnectionRefusedError:
                assert proc.is_alive() and time.monotonic() < deadline
                time.sleep(0.01)
        with cf.ThreadPoolExecutor(max_workers=2) as client:
            inference = client.submit(_http_status, port, "/v1/systemone", _body("pending"))
            for command in ("begin", "plan"):
                assert request_reader.poll(2)
                assert request_reader.recv()[0] == command
            waiting = client.submit(_http_status, port, "/stats")
            assert request_reader.poll(2)
            assert request_reader.recv()[0] == "stats"
            reply_writer.close()
            assert waiting.result(timeout=3) == 503
            assert inference.result(timeout=3) == 503
        proc.join(timeout=3)
        assert proc.exitcode == 0
        with pytest.raises(ConnectionRefusedError):
            _http_status(port, "/health")
    finally:
        if proc.is_alive():
            proc.kill()
        proc.join(timeout=3)
        reply_writer.close()
        request_reader.close()


def _exit_after_admitted(writer, reader):
    writer.send(("admit", 0, [0]))
    assert reader.recv() == (0, True, None)


def test_main_process_exits_when_last_frontend_closes(monkeypatch):
    monkeypatch.setattr(torch.cuda, "set_device", lambda device: None)
    context = mp.get_context("spawn")
    request_reader, request_writer = context.Pipe(duplex=False)
    reply_reader, reply_writer = context.Pipe(duplex=False)
    proc = context.Process(target=_exit_after_admitted, args=(request_writer, reply_reader))
    proc.start()
    request_writer.close()
    reply_reader.close()
    admission = Admission(max_running=1, max_queued=0)
    outcome = cf.Future()

    def run_main():
        try:
            serve(Batcher(_Engine(), planners=1), ([proc], [[(request_reader, reply_writer)]], [threading.Event()]),
                  admission)
        except BaseException as exc:
            outcome.set_exception(exc)
        else:
            outcome.set_result(None)

    threading.Thread(target=run_main, daemon=True).start()
    try:
        with pytest.raises(SystemExit, match="all HTTP front ends exited"):
            outcome.result(timeout=5)
        assert admission.stats() == {"running_requests": 0, "queued_requests": 0}
    finally:
        if proc.is_alive():
            proc.kill()
        proc.join(timeout=3)


def test_repeated_cancellation_keeps_slot_until_gpu_finishes(monkeypatch):
    monkeypatch.setattr(torch.cuda, "set_device", lambda device: None)
    engine = _Engine()
    batcher = _TracingBatcher(engine, planners=1)
    cancelling = threading.Event()
    original_cancel = batcher.cancel_forward

    def cancel_forward(future):
        original_cancel(future)
        cancelling.set()

    batcher.cancel_forward = cancel_forward
    admission = Admission(max_running=1, max_queued=0)
    app = create_app(engine, "fake", batcher=batcher, admission=admission)

    async def check():
        running, disconnect = _request(app, _body("hold"))
        await _wait_for(lambda: engine.launched == [["hold"]])
        disconnect()
        await _wait_for(cancelling.is_set)
        assert running.cancel()
        overflow, _ = _request(app, _body("overflow"))
        assert await overflow == 429
        assert not running.done()
        engine.unblock.set()
        with pytest.raises(asyncio.CancelledError):
            await running
        assert admission.stats()["running_requests"] == 0
        replacement, _ = _request(app, _body("replacement"))
        assert await replacement == 200

    try:
        asyncio.run(asyncio.wait_for(check(), timeout=3))
    finally:
        engine.unblock.set()


def test_repeated_cancellation_discards_completed_plan():
    async def check():
        plan = cf.Future()
        assert plan.set_running_or_notify_cancel()
        discarded = []
        request = asyncio.create_task(_stage(plan, discard=discarded.append))
        await asyncio.sleep(0)
        for _ in range(2):
            request.cancel()
            await asyncio.sleep(0)
            assert not request.done()
        plan.set_result("planned")
        with pytest.raises(asyncio.CancelledError):
            await request
        assert discarded == ["planned"]

    asyncio.run(asyncio.wait_for(check(), timeout=2))


@pytest.mark.parametrize("remote", [False, True])
@pytest.mark.parametrize("stage", ["plan", "follow_up", "finish"])
def test_disconnect_drains_running_cpu_stage(monkeypatch, remote, stage):
    monkeypatch.setattr(torch.cuda, "set_device", lambda device: None)
    engine = _Engine()
    started = threading.Event()
    original = getattr(engine, stage)

    def blocked(*args, **options):
        started.set()
        assert engine.unblock.wait(timeout=5)
        if stage == "follow_up":
            return _Plan("discarded follow-up", 1)
        return original(*args, **options)

    setattr(engine, stage, blocked)
    batcher = Batcher(engine, planners=1, gather_ms=0)
    admission = Admission(1, 0)
    if remote:
        requests, replies = queue.Queue(), queue.Queue()
        threading.Thread(target=dispatch, args=(batcher, requests, [replies], admission), daemon=True).start()
        bridge = RemoteBatcher(engine, 0, [requests], replies, planners=1)
        app = create_app(engine, "fake", batcher=bridge, admission=bridge)
    else:
        app = create_app(engine, "fake", batcher=batcher, admission=admission)

    async def check():
        running, disconnect = _request(app, _body("running"))
        await _wait_for(started.is_set)
        disconnect()
        await asyncio.sleep(0.02)
        assert not running.done()
        assert admission.stats() == {"running_requests": 1, "queued_requests": 0}
        overflow, _ = _request(app, _body("overflow"))
        assert await overflow == 429
        engine.unblock.set()
        assert await running == 499
        await _wait_for(lambda: admission.stats()["running_requests"] == batcher.stats()["planning"] == 0)
        assert not any("discarded follow-up" in batch for batch in engine.launched)

    try:
        asyncio.run(asyncio.wait_for(check(), timeout=3))
    finally:
        engine.unblock.set()


def test_disconnect_without_batcher_keeps_running_slot():
    engine = _Engine()
    started = threading.Event()

    def decide(request, **options):
        started.set()
        assert engine.unblock.wait(timeout=5)
        return engine.finish(request, None, None)

    engine.decide = decide
    admission = Admission(1, 0)
    app = create_app(engine, "fake", admission=admission)

    async def check():
        running, disconnect = _request(app, _body("running"))
        await _wait_for(started.is_set)
        disconnect()
        await asyncio.sleep(0.02)
        overflow, _ = _request(app, _body("overflow"))
        assert await overflow == 429
        assert not running.done()
        engine.unblock.set()
        assert await running == 499
        assert admission.stats() == {"running_requests": 0, "queued_requests": 0}

    try:
        asyncio.run(asyncio.wait_for(check(), timeout=3))
    finally:
        engine.unblock.set()


@pytest.mark.parametrize("remote", [False, True])
@pytest.mark.parametrize("with_meta", [False, True])
def test_accepted_batch_uses_slots_per_state(monkeypatch, remote, with_meta):
    httpx = pytest.importorskip("httpx")   # the one test here that talks HTTP
    monkeypatch.setattr(torch.cuda, "set_device", lambda device: None)
    engine = _Engine()
    batcher = Batcher(engine, planners=1, gather_ms=0)
    admission = Admission(1, 2)
    if remote:
        requests, replies = queue.Queue(), queue.Queue()
        threading.Thread(target=dispatch, args=(batcher, requests, [replies], admission), daemon=True).start()
        bridge = RemoteBatcher(engine, 0, [requests], replies, planners=1)
        app = create_app(engine, "fake", batcher=bridge, admission=bridge, with_meta=with_meta)
    else:
        app = create_app(engine, "fake", batcher=batcher, admission=admission, with_meta=with_meta)

    async def check():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app), base_url="http://test") as client:
            running = asyncio.create_task(client.post("/v1/systemone", json={
                "requests": [_body(state) for state in ("hold", "second", "third")]}))
            await _wait_for(lambda: engine.launched == [["hold"]])
            assert admission.stats() == {"running_requests": 1, "queued_requests": 2}
            overflow = await client.post("/v1/systemone", json=_body("overflow"))
            assert overflow.status_code == 429
            engine.unblock.set()
            response = await running
            assert response.status_code == 200
            body = response.json()
            assert body["model"] == "fake" and len(body["results"]) == 3
            for result in body["results"]:
                assert set(result) == ({"answers", "usage", "meta"} if with_meta else {"answers", "usage"})
                if with_meta:
                    assert result["meta"]["timing"]["total_s"] >= 0
            assert engine.planned == ["hold", "second", "third"]
            await _wait_for(lambda: admission.stats()["running_requests"] == admission.stats()["queued_requests"] == 0)

    try:
        asyncio.run(asyncio.wait_for(check(), timeout=3))
    finally:
        engine.unblock.set()


def _stub_limited_frontend(requests, replies, ready, port):
    from flide import formats

    formats.get = lambda name: _Family
    run_frontend(0, "unused", "fake", {}, "fake", [requests], [replies], "127.0.0.1", port,
                 1, False, [ready], admission=True)


def test_frontend_inherits_upstream_auth_and_metadata(monkeypatch):
    monkeypatch.setattr(torch.cuda, "set_device", lambda device: None)
    monkeypatch.setenv("FLIDE_API_KEY", "test-key")
    monkeypatch.setenv("FLIDE_NO_META", "1")
    context = mp.get_context("spawn")
    request_reader, request_writer = context.Pipe(duplex=False)
    reply_reader, reply_writer = context.Pipe(duplex=False)
    ready = context.Event()
    ready.set()
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]
    proc = context.Process(target=_stub_limited_frontend, args=(request_writer, reply_reader, ready, port))
    proc.start()
    request_writer.close()
    reply_reader.close()
    engine = _Engine()
    batcher = Batcher(engine, planners=1, gather_ms=0)
    admission = Admission(1, 0)
    dispatcher = threading.Thread(target=_dispatch_channels,
        args=(batcher, [(request_reader, reply_writer)], admission), daemon=True)
    dispatcher.start()
    try:
        deadline = time.monotonic() + 8
        while True:
            try:
                assert _http_status(port, "/health") == 200
                break
            except ConnectionRefusedError:
                assert proc.is_alive() and time.monotonic() < deadline
                time.sleep(0.01)
        assert _http_status(port, "/stats") == 401
        assert _http_status(port, "/v1/systemone", _body("unauthenticated")) == 401
        assert admission.stats() == {"running_requests": 0, "queued_requests": 0}
        headers = {"Authorization": "Bearer test-key"}
        with cf.ThreadPoolExecutor(max_workers=1) as client:
            pending = client.submit(_http_response, port, "/v1/systemone", _body("hold"), headers)
            deadline = time.monotonic() + 3
            while engine.launched != [["hold"]]:
                assert time.monotonic() < deadline
                time.sleep(.01)
            assert admission.stats() == {"running_requests": 1, "queued_requests": 0}
            assert _http_status(port, "/health") == 200
            assert _http_response(port, "/v1/systemone", _body("overflow"), headers)[0] == 429
            engine.unblock.set()
            status, body = pending.result(timeout=3)
            assert status == 200 and set(body) == {"model", "answers", "usage"}
        deadline = time.monotonic() + 3
        while admission.stats()["running_requests"]:
            assert time.monotonic() < deadline
            time.sleep(.01)
    finally:
        engine.unblock.set()
        if proc.is_alive():
            proc.terminate()
        proc.join(timeout=3)
        if proc.is_alive():
            proc.kill()
            proc.join(timeout=3)
        dispatcher.join(timeout=3)


def test_a_front_end_answers_a_kept_connection_at_once_and_keeps_it():
    """An answer goes out in two writes, headers and body. With Nagle's algorithm on, the second waits for the client to
    acknowledge the first, which it puts off for 40 ms (0.2.5: 41 ms added to every request through front ends). The
    connection is still there past uvicorn's own 5 s, at which a request on its way would be lost."""
    context = mp.get_context("spawn")
    _requests, request_writer = context.Pipe(duplex=False)
    reply_reader, _replies = context.Pipe(duplex=False)
    ready = context.Event()
    ready.set()
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]
    proc = context.Process(target=_stub_http_frontend, args=(request_writer, reply_reader, ready, port))
    proc.start()
    try:
        deadline = time.monotonic() + 30
        while True:
            try:
                assert _http_status(port, "/health") == 200
                break
            except ConnectionRefusedError:
                assert proc.is_alive() and time.monotonic() < deadline
                time.sleep(0.01)
        kept, took = http.client.HTTPConnection("127.0.0.1", port, timeout=3), []
        for _ in range(40):   # the first answers of a connection are acknowledged at once
            start = time.perf_counter()
            kept.request("GET", "/health")
            kept.getresponse().read()
            took.append(time.perf_counter() - start)
        assert min(took[20:]) < 0.03, took[20:]
        time.sleep(5.5)
        kept.request("GET", "/health")
        assert kept.getresponse().status == 200
        kept.close()
    finally:
        proc.terminate()
        proc.join(timeout=3)


def _front_end_stand_in(*ends):
    time.sleep(600)


def _no_model():
    return SimpleNamespace()


def _serving_process(replicas, pids):
    """`flide serve` with front ends (stand-ins that only sleep) and, with `replicas` > 1, that many replica processes
    built without a model; sends the PIDs of every process it started."""
    from flide.api import frontend

    context = mp.get_context("spawn")
    channels = [[] for _ in range(replicas)]
    procs = []
    for _ in range(2):
        ends = []
        for replica_channels in channels:
            request_reader, request_writer = context.Pipe(duplex=False)
            reply_reader, reply_writer = context.Pipe(duplex=False)
            replica_channels.append((request_reader, reply_writer))
            ends += [request_writer, reply_reader]
        procs.append(context.Process(target=_front_end_stand_in, args=ends, daemon=True))
        procs[-1].start()
    want = len(procs) + (replicas if replicas > 1 else 0)

    def report():   # once all have started and SIGTERM has its handler, as when a model has loaded
        import signal

        while len(mp.active_children()) < want or signal.getsignal(signal.SIGTERM) == signal.SIG_DFL:
            time.sleep(0.05)
        pids.send([p.pid for p in mp.active_children()])

    threading.Thread(target=report, daemon=True).start()
    ready = [context.Event() for _ in range(replicas)]
    if replicas > 1:
        frontend.serve_replicas(_no_model, [""] * replicas, (procs, channels, ready))
    else:
        serve(SimpleNamespace(), (procs, channels, ready))


def _running(pid):
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    try:
        with open(f"/proc/{pid}/stat") as f:
            return f.read().rsplit(")", 1)[1].split()[0] != "Z"
    except OSError:
        return False


@pytest.mark.parametrize("replicas", [1, 2])
def test_sigterm_stops_every_process_before_exit(replicas):
    """`kill PID` of the serving process: by the time it has exited, its front ends and replicas have too (they
    hold the port and the GPUs)."""
    import signal

    context = mp.get_context("spawn")
    reader, writer = context.Pipe(duplex=False)
    proc = context.Process(target=_serving_process, args=(replicas, writer))
    proc.start()
    writer.close()
    children = []
    try:
        assert reader.poll(60)
        children = reader.recv()
        assert len(children) == 2 + (replicas if replicas > 1 else 0)
        os.kill(proc.pid, signal.SIGTERM)
        proc.join(60)
        assert proc.exitcode is not None
        assert [pid for pid in children if _running(pid)] == []
    finally:
        for pid in children:
            if _running(pid):
                os.kill(pid, signal.SIGKILL)
        if proc.is_alive():
            proc.kill()
        proc.join(5)


@pytest.mark.parametrize("remote", [False, True])
def test_front_ends_answer_the_errors_one_process_answers(remote):
    """A forward the GPU process fails answers through a front end as it does in one process: a ValueError of any
    subclass a 422 with its message, a missing package a 500 that names it."""

    class Refused(ValueError):
        pass

    failures = {"refused": Refused("a part out of order"), "lacks": ModuleNotFoundError("No module named 'torchvision'")}
    engine = _Engine()
    engine.forward_collect = lambda plans: ([failures.get(plan.state) for plan in plans], ["packed"] * len(plans))
    batcher = Batcher(engine, planners=1, gather_ms=0)
    admission = Admission(4, 4)
    if remote:
        requests, replies = queue.Queue(), queue.Queue()
        threading.Thread(target=dispatch, args=(batcher, requests, [replies], admission), daemon=True).start()
        bridge = RemoteBatcher(engine, 0, [requests], replies, planners=1)
        app = create_app(engine, "fake", batcher=bridge, admission=bridge)
    else:
        app = create_app(engine, "fake", batcher=batcher, admission=admission)

    async def answer(state):
        messages = asyncio.Queue()
        messages.put_nowait({"type": "http.request", "body": json.dumps(_body(state)).encode()})
        sent = []

        async def send(message):
            sent.append(message)

        scope = {"type": "http", "method": "POST", "path": "/v1/systemone", "headers": (), "query_string": b""}
        await app(scope, messages.get, send)
        body = b"".join(m.get("body", b"") for m in sent if m["type"] == "http.response.body")
        return sent[0]["status"], body.decode()

    async def check():
        return await answer("refused"), await answer("lacks")

    (refused, refused_body), (lacks, lacks_body) = asyncio.run(asyncio.wait_for(check(), timeout=3))
    assert refused == 422 and "a part out of order" in refused_body, (refused, refused_body)
    assert lacks == 500 and "torchvision" in lacks_body, (lacks, lacks_body)


class _OnDevice(_Engine):
    """A family that reads its head outputs on the device (`Format.on_device`), with what only the process that loads the
    model has: a front end's copy (`weight` None) can plan, no more."""
    on_device = True

    def __init__(self, weight=None):
        super().__init__()
        self.weight = weight

    def plan(self, request, **options):
        return _Plan(request.state, 1, data=[request.state])

    def forward_collect(self, plans):
        return [[[torch.tensor([float(len(plan.state))])]] for plan in plans], ["graph"] * len(plans)

    def follow_up(self, request, plan, branches, **options):
        if request.state == "twice" and len(plan.data) == 1:
            return _Plan("twice more", 1, data=[*plan.data, float(branches[0][0] @ self.weight)])
        return None

    def finish(self, request, plan, branches, **options):
        if request.state == "refused":
            raise ValueError("no answer to this one")
        seen = [*plan.data[1:], float(branches[0][0] @ self.weight)]
        return (SystemOneResponse(model="fake", answers={"flag": {"type": "noul", "noul": sum(seen) / 100}},
                                  usage=Usage(input_tokens=1, output_tokens=1)), {"seen": seen, "asked": request.state})


@pytest.mark.parametrize("remote", [False, True])
def test_a_family_that_reads_on_the_device_answers_through_front_ends(monkeypatch, remote):
    """The further rounds and the answer of such a family are made in the GPU process: the same answers, errors and slots
    as in one process, over real pipes. (0.2.5: every request a 500, the front end lacking the readout.)"""
    monkeypatch.setattr(torch.cuda, "set_device", lambda device: None)
    engine = _OnDevice(torch.tensor([2.0]))
    batcher = Batcher(engine, planners=1, gather_ms=0)
    admission = Admission(2, 4)
    if remote:
        request_reader, request_writer = mp.Pipe(duplex=False)
        reply_reader, reply_writer = mp.Pipe(duplex=False)
        threading.Thread(target=_dispatch_channels, args=(batcher, [(request_reader, reply_writer)], admission),
                         daemon=True).start()
        front = _OnDevice()
        bridge = RemoteBatcher(front, 0, [_PipeOutbox(request_writer)], _ReplyInbox([reply_reader]), planners=1)
        app = create_app(front, "fake", batcher=bridge, admission=bridge)
    else:
        app = create_app(engine, "fake", batcher=batcher, admission=admission)

    async def ask(state):
        messages, sent = asyncio.Queue(), []
        messages.put_nowait({"type": "http.request", "body": json.dumps(_body(state)).encode()})

        async def send(message):
            sent.append(message)

        await app({"type": "http", "method": "POST", "path": "/v1/systemone", "headers": (), "query_string": b""},
                  messages.get, send)
        return sent[0]["status"], json.loads(b"".join(m.get("body", b"") for m in sent[1:]))

    async def check():
        engine.unblock.set()
        status, once = await ask("once")
        assert status == 200 and once["answers"]["flag"]["noul"] == 0.08, once   # 2 x the length of the state
        assert once["meta"]["seen"] == [8.0] and once["meta"]["path"] == "graph" and once["meta"]["round"] == 1
        assert set(once["meta"]["timing"]) == {"plan_s", "queue_s", "forward_s", "gpu_wait_s", "total_s"}
        status, twice = await ask("twice")
        assert status == 200 and twice["meta"]["seen"] == [10.0, 20.0] and twice["meta"]["asked"] == "twice", twice
        status, refused = await ask("refused")
        assert status == 422 and "no answer to this one" in json.dumps(refused), refused
        assert engine.launched == [["once"], ["twice"], ["twice more"], ["refused"]]

        engine.unblock.clear()   # a client that leaves while its round is on the GPU keeps its slot until the round ends
        held, leave = _request(app, _body("hold"))
        await _wait_for(lambda: engine.launched[-1] == ["hold"])
        leave()
        await asyncio.sleep(0.05)
        assert not held.done() and admission.stats()["running_requests"] == 1
        engine.unblock.set()
        assert await held == 499
        await _wait_for(lambda: admission.stats()["running_requests"] == batcher.stats()["planning"] == 0)
        assert (await ask("once"))[0] == 200

    try:
        asyncio.run(asyncio.wait_for(check(), timeout=10))
    finally:
        engine.unblock.set()


def test_a_cancel_right_behind_its_request_drops_the_plan(monkeypatch):
    """A client gone at once: the request and its cancel are both there before the event loop has run a step of either.
    The request is cancelled, and no longer counted as one being planned, which every later round would wait for."""
    monkeypatch.setattr(torch.cuda, "set_device", lambda device: None)
    go, event_loop = threading.Event(), frontend._event_loop

    def busy():
        loop = event_loop()
        loop.call_soon_threadsafe(go.wait, 5)
        return loop

    monkeypatch.setattr(frontend, "_event_loop", busy)
    engine = _OnDevice(torch.tensor([2.0]))
    batcher = Batcher(engine, planners=1, gather_ms=0)
    requests, replies = queue.Queue(), queue.Queue()
    threading.Thread(target=dispatch, args=(batcher, requests, [replies]), daemon=True).start()
    try:
        for message in (("begin", 0), ("answer", 0, 1, _Plan("hold", 1, data=["hold"]), SimpleNamespace(state="hold"), {}),
                        ("cancel", 0, 1), ("stats", 0, 2)):
            requests.put(message)
        rid, stats, _ = replies.get(timeout=5)   # sent once the cancel is on its way
        assert rid == 2 and stats["planning"] == 1
        go.set()
        engine.unblock.set()   # whether the GPU thread had taken it already or not
        assert replies.get(timeout=5) == (1, None, "request cancelled")
        assert batcher.stats()["planning"] == 0
    finally:
        go.set()
        engine.unblock.set()
        requests.put(("frontend_exit", 0))


def test_front_ends_need_a_family_to_say_that_it_reads_on_the_device():
    engine = SimpleNamespace(format=SimpleNamespace(name="mine"), heads={"h": SimpleNamespace(on_device=True)})
    (request_reader, gone), (_, reply_writer) = mp.Pipe(duplex=False), mp.Pipe(duplex=False)
    gone.close()   # the front end has exited: without the check the GPU process stops here
    with pytest.raises(SystemExit, match="mine family .* on_device = True"):
        _dispatch_channels(SimpleNamespace(engine=engine, _planned=lambda n: None), [(request_reader, reply_writer)])


class _Keeper:
    """A family's planners keeping pictures between requests: how often /flush_cache emptied them."""

    def __init__(self):
        self.flushes = 0

    def flush_caches(self):
        self.flushes += 1

    def for_thread(self):
        return self

    def prepare(self):
        pass


@pytest.mark.parametrize("exits", [False, True])
def test_flush_empties_every_front_end_before_it_answers(exits):
    """/flush_cache on one front end empties what every front end keeps, and answers once they all have (a front end
    that exits instead counts as done)."""
    engine = SimpleNamespace(sessions=None, flushes=0)
    engine.flush_caches = lambda: setattr(engine, "flushes", engine.flushes + 1)
    to_gpu, replies = queue.Queue(), [queue.Queue(), queue.Queue()]
    threading.Thread(target=dispatch, args=(SimpleNamespace(engine=engine, _planned=lambda d: None), to_gpu, replies),
                     daemon=True).start()
    keepers = [_Keeper(), _Keeper()]
    bridges = [RemoteBatcher(keepers[i], i, [to_gpu], replies[i], planners=1) for i in range(1 if exits else 2)]
    flush = bridges[0].flush_sessions()
    if exits:   # front end 1 never reads its pipe, then exits
        with pytest.raises(cf.TimeoutError):
            flush.result(timeout=0.3)
        to_gpu.put(("frontend_exit", 1))
    assert flush.result(timeout=3) is None
    assert engine.flushes == 1 and [k.flushes for k in keepers] == [1, 0 if exits else 1]
    for i in range(len(bridges)):
        to_gpu.put(("frontend_exit", i))

# SPDX-License-Identifier: Apache-2.0
