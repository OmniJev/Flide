"""/flush_cache empties everything an engine keeps between requests: saved sessions, live streams, and what the backbone
and the family keep (pictures), for every model the server holds."""
import asyncio
import threading
from types import SimpleNamespace
from unittest.mock import MagicMock

from fastapi.testclient import TestClient

from flide.api import server
from flide.runtime.engine import Engine


def test_engine_flush_empties_sessions_streams_backbone_and_family():
    engine = Engine.__new__(Engine)
    engine._lock = threading.RLock()
    engine.sessions, engine.streams, engine.backbone, engine.format = (MagicMock() for _ in range(4))
    engine.flush_caches()
    engine.sessions.clear.assert_called_once_with()
    engine.streams.clear.assert_called_once_with()
    engine.backbone.flush_caches.assert_called_once_with()
    engine.format.flush_caches.assert_called_once_with()


def test_flush_cache_route_flushes_every_model():
    def model(name):
        family = SimpleNamespace(name=name, aliases=(), meta_key="meta")
        return SimpleNamespace(format=family, sessions=None, flush_caches=MagicMock())

    base, adapter = model("base"), model("adapter")
    app = server.create_app(base, model_name="m", others={"a": (adapter, SimpleNamespace())})
    assert TestClient(app).post("/flush_cache").status_code == 200
    base.flush_caches.assert_called_once_with()
    adapter.flush_caches.assert_called_once_with()


def test_the_server_answers_while_a_flush_waits_for_a_round():
    started, done = threading.Event(), threading.Event()

    def flush():
        started.set()
        assert done.wait(5), "nothing else ran until the flush gave up"

    family = SimpleNamespace(name="base", aliases=(), meta_key="meta")
    app = server.create_app(SimpleNamespace(format=family, sessions=None, flush_caches=flush), model_name="m")

    async def get(path):
        body, sent = asyncio.Queue(), []
        body.put_nowait({"type": "http.request", "body": b""})

        async def send(message):
            sent.append(message)

        await app({"type": "http", "method": "GET", "path": path, "headers": (), "query_string": b""}, body.get, send)
        return sent[0]["status"]

    async def scenario():
        flushing = asyncio.create_task(get("/flush_cache"))
        while not started.is_set():
            await asyncio.sleep(0.001)
        assert await get("/health") == 200 and not flushing.done()
        done.set()
        return await flushing

    assert asyncio.run(scenario()) == 200

# SPDX-License-Identifier: Apache-2.0
