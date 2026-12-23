"""`serve --prefix-tree` and `--session-mark-dtype` stay accepted for the commands that carry them: the first asks for the
session cache when no size is given, the second only warns. And the front ends of a server with a session cache hash a
plan's prefix before it goes to the GPU process."""
import argparse
import logging
import pickle
import queue
from unittest.mock import MagicMock

import pytest
from fastapi.testclient import TestClient

from flide import formats
from flide.api import frontend, serve, server
from flide.formats.base import Plan, Read
from flide.runtime import engine, kernels_cli, online, session


class _Family(formats.Format):
    name = "fake"
    aliases = ("fake-alias",)


def _parse(*options):
    parser = argparse.ArgumentParser()
    serve.add_parser(parser.add_subparsers())
    return parser.parse_args(["serve", "--model", "unused", *options])


@pytest.fixture
def deployment(monkeypatch):
    import uvicorn

    monkeypatch.setattr(engine, "resolve_model", lambda model: model)
    monkeypatch.setattr(engine, "model_config", lambda model: None)
    monkeypatch.setattr(formats, "detect", lambda *args: _Family)
    mocks = {}
    for module, name in ((engine, "Engine"), (online, "Batcher"), (server, "create_app"),
                         (frontend, "start"), (frontend, "serve"), (uvicorn, "run"), (serve, "freeze_heap")):
        mocks[name] = MagicMock()
        monkeypatch.setattr(module, name, mocks[name])
    return mocks


@pytest.mark.parametrize("options, size", [((), 0.0), (("--prefix-tree",), "auto"),
                                           (("--prefix-tree", "--session-cache-gb", "4"), 4.0),
                                           (("--session-cache-gb", "0", "--prefix-tree"), 0.0)])
def test_prefix_tree_asks_for_the_session_cache_when_no_size_is_given(deployment, options, size):
    serve.run(_parse(*options))
    assert deployment["Engine"].call_args.kwargs["session_cache_gb"] == size


@pytest.mark.parametrize("options, sessions", [((), False), (("--prefix-tree",), True),
                                               (("--session-cache-gb", "4"), True)])
def test_front_ends_are_told_of_the_session_cache(deployment, options, sessions):
    serve.run(_parse("--frontends", "2", *options))
    assert deployment["start"].call_args.kwargs["sessions"] is sessions


def test_a_kernel_export_takes_it_for_the_sessions():
    parser = argparse.ArgumentParser()
    kernels_cli.add_parser(parser.add_subparsers())
    parse = lambda *options: parser.parse_args(["kernels", "export", "--model", "m", "--out", "o", *options])   # noqa: E731
    assert [parse(*o).sessions for o in ((), ("--sessions",), ("--prefix-tree",))] == [False, True, True]


def test_prefix_tree_is_refused_with_lora(deployment):
    with pytest.raises(SystemExit, match="--lora does not run with --session-cache-gb"):
        serve.run(_parse("--prefix-tree", "--lora", "name=path"))


def test_bf16_marks_warn_once_and_change_nothing(deployment, caplog):
    with caplog.at_level(logging.WARNING, logger="flide.serve"):
        serve.run(_parse())
        plain = dict(deployment["Engine"].call_args.kwargs)
        assert not caplog.records
        serve.run(_parse("--session-mark-dtype", "bf16"))
    assert [r.levelname for r in caplog.records] == ["WARNING"]
    assert dict(deployment["Engine"].call_args.kwargs) == plain


class _Planner:
    """A family that plans one fixed request."""

    def for_thread(self):
        return self

    def prepare(self):
        pass

    def plan(self, request, **options):
        return Plan(list(range(200)), [[1, 2]], (Read(None),))

    def follow_up(self, request, plan, branches, **options):
        return Plan(list(range(300)), [[3]], (Read(None),))


@pytest.mark.parametrize("sessions", [False, True])
def test_a_plan_leaves_the_front_end_with_its_hashes(sessions):
    to_gpu = queue.Queue()
    bridge = frontend.RemoteBatcher(_Planner(), 0, [to_gpu], queue.Queue(), planners=1, sessions=sessions)
    request = argparse.Namespace(state="s")
    first = bridge.plan(request).result(timeout=5)
    for plan in (first, bridge.follow_up(request, first, []).result(timeout=5)):
        made = session.chain(Plan(plan.prefix, plan.suffixes, plan.reads)) if sessions else None
        assert plan.chain == made
        bridge.forward(plan)
        while (message := to_gpu.get(timeout=5))[0] != "plan":
            pass
        assert pickle.loads(pickle.dumps(message[3])).chain == made   # as the pipe to the GPU process carries it


def test_a_plan_without_a_prefix_leaves_the_front_end_unhashed():
    """The engine gives it a prefix (formats.base.rooted), and hashes that: such a plan looks up what one process's does."""

    class Whole(_Planner):
        def plan(self, request, **options):
            return Plan([], [list(range(200)) + [1, 2], list(range(200)) + [3]], (Read(None),))

    to_gpu = queue.Queue()
    bridge = frontend.RemoteBatcher(Whole(), 0, [to_gpu], queue.Queue(), planners=1, sessions=True)
    bridge.forward(bridge.plan(argparse.Namespace(state="s")).result(timeout=5))
    while (message := to_gpu.get(timeout=5))[0] != "plan":
        pass
    sent = pickle.loads(pickle.dumps(message[3]))
    assert sent.chain is None and session.chain(engine._rooted(sent)) == session._blocks(list(range(200)))


def test_models_lists_name_description_and_date_alone():
    family = argparse.Namespace(name="fake", aliases=("fake-alias",), meta_key="meta")
    app = server.create_app(argparse.Namespace(format=family, sessions=None), model_name="m")
    models = TestClient(app).get("/v1/models").json()["models"]
    assert models and all(sorted(m) == ["description", "name", "release_date"] for m in models)

# SPDX-License-Identifier: Apache-2.0
