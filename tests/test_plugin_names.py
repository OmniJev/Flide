"""What a plugin from another package may import, call or wrap: the names, the order of the arguments it passes by
position, the keywords it passes by name, and the fields of the packed batch a backbone reads. Such a plugin breaks
when one of them changes, so a function only gains parameters with defaults, and a name that has to go keeps its old
path or form for one release with a FutureWarning first. Runs on the CPU.

In CALLS, "x" is an argument passed by position (in that order) and "x=" one passed by keyword.
"""
import dataclasses
import importlib
import inspect

import pytest

CALLS = {
    "flide.ranges.runs": ("ranges", "by_row="),
    "flide.runtime.ranges.runs": ("ranges", "by_row="),
    "flide.backbones.pack.pack": ("jobs", "device"),
    "flide.runtime.pack.pack": ("jobs", "device"),
    "flide.backbones.get": ("model_type",),
    "flide.backbones.register": ("cls",),
    "flide.backbones._load": (),
    "flide.backbones.base.Backbone.load": ("model_dir", "device=", "dtype=", "tp="),
    "flide.backbones.base.Backbone.forward": ("self", "batch", "pad_to="),
    "flide.formats.get": ("name",),
    "flide.formats.register": ("name", "format_ids="),
    "flide.formats.detect": ("model_dir", "config", "name"),
    "flide.runtime.env.synchronize": ("device",),
    "flide.runtime.env.empty_cache": ("device",),
    "flide.runtime.env.async_copies": ("device",),
    "flide.runtime.env.copies_done": ("device",),
    "flide.runtime.tp.launch": ("model_type", "model_dir", "device", "dtype", "size", "options"),
    "flide.runtime.engine.model_config": ("model_dir",),
    "flide.runtime.engine.resolve_model": ("name",),
    "flide.runtime.engine.eager_tokens": ("model_type", "backbone"),
    "flide.runtime.engine.Engine": ("model", "format=", "device=", "dtype=", "backbone_options=", "capture=",
                                         "session_cache_gb=", "batch_invariant="),
    "flide.runtime.engine.Engine.warmup": ("self",),
    "flide.runtime.engine.Engine.run_plans": ("self", "plans", "budget="),
    "flide.runtime.engine.Engine._host": ("self", "y", "head"),
    "flide.runtime.engine.Engine._kept": ("self", "head"),
    "flide.runtime.online.Batcher": ("engine", "planners=", "window_ms=", "gather_ms="),
    "flide.runtime.online.Batcher._loop": ("self",),
    "flide.runtime.offline.parse_kv": ("items",),
    "flide.api.server.create_app": ("engine", "model_name=", "batcher="),
    "flide.api.serve._family_options": ("cls", "options"),
    "flide.api.serve.default_name": ("model",),
    "flide.api.serve.freeze_heap": (),
    "flide.cli.main": ("argv",),
}
VALUES = {
    "flide.backbones.GROUP": "flide.backbones",
    "flide.formats.GROUP": "flide.formats",
    "flide.runtime.tp.GROUP": "flide.tp",
    "flide.formats.base.FINAL": None,
    "flide.backbones.base.Backbone.chunked_prefill": False,   # a backbone from elsewhere is never chunked unasked
    "flide.backbones.base.Backbone.branch_media": False,   # nor handed media inside branches
}
FIELDS = {
    "flide.backbones.pack.PackedBatch": (
        "input_ids", "positions", "job", "branch", "cu_prefix", "cu_suffix", "cu_prefix_cpu", "cu_suffix_cpu",
        "branch_job", "reads", "groups", "n_prefix_tokens", "n_jobs", "n_branches", "key_ranges", "set_ranges",
        "embeds", "pos3", "vision", "cache", "levels", "ctx", "resumes", "marks", "saved", "jobs", "attn_runs",
        "media_rows", "media"),
    "flide.backbones.pack.Job": (
        "prefix", "suffixes", "reads", "vision", "positions", "offset", "start", "resume", "marks", "blocks",
        "prefix_two_way", "segments", "media"),
}


def find(path: str):
    parts = path.split(".")
    for i in range(len(parts), 0, -1):
        try:
            obj = importlib.import_module(".".join(parts[:i]))
        except ModuleNotFoundError:
            continue
        for name in parts[i:]:
            obj = getattr(obj, name)
        return obj
    raise ModuleNotFoundError(path)


def mismatches(obj, call) -> list[str]:
    if isinstance(obj, type):   # a class is called through __init__ (Engine's __new__ only picks the device's engine)
        params = list(inspect.signature(obj.__init__).parameters.values())[1:]
    else:
        params = list(inspect.signature(obj).parameters.values())
    named = {p.name: p for p in params}
    by_position = [p for p in params if p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD)]
    any_keyword = any(p.kind is p.VAR_KEYWORD for p in params)
    positional = [a for a in call if not a.endswith("=")]
    keywords = [a[:-1] for a in call if a.endswith("=")]
    bad = [f"argument {i} is no longer {a}" for i, a in enumerate(positional)
           if i >= len(by_position) or by_position[i].name != a]
    bad += [f"takes no keyword {a}" for a in keywords
            if (a not in named and not any_keyword) or (a in named and named[a].kind is named[a].POSITIONAL_ONLY)]
    passed = set(positional) | set(keywords)
    bad += [f"{p.name} has no default, so a call without it breaks" for p in params
            if p.name not in passed and p.default is p.empty and p.kind not in (p.VAR_POSITIONAL, p.VAR_KEYWORD)]
    return bad


@pytest.mark.parametrize("path", sorted(CALLS))
def test_call(path):
    assert not mismatches(find(path), CALLS[path]), f"{path}: {'; '.join(mismatches(find(path), CALLS[path]))}"


@pytest.mark.parametrize("path", sorted(VALUES))
def test_value(path):
    assert find(path) == VALUES[path]


@pytest.mark.parametrize("path", sorted(FIELDS))
def test_fields(path):
    have = {f.name for f in dataclasses.fields(find(path))}
    assert not set(FIELDS[path]) - have, f"{path} lost {sorted(set(FIELDS[path]) - have)}"


def test_old_paths_are_the_same_objects():
    assert find("flide.runtime.ranges.runs") is find("flide.ranges.runs")
    for name in ("Job", "PackedBatch", "ReadGroup", "pack"):
        assert find(f"flide.runtime.pack.{name}") is find(f"flide.backbones.pack.{name}")

# SPDX-License-Identifier: Apache-2.0
