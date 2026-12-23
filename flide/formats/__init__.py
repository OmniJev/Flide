"""Model families are plugins. The core ships two generic families, `next_token` and `template`, and imports no other by name.

A family package registers its Format subclass in the `flide.formats` entry point group:

    [project.entry-points."flide.formats"]
    myjev = "myjev_package:MyJev"

A script can also call `register` directly.

Which family serves a checkpoint, in order: the name given explicitly; the `format_id` in the
checkpoint's decision_config.json; the first family whose `detect` claims it, or a family made from that one that
claims it too; the built-in `next_token` family, which reads any chat model at the first token of its reply (logged as
such). A checkpoint whose decision_config.json names a format that is not installed is refused, with the package to
install, and so is one that no family claims but whose files mark a decision model (DECISION_FILES, or config.json keys
that start with one of DECISION_KEYS): read as a chat model it would not give its release's answers. `--format
next_token` reads it so anyway.
"""
from __future__ import annotations

import json
import logging
from importlib.metadata import entry_points
from pathlib import Path
from typing import Any

from .base import FINAL, Format, Plan, Read
from .registry import _FORMAT_IDS, _FORMATS, register

log = logging.getLogger("flide.formats")

GROUP = "flide.formats"
# files a chat model does not ship: a decision model's own configuration or its readout head
DECISION_FILES = ("decider_config.json", "dm_config.json", "head.json", "head.pt", "head.safetensors", "readout.pt",
                  "readout.safetensors", "schema_config.json", "vbll_head.json")
DECISION_KEYS = ("decision_", "jev_")   # config.json (or its text_config) keys of a decision model's own reading
CONTRIB = " More families come in the package flide-contrib (pip install flide-contrib)."
_loaded = False
_broken: dict[str, str] = {}   # plugin families that failed to load, with why


def load_plugins() -> None:
    """Import the installed plugin families (the `flide.formats` entry points), once."""
    global _loaded
    if _loaded:
        return
    _loaded = True
    from . import next_token, template, decision  # noqa: F401  built in, in the order they claim checkpoints
    for ep in entry_points(group=GROUP):
        try:
            ep.load()
        except Exception as exc:  # a broken plugin must not take the others down
            _broken[ep.name] = f"{type(exc).__name__}: {exc}"
            log.warning("format plugin %s (%s) failed to load: %s: %s", ep.name, ep.value, type(exc).__name__, exc)


def get(name: str) -> type[Format]:
    """The family registered under `name`, plugins included."""
    load_plugins()
    try:
        return _FORMATS[name]
    except KeyError:
        raise ValueError(f"unknown format {name!r}; installed: {', '.join(sorted(_FORMATS)) or 'none'}") from None


def names() -> list[str]:
    """The names of every installed family, plugins included."""
    load_plugins()
    return sorted(_FORMATS)


def read_decision_config(model_dir: str) -> dict | None:
    """The checkpoint's decision_config.json, or None."""
    path = Path(model_dir) / "decision_config.json"
    return json.loads(path.read_text()) if path.is_file() else None


def decision_marks(model_dir: str) -> list[str]:
    """What in a checkpoint's directory marks it a decision model: its DECISION_FILES and the config.json keys
    (top level or text_config) that start with one of DECISION_KEYS."""
    d = Path(model_dir)
    marks = [f for f in DECISION_FILES if (d / f).is_file()]
    try:
        cfg = json.loads((d / "config.json").read_text())
    except (OSError, ValueError):
        cfg = {}
    for part in (cfg, cfg.get("text_config") if isinstance(cfg.get("text_config"), dict) else {}):
        marks += [f"config.json {k}" for k in part if isinstance(k, str) and k.startswith(DECISION_KEYS)]
    return marks


def detect(model_dir: str, config: Any, name: str | None = None) -> type[Format]:
    """The family that serves a checkpoint: `name` when given, else the one its decision_config.json names by
    format_id, else the first family whose `detect` claims it (or one made from that family that claims it too), else
    next_token (a chat model read at the first token of its reply)."""
    if name:
        return get(name)
    load_plugins()
    dc = read_decision_config(model_dir)
    if dc and dc.get("format_id") in _FORMAT_IDS:
        return _FORMATS[_FORMAT_IDS[dc["format_id"]]]
    found = None
    for cls in _FORMATS.values():
        # the first that claims it, then one made from that family (it comes after it) that claims it too; what a shipped
        # configuration claims is template's, whichever families are written with it
        if (found is None or found.name != "template" and issubclass(cls, found)) and cls.detect(model_dir, config, dc):
            found = cls
    if found is not None:
        return found
    if dc:
        msg = f"no installed format serves {model_dir} (decision_config.json format_id {dc.get('format_id')!r}"
        msg += f", install {dc['package']!r})" if dc.get("package") else ")"
        raise ValueError(f"{msg}; installed: {', '.join(sorted(_FORMATS))}.{CONTRIB}")
    broken = "".join(f" The family {k} failed to load ({v}) and was not asked." for k, v in sorted(_broken.items()))
    marks = decision_marks(model_dir)
    if marks:
        raise ValueError(f"no installed family reads {model_dir}, and its files mark a decision model "
                         f"({', '.join(marks[:4])}{', ...' if len(marks) > 4 else ''}): read as a chat model it would "
                         f"not give its release's answers. Pass --format to choose a family (--format next_token reads "
                         f"it as a chat model anyway); installed: {', '.join(sorted(_FORMATS))}.{CONTRIB}{broken}")
    log.warning("no installed family claims %s; reading it as a chat model at the first token of its reply "
                "(format next_token). Pass --format to choose another.%s", model_dir, broken)
    return _FORMATS["next_token"]


__all__ = ["FINAL", "Format", "Plan", "Read", "decision_marks", "detect", "get", "load_plugins", "names",
           "read_decision_config", "register"]

# SPDX-License-Identifier: Apache-2.0
