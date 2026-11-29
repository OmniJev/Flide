"""The registry of model families: `register` puts a Format subclass under its name and decision_config format_ids.
The built-in families and the plugins register here; `flide.formats` looks them up."""
from __future__ import annotations

import logging

from .base import Format

log = logging.getLogger("flide.formats")

_FORMATS: dict[str, type[Format]] = {}
_FORMAT_IDS: dict[str, str] = {}


def register(name: str, format_ids: tuple[str, ...] = ()):
    """Class decorator: make a Format available under `name`, and under each decision_config format_id."""
    def wrap(cls):
        if not (isinstance(cls, type) and issubclass(cls, Format)):
            raise TypeError(f"{cls!r} is not a Format subclass")
        if name in _FORMATS and _FORMATS[name] is not cls:
            log.warning("format %r registered twice; keeping %s", name, _FORMATS[name].__module__)
            return cls
        cls.name = name
        _FORMATS[name] = cls
        for fid in format_ids:
            _FORMAT_IDS[fid] = name
        return cls
    return wrap

# SPDX-License-Identifier: Apache-2.0
