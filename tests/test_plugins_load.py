"""Every installed plugin family and backbone loads: a broken one is only logged at serve time, and its models would
then be read as plain chat models."""
import importlib.util
from importlib.metadata import entry_points

import pytest


@pytest.mark.parametrize("group", ["flide.formats", "flide.backbones"])
def test_every_plugin_loads(group):
    eps = list(entry_points(group=group))
    if not eps and group == "flide.formats":
        pytest.skip("flide is not installed with its plugins")
    failed, skipped = [], []
    for ep in eps:
        try:
            ep.load()
        except ModuleNotFoundError as exc:
            if exc.name == "triton" and group == "flide.backbones" and not _have("triton"):
                skipped.append(ep.name)   # a CUDA backbone (a Mac runs the family through its own MLX code)
            else:
                failed.append(f"{ep.name} ({ep.value}): {type(exc).__name__}: {exc}")
        except Exception as exc:
            failed.append(f"{ep.name} ({ep.value}): {type(exc).__name__}: {exc}")
    assert not failed, failed
    if skipped:
        pytest.skip(f"no Triton here: backbones {', '.join(skipped)} not loaded")


def _have(module: str) -> bool:
    try:
        return importlib.util.find_spec(module) is not None
    except (ImportError, ValueError):
        return False


def test_families_keep_the_base_attributes():
    """No family turns an attribute the server and the engine read off every family into a method (d1's `aliases`
    once did, and `flide serve` stopped at its start)."""
    from flide import formats
    from flide.formats.base import Format

    formats.load_plugins()
    data = [n for n, v in vars(Format).items()
            if not n.startswith("_") and not callable(v) and not isinstance(v, (classmethod, staticmethod, property))]
    assert "aliases" in data
    bad = [f"{name}.{n}" for name, cls in formats._FORMATS.items() for n in data if callable(getattr(cls, n))]
    assert not bad, bad

# SPDX-License-Identifier: Apache-2.0
