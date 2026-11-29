"""Every installed plugin family and backbone loads: a broken one is only logged at serve time, and its models would
then be read as plain chat models."""
from importlib.metadata import entry_points

import pytest


@pytest.mark.parametrize("group", ["flide.formats", "flide.backbones"])
def test_every_plugin_loads(group):
    eps = list(entry_points(group=group))
    if not eps and group == "flide.formats":
        pytest.skip("flide is not installed with its plugins")
    failed = []
    for ep in eps:
        try:
            ep.load()
        except Exception as exc:
            failed.append(f"{ep.name} ({ep.value}): {type(exc).__name__}: {exc}")
    assert not failed, failed

# SPDX-License-Identifier: Apache-2.0
