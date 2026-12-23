"""On an AMD card MIOpen keeps its databases in this user's own folder (kernels/gpu.own_miopen), unless the environment
names one or the folder cannot be made; on NVIDIA nothing is set."""
import os

import pytest

from flide.kernels import gpu

NAMES = ("MIOPEN_USER_DB_PATH", "MIOPEN_CUSTOM_CACHE_DIR")


@pytest.fixture(name="after")
def _after(monkeypatch, tmp_path):
    def run(amd=True, cache=tmp_path / "cache", **env):
        for name in NAMES:
            monkeypatch.setenv(name, "")   # so that what is set below goes with the test
            monkeypatch.delenv(name)
        for name, value in {"FLIDE_CACHE": str(cache), **env}.items():
            monkeypatch.setenv(name, value)
        monkeypatch.setattr(gpu, "AMD", amd)
        gpu.own_miopen()
        return [os.environ.get(name) for name in NAMES]
    return run


def test_a_folder_of_the_users_own(after, tmp_path):
    own = tmp_path / "cache" / "miopen"
    assert after() == [str(own)] * 2 and own.is_dir()
    assert after(MIOPEN_USER_DB_PATH="/data/miopen") == ["/data/miopen", str(own)]


def test_nothing_to_set(after, tmp_path):
    assert after(amd=False) == [None, None] and not (tmp_path / "cache").exists()
    (tmp_path / "file").write_text("")
    assert after(cache=tmp_path / "file") == [None, None]

# SPDX-License-Identifier: Apache-2.0
