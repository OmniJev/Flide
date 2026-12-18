"""A PyTorch outside the package's range is told apart from one inside it (no GPU needed)."""
from flide.runtime.env import torch_outside

SPEC = "torch>=2.14,<2.15"


def test_versions_inside_the_range():
    for v in ("2.14.0", "2.14.1", "2.14.1+cu126", "2.14.1+rocm7.2", "2.14.2a0+git1234"):
        assert not torch_outside(v, SPEC), v


def test_versions_outside_the_range():
    for v in ("2.12.1", "2.13.0", "2.13.0+cu126", "2.13.0+rocm7.2", "2.15.0", "2.15.0+cu132", "2.15.0a0+50eac81.nv26.10",
              "3.0.0"):
        assert torch_outside(v, SPEC), v


def test_an_unreadable_version_or_no_range_passes():
    assert not torch_outside("not-a-version", SPEC)
    assert not torch_outside("2.11.0", "torch")


def test_a_triton_older_than_every_shipped_release_is_told_apart():
    from flide.kernels.launcher import older

    shipped = ["3.8.0", "3.9.0"]
    for v in ("3.7.1", "3.6.0", "3.7.1+rocm7.1", "2.9.0"):
        assert older(v, shipped) == v, v
    for v in ("3.8.0", "3.8.1", "3.9.0+git1234", "3.10.0", "4.0.0"):
        assert older(v, shipped) is None, v
    assert older("not-a-version", shipped) is None
    assert older("3.7.1", []) is None


def test_the_package_ships_releases_to_compare_with():
    from flide.kernels.launcher import shipped

    assert shipped() and all(v.count(".") == 2 for v in shipped())

# SPDX-License-Identifier: Apache-2.0
