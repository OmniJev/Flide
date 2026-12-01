"""Triton kernels. Importing this package routes Triton's run-time C builds through prebuilt modules
(launcher.py), before any kernel here or in fla is compiled, and has Triton keep every autotuner's timings in its
cache (TRITON_CACHE_AUTOTUNING, unless set): a GPU without a kernel bundle tunes a kernel once, not at every start.
The kept timings are keyed by Triton, the GPU target, the kernel's source and the configs; a bundle's picks still
go into the autotuners first (runtime/kcache.py)."""
import os

os.environ.setdefault("TRITON_CACHE_AUTOTUNING", "1")   # read when each autotuner is made, at its module's import

from .launcher import install as _install  # noqa: E402

_install()

# SPDX-License-Identifier: Apache-2.0
