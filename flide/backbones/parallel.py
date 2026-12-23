"""Tensor parallelism inside a backbone: the ranks there are, the CUDA graph capture mode collectives need (and every
capture's way back from one that fails), a product whose input columns are split across ranks, and a rank's slice of
heads or columns. runtime/tp.py starts the ranks."""
from __future__ import annotations

import contextlib

import torch
import torch.distributed as dist


def world() -> int:
    return dist.get_world_size() if dist.is_available() and dist.is_initialized() else 1


def capture_mode() -> str:
    """CUDA graph capture mode: NCCL's watchdog thread queries events while a graph with collectives is captured."""
    return "thread_local" if world() > 1 else "global"


_streams: dict = {}   # device -> the stream captures take after one failed there (before: torch's own)


@contextlib.contextmanager
def capturing(g, pool=None, mode: str = "global"):
    """torch.cuda.graph(g, pool, mode), from which a capture that fails comes back: the stream current before it is
    current again, and later captures take a new stream. torch leaves its capture stream current after a capture that
    ends in an error, and HIP leaves that stream capturing, so every later capture and copy from the host would fail.
    One that ran out of memory ends well and keeps its stream: what its pool took is that stream's, and serves the next,
    smaller captures."""
    prev = torch.cuda.current_stream()
    dev = prev.device
    try:
        with torch.cuda.graph(g, pool=pool, stream=_streams.get(dev), capture_error_mode=mode):
            yield
    except BaseException as exc:
        torch.cuda.set_stream(prev)
        if not isinstance(exc, torch.OutOfMemoryError):
            _streams[dev] = torch.cuda.Stream(dev)
        raise


class RowParallel:
    """A product whose input columns are split across ranks: this rank's partial sum, added across ranks."""

    def __init__(self, w):
        self.w = w
        self.shape = w.shape

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        from ..kernels.fp8 import mm

        y = mm(x, self.w)
        dist.all_reduce(y)
        return y

    def into(self, x: torch.Tensor, out: torch.Tensor) -> None:
        from ..kernels.fp8 import mm_into

        if not out.is_contiguous():
            out.copy_(self(x))
            return
        mm_into(x, self.w, out)
        dist.all_reduce(out)


def split(n: int, rank: int, size: int) -> slice:
    if n % size:
        raise ValueError(f"{n} heads or columns do not split over {size} GPUs")
    return slice(rank * n // size, (rank + 1) * n // size)

# SPDX-License-Identifier: Apache-2.0
