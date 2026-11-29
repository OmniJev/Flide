"""Tensor parallelism inside a backbone: the ranks there are, the CUDA graph capture mode collectives need, a product
whose input columns are split across ranks, and a rank's slice of heads or columns. runtime/tp.py starts the ranks."""
from __future__ import annotations

import torch


def world() -> int:
    import torch.distributed as dist

    return dist.get_world_size() if dist.is_available() and dist.is_initialized() else 1


def capture_mode() -> str:
    """CUDA graph capture mode: NCCL's watchdog thread queries events while a graph with collectives is captured."""
    return "thread_local" if world() > 1 else "global"


class RowParallel:
    """A product whose input columns are split across ranks: this rank's partial sum, added across ranks."""

    def __init__(self, w):
        self.w = w
        self.shape = w.shape

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        import torch.distributed as dist

        from ..kernels.fp8 import mm

        y = mm(x, self.w)
        dist.all_reduce(y)
        return y

    def into(self, x: torch.Tensor, out: torch.Tensor) -> None:
        import torch.distributed as dist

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
