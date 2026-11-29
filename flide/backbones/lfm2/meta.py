"""Attention metadata of the LFM2 backbone and its graphs: block ranges standing in for the mask."""
from __future__ import annotations

import torch

from ...kernels import attention as attn_kernel


class _Meta:
    """Packed attention metadata: (job, branch, position) per token and the key ranges, with block ranges per query
    tile size."""

    def __init__(self, tok, ranges, groups: int = 0):
        self.tok = tok
        self.k1 = tok
        self.ranges = ranges
        self.groups = groups
        self._R: dict[tuple, torch.Tensor] = {}

    def R(self, cfg: dict) -> torch.Tensor:
        key = (cfg["BLOCK_M"], cfg["BLOCK_N"])
        R = self._R.get(key)
        if R is None:
            r = self.ranges
            R = self._R[key] = attn_kernel.block_ranges(r[:, 0], r[:, 1], r[:, 2], r[:, 3], *key, exact=True,
                                                         groups=self.groups)
        return R

# SPDX-License-Identifier: Apache-2.0
