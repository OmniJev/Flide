"""Attention metadata of the Gemma 4 backbone and its graphs: block ranges standing in for the mask, the sliding
layers' windows, and where an image's placeholder tokens run."""
from __future__ import annotations

import numpy as np
import torch

from ...kernels import attention as attn_kernel


class _Meta:
    """Packed attention metadata standing in for transformers' mask; block ranges per query tile size. With sessions,
    the first key source is the context buffer (`ctx`, metadata `k1`). The query tiles start at every request's
    prefix and branches (`groups` bounds their runs; `tiles`, the unwindowed ranges of a sliding layer, decide them), so
    a request's attention sums its keys the same way whatever else shares the round."""

    def __init__(self, tok, ranges, k1=None, ctx=None, groups: int = 0, tiles=None):
        self.tok = tok
        self.ranges = ranges
        self.k1 = tok if k1 is None else k1
        self.ctx = ctx
        self.groups = groups
        self.tiles = tiles
        self._R: dict[tuple, torch.Tensor] = {}

    def R(self, cfg: dict) -> torch.Tensor:
        key = (cfg["BLOCK_M"], cfg["BLOCK_N"])
        R = self._R.get(key)
        if R is None:
            r, t = self.ranges, self.tiles
            R = self._R[key] = attn_kernel.block_ranges(
                r[:, 0], r[:, 1], r[:, 2], r[:, 3], *key, exact=True, groups=self.groups,
                tiles_from=None if t is None else (t[:, 0], t[:, 1], t[:, 2], t[:, 3]))
        return R


def window_ranges(r: torch.Tensor, qpos: torch.Tensor, window: int) -> torch.Tensor:
    """Key ranges of the sliding layers: each query's ranges cut to start no more than `window` positions back, so a
    query tile visits about window + tile keys instead of its whole prefix. The first range starts at the key of
    position 0 (a prefix); the second holds the query's own run of the stream (branch, or padding)."""
    if not window:
        return r
    r = r.clone()
    idx = torch.arange(r.shape[0], device=r.device, dtype=r.dtype)
    r[:, 0] = torch.maximum(r[:, 0], torch.minimum(r[:, 0] + qpos.to(r.dtype) - (window - 1), r[:, 1]))
    r[:, 2] = torch.maximum(r[:, 2], torch.minimum(idx - (window - 1), r[:, 3]))
    return r


def vision_runs(ids: np.ndarray, placeholders) -> list[tuple[int, int]]:
    """[start, end) of every run of placeholder tokens in `ids` (the tokens of one image or video frame)."""
    mask = np.isin(ids, list(placeholders)).astype(np.int8)
    if not mask.any():
        return []
    edge = np.diff(np.concatenate([[0], mask, [0]]))
    return list(zip(np.flatnonzero(edge == 1).tolist(), np.flatnonzero(edge == -1).tolist()))

# SPDX-License-Identifier: Apache-2.0
