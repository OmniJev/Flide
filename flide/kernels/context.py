"""Rows copied inside a buffer of keys and values: a request of a session round whose prefix starts as another's does
gets the shared rows in its own region of the context buffer (backbones/qwen35/session_round.py), so attention reads one
range of prefix keys whoever computed them. The copies are a list of fixed length on the device, filled before a CUDA
graph is replayed; an empty list costs one launch whose programs return at once."""
from __future__ import annotations

import triton
import triton.language as tl

ROWS = 64   # rows one entry of the list copies at most


@triton.jit
def _copy_rows(K, V, RUNS, N, C: tl.constexpr, BLOCK_R: tl.constexpr, BLOCK_C: tl.constexpr):
    """Entry p of the list: `n` rows of K and of V, C values each, from row `src` on, onto the rows from `dst` on."""
    p = tl.program_id(0)
    n = tl.load(RUNS + 2 * N + p)
    if n > 0:
        r = tl.arange(0, BLOCK_R)
        src = (tl.load(RUNS + p) + r).to(tl.int64)
        dst = (tl.load(RUNS + N + p) + r).to(tl.int64)
        for c0 in range(0, C, BLOCK_C):
            c = c0 + tl.arange(0, BLOCK_C)
            m = (r < n)[:, None] & (c < C)[None, :]
            frm, to = src[:, None] * C + c[None, :], dst[:, None] * C + c[None, :]
            tl.store(K + to, tl.load(K + frm, mask=m, other=0), mask=m)
            tl.store(V + to, tl.load(V + frm, mask=m, other=0), mask=m)


def copy_rows(K, V, runs) -> None:
    """Copy runs of rows inside K and inside V (both [rows, heads, D], contiguous): for every i the runs[2, i] rows (at
    most ROWS, none at 0) from runs[0, i] on onto those from runs[1, i] on. `runs` int32 [3, n]; no row may be both read
    and written."""
    C = K.shape[1] * K.shape[2]
    _copy_rows[(runs.shape[1],)](K, V, runs, runs.shape[1], C=C, BLOCK_R=ROWS,
                                 BLOCK_C=min(256, triton.next_power_of_2(C)), num_warps=4)

# SPDX-License-Identifier: Apache-2.0
