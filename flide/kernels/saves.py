"""Saves inside a CUDA graph that copy only the slots a replay uses: rows taken from a buffer by an index on the device,
filled before the replay, where a negative index leaves its slot as it was. A graph with a fixed number of save slots
(backbones/qwen35/graphs.py: the recurrent states and convolution windows at a session round's save points) then costs
what the round saves, not what every slot would."""
from __future__ import annotations

import triton
import triton.language as tl


@triton.jit
def _take_rows(DST, SRC, IDX, N, BLOCK: tl.constexpr):
    """Values BLOCK * program 1 on of row r of DST (N values a row) from row IDX[r] of SRC; nothing when IDX[r] < 0."""
    r = tl.program_id(0)
    i = tl.load(IDX + r)
    if i >= 0:
        c = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
        m = c < N
        tl.store(DST + r.to(tl.int64) * N + c, tl.load(SRC + i.to(tl.int64) * N + c, mask=m), mask=m)


@triton.jit
def _take_windows(DST, X, SAVED, IDX, T, sx, CD, BLOCK: tl.constexpr):
    """Channels BLOCK * program 1 on of window r of DST ([CD, 4] a window, the oldest input first) from the rows
    IDX[4r + 3], ..., IDX[4r] (the newest first): a row q < T of X (its first CD values, rows sx apart), else row q - T
    of SAVED (CD values a row); nothing when IDX[4r] < 0."""
    r = tl.program_id(0)
    if tl.load(IDX + 4 * r) >= 0:
        w = tl.arange(0, 4)
        q = tl.load(IDX + 4 * r + 3 - w)[None, :]
        c = (tl.program_id(1) * BLOCK + tl.arange(0, BLOCK))[:, None]
        m = (c < CD) & (w[None, :] < 4)
        here, there = q < T, q >= T
        a = tl.load(X + q.to(tl.int64) * sx + c, mask=m & here, other=0)
        b = tl.load(SAVED + (q - T).to(tl.int64) * CD + c, mask=m & there, other=0)
        tl.store(DST + r.to(tl.int64) * (4 * CD) + c * 4 + w[None, :], tl.where(here, a, b), mask=m)


def take_rows(dst, src, idx) -> None:
    """dst[r] = src[idx[r]] for every r with idx[r] >= 0; the other rows of dst stay as they were. dst and src
    contiguous, of one dtype and one row shape; idx int32 [dst.shape[0]] on the device."""
    N = dst[0].numel()
    BLOCK = min(4096, triton.next_power_of_2(N))
    _take_rows[(dst.shape[0], triton.cdiv(N, BLOCK))](dst, src, idx, N, BLOCK=BLOCK, num_warps=4)


def take_windows(dst, x, saved, idx, cd: int) -> None:
    """Convolution windows dst[r] ([cd, 4], the oldest input first) from the rows idx[4r + 3], ..., idx[4r] (the
    newest first) for every r with idx[4r] >= 0: a row q < T of x[:, :cd] (x [T, cd or more], its values in a row next
    to one another), else row q - T of `saved` ([rows, cd]); the other windows stay as they were. dst [R, cd, 4] and
    `saved` contiguous, of x's dtype; idx int32 [4R] on the device."""
    BLOCK = min(1024, triton.next_power_of_2(cd))
    _take_windows[(dst.shape[0], triton.cdiv(cd, BLOCK))](dst, x, saved, idx, x.shape[0], x.stride(0), cd, BLOCK=BLOCK,
                                                          num_warps=4)

# SPDX-License-Identifier: Apache-2.0
