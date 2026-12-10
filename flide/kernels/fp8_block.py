"""Dense matrix products with block-scaled float8 weights, as the FP8 checkpoints of dense Qwen3.5 models store them
(Qwen's own and their fine-tunes): e4m3 weights with one scale for every 128 x 128 block (`weight_scale_inv`,
w = q * scale). A row going into a product is scaled to float8 per 128 columns on the fly (moe_block8.quantize_groups:
scale = amax / 448), and each 128-wide step of the product, float8 by float8 into float32, is multiplied by the row's
scale and the block's before it joins the sum: the w8a8 block products the checkpoints are served with elsewhere. One
tile shape whatever the number of rows, so a row's result does not depend on the rows beside it.
"""
from __future__ import annotations

from typing import NamedTuple

import torch
import triton
import triton.language as tl

from .fp8 import mm
from .moe_block8 import GROUP, quantize_groups


@triton.jit(do_not_specialize=["M"])   # rows follow the round: one compile for all
def _block_kernel(A, SA, B, SB, C, M, N, K, sa, ssa, sb, ssb, sc, BM: tl.constexpr, BN: tl.constexpr,
                  BK: tl.constexpr, GM: tl.constexpr):
    pid = tl.program_id(0)
    nbm = tl.cdiv(M, BM)
    width = GM * tl.cdiv(N, BN)
    first = pid // width * GM
    size = tl.minimum(nbm - first, GM)
    pm = first + pid % width % size
    pn = pid % width // size
    rows = pm * BM + tl.arange(0, BM)
    cols = pn * BN + tl.arange(0, BN)
    mr = rows < M
    mc = cols < N
    ks = tl.arange(0, BK)
    a_ptr = A + rows[:, None].to(tl.int64) * sa + ks[None, :]
    b_ptr = B + cols[None, :].to(tl.int64) * sb + ks[:, None]
    sa_ptr = SA + rows.to(tl.int64) * ssa
    sb_ptr = SB + (cols // BK).to(tl.int64) * ssb
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k0 in range(0, K, BK):   # one step a block of the checkpoint's (BK is its 128)
        mk = ks < K - k0
        a = tl.load(a_ptr, mask=mr[:, None] & mk[None, :], other=0.0)
        b = tl.load(b_ptr, mask=mk[:, None] & mc[None, :], other=0.0)
        s_a = tl.load(sa_ptr, mask=mr, other=0.0)
        s_b = tl.load(sb_ptr, mask=mc, other=0.0)
        acc += tl.dot(a, b) * s_a[:, None] * s_b[None, :]
        a_ptr += BK
        b_ptr += BK
        sa_ptr += 1
        sb_ptr += 1
    c_ptr = C + rows[:, None].to(tl.int64) * sc + cols[None, :]
    tl.store(c_ptr, acc.to(C.dtype.element_ty), mask=mr[:, None] & mc[None, :])


from . import gpu   # noqa: E402  (below the kernels: Triton keys a compiled kernel by the line it starts on)

TILE = (64, 128, 4, 3, 8)   # rows, columns, warps, stages, row blocks a group


class Blocks(NamedTuple):
    """A float8 weight [N, K] as its checkpoint stores it and its block scales [ceil(N / 128), ceil(K / 128)]."""

    q: torch.Tensor
    scales: torch.Tensor


def mm_blocks(x: torch.Tensor, q: torch.Tensor, scales: torch.Tensor, out_dtype: torch.dtype,
              out: torch.Tensor | None = None) -> torch.Tensor:
    """x [M, K] @ (q * block scales).T -> [M, N] in out_dtype, x scaled to float8 per 128 columns here."""
    xq, sx = quantize_groups(x if x.stride(-1) == 1 else x.contiguous())
    M, K = xq.shape
    N = q.shape[0]
    if out is None:
        out = torch.empty(M, N, device=x.device, dtype=out_dtype)
    if M:
        bm, bn, warps, stages, gm = TILE
        grid = (triton.cdiv(M, bm) * triton.cdiv(N, bn),)
        _block_kernel[grid](xq, sx, q, scales, out, M, N, K, xq.stride(0), sx.stride(0), q.stride(0),
                            scales.stride(0), out.stride(0), BM=bm, BN=bn, BK=GROUP, GM=gm, num_warps=warps,
                            num_stages=gpu.fit_stages(stages, x.device))
    return out


class Fp8BlockWeight:
    """A weight in float8 with one scale per 128 x 128 block, called as the matrix product `x @ w.T`. `tail` rows (the
    small gate projections of a merged Gated DeltaNet input projection) stay in the model's dtype and come last."""

    def __init__(self, q: torch.Tensor, scales: torch.Tensor, tail: torch.Tensor | None, out_dtype: torch.dtype):
        if tuple(scales.shape) != (-(-q.shape[0] // GROUP), -(-q.shape[1] // GROUP)):
            raise ValueError(f"block scales {tuple(scales.shape)} for a float8 weight {tuple(q.shape)}")
        self.q = q
        self.scales = scales.float().contiguous()
        self.tail = tail
        self.out_dtype = out_dtype
        self.shape = (q.shape[0] + (0 if tail is None else tail.shape[0]), q.shape[1])

    @staticmethod
    def joined(parts: list, tail: torch.Tensor | None, out_dtype: torch.dtype) -> "Fp8BlockWeight":
        """Projections that read the same input as one weight, their rows in order: each but the last a whole number
        of blocks."""
        for p in parts[:-1]:
            if p.q.shape[0] % GROUP:
                raise ValueError(f"a merged float8 projection of {p.q.shape[0]} rows ends inside a {GROUP}-row block")
        return Fp8BlockWeight(torch.cat([p.q for p in parts]), torch.cat([p.scales for p in parts]), tail, out_dtype)

    def _rows(self, start: int, stop: int) -> "Fp8BlockWeight":
        if self.tail is not None:
            raise ValueError("a weight with tail rows does not slice")
        n = self.q.shape[0]
        if start % GROUP or (stop % GROUP and stop != n):
            raise ValueError(f"rows {start}:{stop} of a block float8 weight cut a {GROUP}-row block")
        return Fp8BlockWeight(self.q[start:stop], self.scales[start // GROUP: -(-stop // GROUP)], None, self.out_dtype)

    def __getitem__(self, rows: slice) -> "Fp8BlockWeight":
        start, stop, step = rows.indices(self.q.shape[0])
        if step != 1:
            raise ValueError("a block float8 weight slices by contiguous rows")
        return self._rows(start, stop)

    def split(self, n: int) -> tuple["Fp8BlockWeight", "Fp8BlockWeight"]:
        """The first n output rows and the rest, sharing this weight's storage (no tail rows)."""
        return self._rows(0, n), self._rows(n, self.q.shape[0])

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        y = mm_blocks(x, self.q, self.scales, self.out_dtype)
        if self.tail is not None:
            y = torch.cat([y, mm(x, self.tail)], 1)
        return y

    def into(self, x: torch.Tensor, out: torch.Tensor) -> None:
        if self.tail is None and out.is_contiguous():
            mm_blocks(x, self.q, self.scales, self.out_dtype, out)
        else:
            out.copy_(self(x))


def dequantized(q: torch.Tensor, scales: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    """q * its block scales in `dtype` (a block float8 weight the decoder keeps in 16 bits)."""
    n, k = q.shape
    s = scales.float().repeat_interleave(GROUP, 0)[:n].repeat_interleave(GROUP, 1)[:, :k]
    return (q.float() * s).to(dtype)

# SPDX-License-Identifier: Apache-2.0
