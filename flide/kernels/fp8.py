"""8-bit floating point weights for the decoder's matrix products: the weight in float8 (e4m3) with one
scale per output row (amax / 448), the input scaled per token on the fly (one Triton kernel), the product from
torch._scaled_mm (cuBLAS FP8, row-wise scales) in the model's dtype. An all-zero token (padding) keeps a tiny scale
and stays zero. Needs compute capability 8.9 or newer (Ada, Hopper, Blackwell).
"""
from __future__ import annotations

import torch
import triton
import triton.language as tl

from .. import settings

FP8 = torch.float8_e4m3fn
FP8_MAX = 448.0


def supported(device) -> bool:
    return gpu.fp8(device)


def quantize_rows(w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """(N, K) weight -> (N, K) float8 and (N, 1) float32 scale with w ~ q * scale (the layout of row-scaled FP8
    checkpoints, which load to the same tensors)."""
    scale = w.float().abs().amax(dim=1, keepdim=True).clamp(min=1e-12) * (1.0 / FP8_MAX)
    return (w.float() / scale).clamp(-FP8_MAX, FP8_MAX).to(FP8), scale


@triton.jit
def _quantize_tokens(X, Q, S, K, sx, sq, BLOCK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    amax = tl.zeros([BLOCK], tl.float32)
    for k0 in range(0, K, BLOCK):
        cols = k0 + tl.arange(0, BLOCK)
        x = tl.load(X + row * sx + cols, mask=cols < K, other=0.0).to(tl.float32)
        amax = tl.maximum(amax, tl.abs(x))
    s = tl.maximum(tl.max(amax, 0), 1e-12) * (1.0 / 448.0)
    tl.store(S + row, s)
    for k0 in range(0, K, BLOCK):
        cols = k0 + tl.arange(0, BLOCK)
        x = tl.load(X + row * sx + cols, mask=cols < K, other=0.0).to(tl.float32)
        q = tl.minimum(tl.maximum(tl.math.div_rn(x, s), -448.0), 448.0)
        tl.store(Q + row * sq + cols, q.to(Q.dtype.element_ty), mask=cols < K)


@triton.jit
def _swiglu_quantize(GU, Q, S, N, sg, sq, BLOCK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK)
    m = cols < N
    a = tl.load(GU + row * sg + cols, mask=m, other=0.0).to(tl.float32)
    b = tl.load(GU + row * sg + N + cols, mask=m, other=0.0).to(tl.float32)
    x = (a / (1.0 + tl.exp(-a)) * b).to(GU.dtype.element_ty).to(tl.float32)
    s = tl.maximum(tl.max(tl.abs(x), 0), 1e-12) * (1.0 / 448.0)
    tl.store(S + row, s)
    q = tl.minimum(tl.maximum(tl.math.div_rn(x, s), -448.0), 448.0)
    tl.store(Q + row * sq + cols, q.to(Q.dtype.element_ty), mask=m)


from . import gpu   # below the kernels: Triton keys a compiled kernel by the line it starts on
from .pointwise import swiglu

FUSE_MAX = 4096   # the widest activation the fused SwiGLU and scaling holds in one block


def quantize_tokens(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """(M, K) activations (unit stride along K) -> float8 [M, K] and a [M, 1] float32 scale per token."""
    M, K = x.shape
    q = torch.empty(M, K, device=x.device, dtype=FP8)
    s = torch.empty(M, 1, device=x.device, dtype=torch.float32)
    if M:
        _quantize_tokens[(M,)](x, q, s, K, x.stride(0), q.stride(0), BLOCK=1024, num_warps=4)
    return q, s


def swiglu_quantize(gu: torch.Tensor, n: int) -> tuple[torch.Tensor, torch.Tensor]:
    """quantize_tokens(swiglu(gu, n)) in one pass over gu [M, 2n], n <= FUSE_MAX: the activation rounded to gu's dtype
    as swiglu writes it, then scaled per token, so the float8 rows and scales are the same bits."""
    M = gu.shape[0]
    q = torch.empty(M, n, device=gu.device, dtype=FP8)
    s = torch.empty(M, 1, device=gu.device, dtype=torch.float32)
    if M:
        b = max(16, triton.next_power_of_2(n))
        _swiglu_quantize[(M,)](gu, q, s, n, gu.stride(0), q.stride(0), BLOCK=b, num_warps=4 if b <= 1024 else 8)
    return q, s


def swiglu_mm(gu: torch.Tensor, n: int, w) -> torch.Tensor:
    """mm(swiglu(gu, n), w). For a float8 weight the activation is scaled to float8 as it is computed, so its 16-bit
    rows are never written."""
    if isinstance(w, Fp8Weight) and w.tail is None and n <= FUSE_MAX and gu.stride(-1) == 1:
        return w.scaled(*swiglu_quantize(gu, n))

    return mm(swiglu(gu, n), w)


class Fp8Weight:
    """A weight in float8 with per-row scales, called as the matrix product `x @ w.T`. `tail` rows (the small gate
    projections of a merged Gated DeltaNet input projection) stay in the model's dtype and come last."""

    def __init__(self, q: torch.Tensor, scale: torch.Tensor, tail: torch.Tensor | None, out_dtype: torch.dtype):
        self.q = q
        self.scale = scale.reshape(1, -1).contiguous()
        self.tail = tail
        self.out_dtype = out_dtype
        self.fast_accum = (settings.l4_fast_accum and q.is_cuda and
                           torch.cuda.get_device_name(q.device) == "NVIDIA L4")
        self.shape = (q.shape[0] + (0 if tail is None else tail.shape[0]), q.shape[1])

    @classmethod
    def from_weight(cls, w: torch.Tensor, tail_rows: int = 0) -> "Fp8Weight":
        n = w.shape[0] - tail_rows
        q, s = quantize_rows(w[:n])
        return cls(q, s, w[n:].clone() if tail_rows else None, w.dtype)

    def __getitem__(self, rows) -> "Fp8Weight":
        """A row slice (the q rows of a merged qkv projection, its kv rows): no tail rows may be involved."""
        if self.tail is not None:
            raise ValueError("a weight with tail rows does not slice")
        if isinstance(rows, slice):
            idx = torch.arange(self.q.shape[0], device=self.q.device)[rows]
        else:
            idx = rows
        return Fp8Weight(self.q[idx], self.scale[0, idx].reshape(1, -1).contiguous(), None, self.out_dtype)

    def split(self, n: int) -> tuple["Fp8Weight", "Fp8Weight"]:
        """The first n output rows and the rest, sharing this weight's storage (no tail rows)."""
        if self.tail is not None:
            raise ValueError("a weight with tail rows does not split")
        return (Fp8Weight(self.q[:n], self.scale[0, :n], None, self.out_dtype),
                Fp8Weight(self.q[n:], self.scale[0, n:], None, self.out_dtype))

    def scaled(self, xq: torch.Tensor, sx: torch.Tensor) -> torch.Tensor:
        """The product of rows already in float8 (xq, per-token scales sx) with the float8 rows of this weight."""
        if settings.batch_invariant:   # one summation order at any batch (kernels/fp8_invariant.py)
            from .fp8_invariant import mm_scaled

            return mm_scaled(xq, sx, self.q, self.scale, self.out_dtype)
        return torch._scaled_mm(xq, self.q.t(), scale_a=sx, scale_b=self.scale,
                                out_dtype=self.out_dtype, use_fast_accum=self.fast_accum)

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        if x.stride(-1) != 1:
            x = x.contiguous()
        y = self.scaled(*quantize_tokens(x))
        if self.tail is not None:
            y = torch.cat([y, mm(x, self.tail)], 1)
        return y


def mm(x: torch.Tensor, w) -> torch.Tensor:
    """x @ w.T for a plain weight, the FP8 product for an Fp8Weight."""
    if settings.batch_invariant and isinstance(w, torch.Tensor):
        from .invariant import mm as imm

        return imm(x, w)
    return x @ w.T if isinstance(w, torch.Tensor) else w(x)


def mm_into(x: torch.Tensor, w, out: torch.Tensor) -> None:
    """`mm` written into `out`."""
    if settings.batch_invariant and isinstance(w, torch.Tensor) and out.is_contiguous():
        from .invariant import mm as imm

        imm(x, w, out)
    elif isinstance(w, torch.Tensor):
        torch.mm(x, w.T, out=out)
    elif hasattr(w, "into"):
        w.into(x, out)
    else:
        out.copy_(w(x))

# SPDX-License-Identifier: Apache-2.0
