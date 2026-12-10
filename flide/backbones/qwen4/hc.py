"""Qwen4's hyper-connection steps on the GPU as one kernel each (Triton): the four streams' RMS norm, the silu of the
down projection, the input mix (sigmoid of the up projection times the normed streams, averaged over the streams) and
the injection of a block's output into every stream with its weight; also the PLE layer's dilated convolution with its
silu and residual. Each rounds where transformers' Qwen4MoeTextGatedResidual rounds: to bfloat16 after the norm, after
each sigmoid and after each product, the mean over the streams accumulated in float32; the exponential and the divisions
are the exact ones torch uses. Every launch turns Triton's floating-point fusion off: with it, h + round(d * w) became
one fused multiply-add that skips the product's rounding (one bfloat16 step on 9.5% of the injection's elements,
diag_qwen4_inject2.py). Only the norms' sums run in another order than torch's."""
from __future__ import annotations

import os

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice


if os.environ.get("TRITON_INTERPRET") == "1":   # the interpreter (CPU tests) has no libdevice exp
    @triton.jit
    def _sigmoid(x):
        return 1.0 / (1.0 + tl.exp(-x))

    @triton.jit
    def _silu(x):
        return x / (1.0 + tl.exp(-x))
else:
    @triton.jit
    def _sigmoid(x):   # torch's: 1 / (1 + expf(-x)), both exact
        return tl.math.div_rn(1.0, 1.0 + libdevice.exp(-x))

    @triton.jit
    def _silu(x):   # torch's: x / (1 + expf(-x))
        return tl.math.div_rn(x, 1.0 + libdevice.exp(-x))


@triton.jit
def _silu_kernel(Y, A, sy, inv_n, R, BLOCK: tl.constexpr):
    t = tl.program_id(0).to(tl.int64)   # torch's y / n (times the reciprocal) then silu, each rounded
    offs = tl.arange(0, BLOCK)
    m = offs < R
    x = (tl.load(Y + t * sy + offs, mask=m, other=0.0).to(tl.float32) * inv_n).to(A.dtype.element_ty).to(tl.float32)
    tl.store(A + t * R + offs, _silu(x).to(A.dtype.element_ty), mask=m)


@triton.jit
def _norm_kernel(H, W, O, eps, N: tl.constexpr, HID: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)   # one stream of one token: HID channels
    offs = tl.arange(0, BLOCK)
    m = offs < HID
    x = tl.load(H + row.to(tl.int64) * HID + offs, mask=m, other=0.0).to(tl.float32)
    var = tl.sum(x * x, axis=0) / HID
    y = x * tl.math.rsqrt(var + eps)
    w = 1.0 + tl.load(W + (row % N) * HID + offs, mask=m, other=0.0).to(tl.float32)
    tl.store(O + row.to(tl.int64) * HID + offs, (y * w).to(O.dtype.element_ty), mask=m)


@triton.jit
def _mix_kernel(U, HN, X, N: tl.constexpr, HID: tl.constexpr, BLOCK: tl.constexpr):
    t = tl.program_id(0).to(tl.int64)
    offs = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    m = offs < HID
    acc = tl.zeros([BLOCK], dtype=tl.float32)
    for s in tl.static_range(N):
        u = tl.load(U + t * N * HID + s * HID + offs, mask=m, other=0.0).to(tl.float32)
        a = _sigmoid(u).to(X.dtype.element_ty).to(tl.float32)
        h = tl.load(HN + t * N * HID + s * HID + offs, mask=m, other=0.0).to(tl.float32)
        acc += (a * h).to(X.dtype.element_ty).to(tl.float32)
    tl.store(X + t * HID + offs, (acc * (1.0 / N)).to(X.dtype.element_ty), mask=m)


@triton.jit
def _inject_kernel(H, D, G, O, sg, N: tl.constexpr, HID: tl.constexpr, BLOCK: tl.constexpr):
    t = tl.program_id(0).to(tl.int64)
    offs = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    m = offs < HID
    d = tl.load(D + t * HID + offs, mask=m, other=0.0).to(tl.float32)
    for s in tl.static_range(N):
        g = tl.load(G + t * sg + s).to(tl.float32)
        w = tl.math.div_rn(g, N * 1.0).to(O.dtype.element_ty).to(tl.float32)
        w = (2.0 * _sigmoid(w).to(O.dtype.element_ty).to(tl.float32)).to(O.dtype.element_ty).to(tl.float32)
        p = (d * w).to(O.dtype.element_ty).to(tl.float32)
        h = tl.load(H + t * N * HID + s * HID + offs, mask=m, other=0.0).to(tl.float32)
        tl.store(O + t * N * HID + s * HID + offs, (h + p).to(O.dtype.element_ty), mask=m)


def hc_silu(y: torch.Tensor, r: int, n: int) -> torch.Tensor:
    """[T, r]: silu(y[:, :r] / n) as torch computes it on y's dtype (y [T, >= r] with unit column stride), one
    kernel."""
    T = y.shape[0]
    out = torch.empty(T, r, dtype=y.dtype, device=y.device)
    if T:
        _silu_kernel[(T,)](y, out, y.stride(0), 1.0 / n, r, BLOCK=triton.next_power_of_2(r), num_warps=2,
                           enable_fp_fusion=False)
    return out


def hc_norm(H: torch.Tensor, weight: torch.Tensor, n: int, eps: float) -> torch.Tensor:
    """[T, n * hid]: each stream's RMS norm, weight 1 + w, in H's dtype."""
    T, C = H.shape
    hid = C // n
    out = torch.empty_like(H)
    if T:
        _norm_kernel[(T * n,)](H, weight, out, eps, N=n, HID=hid, BLOCK=triton.next_power_of_2(hid), num_warps=8,
                                    enable_fp_fusion=False)
    return out


def hc_mix(U: torch.Tensor, Hn: torch.Tensor, n: int) -> torch.Tensor:
    """[T, hid]: the mean over the streams of sigmoid(U) times the normed streams Hn (both [T, n * hid])."""
    T, C = Hn.shape
    hid = C // n
    out = torch.empty(T, hid, dtype=Hn.dtype, device=Hn.device)
    if T:
        _mix_kernel[(T, triton.cdiv(hid, 1024))](U, Hn, out, N=n, HID=hid, BLOCK=1024, num_warps=4,
                                                 enable_fp_fusion=False)
    return out


def hc_inject(H: torch.Tensor, d: torch.Tensor, g: torch.Tensor) -> torch.Tensor:
    """H [T, n * hid] with d [T, hid] added into stream s at weight 2 sigmoid(g[:, s] / n) (g [T, n], the inject
    projection's output, unit column stride)."""
    T, C = H.shape
    n = g.shape[1]
    hid = C // n
    out = torch.empty_like(H)
    if T:
        _inject_kernel[(T, triton.cdiv(hid, 1024))](H, d, g, out, g.stride(0), N=n, HID=hid, BLOCK=1024, num_warps=4,
                                                    enable_fp_fusion=False)
    return out


@triton.jit(do_not_specialize=["T"])   # the rows follow the round
def _gdn_out_kernel(O, Z, W, OUT, T, DV, so_t, so_h, sz_t, sout_t, eps, BT: tl.constexpr, BLOCK: tl.constexpr):
    t = tl.program_id(0).to(tl.int64) * BT + tl.arange(0, BT)
    h = tl.program_id(1)
    cols = tl.arange(0, BLOCK)
    mc = cols < DV
    m = (t < T)[:, None] & mc[None, :]
    o = tl.load(O + t[:, None] * so_t + h * so_h + cols[None, :], mask=m, other=0.0).to(tl.float32)
    inv = tl.math.rsqrt(tl.sum(o * o, 1) / DV + eps)
    y = (o * inv[:, None]).to(OUT.dtype.element_ty).to(tl.float32)
    w = tl.load(W + cols, mask=mc, other=0.0).to(tl.float32)
    y = (w[None, :] * y).to(OUT.dtype.element_ty).to(tl.float32)
    z = tl.load(Z + t[:, None] * sz_t + h * DV + cols[None, :], mask=m, other=0.0).to(tl.float32)
    tl.store(OUT + t[:, None] * sout_t + h * DV + cols[None, :], (y * _sigmoid(z)).to(OUT.dtype.element_ty), mask=m)


def gdn_out_sigmoid(o: torch.Tensor, z: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
    """Gated DeltaNet's output o [T, heads, dv] RMS-normed over dv (rounded), times the weight (rounded), times the
    float32 sigmoid of the gate z [T, heads * dv] (row-strided), as decoder.Qwen4._gdn_out's torch steps: [T, heads * dv]."""
    T, H, DV = o.shape
    out = torch.empty(T, H * DV, device=o.device, dtype=o.dtype)
    if T:
        BT = max(1, 2048 // triton.next_power_of_2(DV))
        _gdn_out_kernel[(triton.cdiv(T, BT), H)](o, z, w, out, T, DV, o.stride(0), o.stride(1), z.stride(0),
                                                 out.stride(0), eps, BT=BT, BLOCK=triton.next_power_of_2(DV),
                                                 num_warps=4, enable_fp_fusion=False)
    return out


@triton.jit
def _ple_conv_kernel(GVN, GV, W, ROWS, OUT, C, KW: tl.constexpr, BLOCK: tl.constexpr):
    t = tl.program_id(0).to(tl.int64)   # torch's float32 sum over the taps in order, each product rounded first
    c = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    m = c < C
    acc = tl.zeros([BLOCK], tl.float32)
    for k in tl.static_range(KW):
        r = tl.load(ROWS + t * KW + k).to(tl.int64)
        x = tl.load(GVN + tl.maximum(r, 0) * C + c, mask=m & (c * 0 + r >= 0), other=0.0).to(tl.float32)
        acc += x * tl.load(W + c * KW + k, mask=m, other=0.0)
    s = _silu(acc.to(OUT.dtype.element_ty).to(tl.float32)).to(OUT.dtype.element_ty).to(tl.float32)
    tl.store(OUT + t * C + c, (tl.load(GV + t * C + c, mask=m, other=0.0).to(tl.float32) + s).to(OUT.dtype.element_ty),
             mask=m)


def ple_conv(gvn: torch.Tensor, gv: torch.Tensor, w: torch.Tensor, rows: torch.Tensor) -> torch.Tensor:
    """The PLE layer's output gv + silu(conv) [T, C]: conv the dilated depthwise convolution of gvn [T, C] over the
    rows [T, taps] (oldest first, -1 none) with the float32 weight w [C, taps], summed in float32 and rounded once, as
    ops.ple's torch steps."""
    T, C = gvn.shape
    out = torch.empty_like(gv)
    if T:
        _ple_conv_kernel[(T, triton.cdiv(C, 1024))](gvn.contiguous(), gv.contiguous(), w.contiguous(),
                                                     rows.contiguous(), out, C, KW=w.shape[1], BLOCK=1024,
                                                     num_warps=4, enable_fp_fusion=False)
    return out


@triton.jit
def _inject_norm_kernel(H, D, G, W, O, ON, sg, eps, N: tl.constexpr, HID: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)   # one stream of one token: _inject_kernel's sum, then _norm_kernel's norm of it
    t = (row // N).to(tl.int64)
    s = row % N
    offs = tl.arange(0, BLOCK)
    m = offs < HID
    d = tl.load(D + t * HID + offs, mask=m, other=0.0).to(tl.float32)
    g = tl.load(G + t * sg + s).to(tl.float32)
    w = tl.math.div_rn(g, N * 1.0).to(O.dtype.element_ty).to(tl.float32)
    w = (2.0 * _sigmoid(w).to(O.dtype.element_ty).to(tl.float32)).to(O.dtype.element_ty).to(tl.float32)
    p = (d * w).to(O.dtype.element_ty).to(tl.float32)
    h = tl.load(H + row.to(tl.int64) * HID + offs, mask=m, other=0.0).to(tl.float32)
    x = (h + p).to(O.dtype.element_ty)
    tl.store(O + row.to(tl.int64) * HID + offs, x, mask=m)
    x = x.to(tl.float32)
    var = tl.sum(x * x, axis=0) / HID
    y = x * tl.math.rsqrt(var + eps)
    wn = 1.0 + tl.load(W + s * HID + offs, mask=m, other=0.0).to(tl.float32)
    tl.store(ON + row.to(tl.int64) * HID + offs, (y * wn).to(ON.dtype.element_ty), mask=m)


def hc_inject_norm(H: torch.Tensor, d: torch.Tensor, g: torch.Tensor, weight: torch.Tensor, eps: float):
    """hc_inject, then hc_norm of its output with the next gated residual's norm weight [n * hid], in one kernel that
    reads the streams once: (the streams, their norm), both [T, n * hid] with the two kernels' bits."""
    T, C = H.shape
    n = g.shape[1]
    hid = C // n
    out, normed = torch.empty_like(H), torch.empty_like(H)
    if T:
        _inject_norm_kernel[(T * n,)](H, d, g, weight, out, normed, g.stride(0), eps, N=n, HID=hid,
                                      BLOCK=triton.next_power_of_2(hid), num_warps=8, enable_fp_fusion=False)
    return out, normed

# SPDX-License-Identifier: Apache-2.0
