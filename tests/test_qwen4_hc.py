"""Qwen4's hyper-connection kernels and its Gated DeltaNet output norm with a sigmoid gate (backbones/qwen4/hc.py)
against the torch steps they replace (ops.py with fused=False, decoder.Qwen4._gdn_out). Without a GPU, in Triton's
interpreter and in float32 (the interpreter does not round to bfloat16 as the GPU does): the indexing and the formulas.
With one, in bfloat16 on the GPU: the mix, the injection and the PLE convolution bit for bit, the norms within one
bfloat16 step on a few elements (their sums run in another order), and a layer's two gated residuals with their
injections end to end (their down and injection projections stacked as the loader leaves them).

    CUDA_VISIBLE_DEVICES= PYTHONPATH=. python tests/test_qwen4_hc.py      (interpreter)
    PYTHONPATH=. python tests/test_qwen4_hc.py                            (GPU)
"""
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import torch

if not torch.cuda.is_available():
    os.environ.setdefault("TRITON_INTERPRET", "1")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from flide.backbones.qwen4 import ops  # noqa: E402
from flide.backbones.qwen4.hc import (gdn_out_sigmoid, hc_inject, hc_inject_norm, hc_mix, hc_norm,  # noqa: E402
                                           hc_silu, ple_conv)

fails = 0


def check(name, ok, detail=""):
    global fails
    fails += not ok
    print(f"{'PASS' if ok else 'FAIL'} {name}{'' if ok else f' ({detail})'}")


def module(n, hid, low, dt, dev, combine=True):
    lin = lambda a, b: SimpleNamespace(weight=(torch.randn(b, a) / a ** 0.5).to(dev, dt))
    return SimpleNamespace(hc_count=n, hidden_size=hid,
                           hc_norm=SimpleNamespace(weight=(0.1 * torch.randn(n * hid)).to(dev, dt), eps=1e-6),
                           input_mix_weight_down=lin(n * hid, low), input_mix_weight_up=lin(low, n * hid),
                           block_inject_weight=lin(n * hid, n) if combine else None)


def main():
    torch.manual_seed(0)
    gpu = torch.cuda.is_available()
    dev, dt = ("cuda", torch.bfloat16) if gpu else ("cpu", torch.float32)
    T, n, hid, low = (300, 4, 2048, 256) if gpu else (37, 4, 96, 16)
    where = "GPU, bfloat16" if gpu else "interpreter, float32"
    mod = module(n, hid, low, dt, dev)
    H = (torch.randn(T, n * hid) * torch.linspace(0.1, 30, T)[:, None]).to(dev, dt)
    eps = ops.norm_eps(mod.hc_norm)
    Hf = H.float().view(T, n, hid)
    want = ((Hf * torch.rsqrt(Hf.pow(2).mean(-1, keepdim=True) + eps)).view(T, n * hid)
            * (1.0 + mod.hc_norm.weight.float())).to(dt)
    Hn = hc_norm(H, mod.hc_norm.weight, n, eps)
    rel = ((Hn.float() - want.float()).abs() / want.float().abs().clamp_min(1e-30)).max().item()
    if gpu:
        check(f"norm within one bfloat16 step of torch's ({where})", rel <= 2 ** -7, f"relative {rel:.2e}")
        frac = (Hn != want).float().mean().item()
        check(f"norm bit for bit on all but a few elements ({where})", frac < 0.005, f"{frac:.2%} differ")
    else:
        check(f"norm ({where})", rel < 1e-5, f"relative {rel:.2e}")
    u = (torch.randn(T, n * hid) * 4).to(dev, dt)
    want = (torch.sigmoid(u).view(T, n, hid) * Hn.view(T, n, hid)).mean(dim=-2)
    got = hc_mix(u, Hn, n)
    if gpu:
        check(f"mix bit for bit ({where})", torch.equal(got, want), f"{int((got != want).sum())} of {got.numel()} differ")
    else:
        check(f"mix ({where})", torch.allclose(got, want, rtol=1e-5, atol=1e-6), f"{(got - want).abs().max():.2e}")
    y = (torch.randn(T, low + 16) * 6).to(dev, dt)   # the stacked product's output: down columns, then the injection's
    want = torch.nn.functional.silu(y[:, :low] / n)
    got = hc_silu(y, low, n)
    if gpu:
        check(f"silu of the down projection bit for bit ({where})", torch.equal(got, want),
              f"{int((got != want).sum())} of {got.numel()} differ")
    else:
        check(f"silu of the down projection ({where})", torch.allclose(got, want, rtol=1e-5, atol=1e-6),
              f"{(got - want).abs().max():.2e}")
    d = torch.randn(T, hid).to(dev, dt)
    g = (torch.randn(T, n) * 3).to(dev, dt)
    want = ops.inject(H, d, g, fused=False)
    for gname, gg in (("", g), (", strided weights", torch.cat([y[:, :low], g], 1)[:, low:])):
        got = hc_inject(H, d, gg)
        if gpu:
            check(f"inject bit for bit ({where}{gname})", torch.equal(got, want),
                  f"{int((got != want).sum())} of {got.numel()} differ")
        else:
            check(f"inject ({where}{gname})", torch.allclose(got, want, rtol=1e-5, atol=1e-5),
                  f"{(got - want).abs().max():.2e}")
    nxt = module(n, hid, low, dt, dev).hc_norm   # the injection with the next gated residual's norm in one kernel
    for gname, gg in (("", g), (", strided weights", torch.cat([y[:, :low], g], 1)[:, low:])):
        got, got_n = hc_inject_norm(H, d, gg, nxt.weight, eps)
        if gpu:
            apart = hc_inject(H, d, gg)
            want_n = hc_norm(apart, nxt.weight, n, eps)
            same = torch.equal(got, apart) and torch.equal(got_n, want_n)
            check(f"inject with the next norm bit for bit as the two kernels ({where}{gname})", same,
                  f"{int((got != apart).sum())} and {int((got_n != want_n).sum())} differ")
        else:
            want, want_n = ops.inject(H, d, gg, fused=False, norm=nxt)
            check(f"inject with the next norm ({where}{gname})", torch.allclose(got, want, rtol=1e-5, atol=1e-5)
                  and torch.allclose(got_n, want_n, rtol=1e-5, atol=1e-5),
                  f"{(got - want).abs().max():.2e}, {(got_n - want_n).abs().max():.2e}")
    C, taps = n * hid, 4   # the PLE layer's dilated convolution, silu and residual (ops.ple's torch steps)
    gvn, gv = torch.randn(T, C).to(dev, dt), torch.randn(T, C).to(dev, dt)
    wc = (torch.randn(C, taps) * 0.3).to(dev)
    rows = torch.stack([torch.arange(T) - s for s in (6, 4, 2, 0)], 1).clamp(min=-1).to(dev)
    acc = torch.zeros(T, C, dtype=torch.float32, device=dev)
    for k in range(taps):
        r = rows[:, k]
        acc += torch.where((r >= 0)[:, None], gvn.index_select(0, r.clamp(min=0)).float(), 0.0) * wc[:, k]
    want = gv + torch.nn.functional.silu(acc.to(dt))
    got = ple_conv(gvn, gv, wc, rows)
    if gpu:
        check(f"PLE convolution bit for bit ({where})", torch.equal(got, want),
              f"{int((got != want).sum())} of {got.numel()} differ")
    else:
        check(f"PLE convolution ({where})", torch.allclose(got, want, rtol=1e-5, atol=1e-5),
              f"{(got - want).abs().max():.2e}")
    nv, dv = 8, 128   # Gated DeltaNet's output norm with a sigmoid gate (Qwen4._gdn_out's torch steps)
    o = torch.randn(T, nv, dv).to(dev, dt)
    zz = torch.randn(T, 2 * nv * dv).to(dev, dt)[:, : nv * dv]   # row-strided, as the projection's slice
    w = (1 + 0.1 * torch.randn(dv)).to(dev, dt)
    of = o.float()
    want = (w * (of * torch.rsqrt(of.pow(2).mean(-1, keepdim=True) + eps)).to(dt))
    want = (want.float() * torch.sigmoid(zz.reshape(T, nv, dv).float())).to(dt).view(T, nv * dv)
    got = gdn_out_sigmoid(o, zz, w, eps)
    if gpu:
        frac = (got != want).float().mean().item()
        rel = ((got.float() - want.float()).abs() / want.float().abs().clamp_min(1e-30)).max().item()
        check(f"Gated DeltaNet output bit for bit on all but a few elements ({where})", frac < 0.005 and rel <= 2 ** -6,
              f"{frac:.2%} differ, relative {rel:.2e}")
    else:
        check(f"Gated DeltaNet output ({where})", torch.allclose(got, want, rtol=1e-5, atol=1e-6),
              f"{(got - want).abs().max():.2e}")
    if gpu:   # a layer's two gated residuals with their injections, fused against torch's steps
        H2, ref = H, H
        for k in range(2):
            m = module(n, hid, low, dt, dev)
            ops.stack_projections([m])   # as the loader leaves them: the down and injection projections in one product
            if getattr(m, "flide_stacked", None) is None:
                check("gated residual projections stacked", False)
            x, H2, gg = ops.gated_residual(m, H2, fused=True)
            xr, ref, gr = ops.gated_residual(m, ref, fused=False)
            blk = torch.randn(T, hid, device=dev).to(dt)
            H2 = ops.inject(H2, blk, gg, fused=True)
            ref = ops.inject(ref, blk, gr, fused=False)
        mx = module(n, hid, low, dt, dev, combine=False)
        a, b = ops.gated_residual(mx, H2, fused=True), ops.gated_residual(mx, ref, fused=False)
        gap = ((a.float() - b.float()).norm() / b.float().norm()).item()
        check(f"two gated residuals, injections and the mixer, relative gap {gap:.1e} (<= 4e-3)", gap <= 4e-3)
    print("ALL PASS" if fails == 0 else f"{fails} FAILED")
    return fails


if __name__ == "__main__":
    sys.exit(main())

# SPDX-License-Identifier: Apache-2.0
