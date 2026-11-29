"""The fused SwiGLU and float8 scaling (kernels/fp8.py swiglu_quantize, swiglu_mm, the MoE down projection) gives
the same bits as SwiGLU written in 16 bits and then scaled. Needs a GPU with float8 products."""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from flide.kernels import fp8, moe  # noqa: E402
from flide.kernels import pointwise as pw  # noqa: E402


def same(a, b):
    return a.shape == b.shape and torch.equal(a.view(torch.uint8) if a.dtype == fp8.FP8 else a,
                                              b.view(torch.uint8) if b.dtype == fp8.FP8 else b)


def main():
    if not torch.cuda.is_available() or not fp8.supported("cuda"):
        print("SKIP: needs a GPU with float8 products")
        return
    torch.manual_seed(0)
    bad = 0
    cases = 0
    for dtype in (torch.bfloat16, torch.float16):
        for n in (1, 7, 64, 100, 512, 768, 1024, 1536, 2048, 3000, 4096):
            for m in (0, 1, 5, 64, 257):
                for wide in (0, 32):   # rows strided past 2n, as a slice of a wider buffer is
                    base = torch.randn(m, 2 * n + wide, device="cuda", dtype=dtype) * (8.0 if n % 2 else 1.0)
                    if m:
                        base[0] = 0.0   # an all-zero row (padding) keeps its tiny scale
                    gu = base[:, : 2 * n]
                    q0, s0 = fp8.quantize_tokens(pw.swiglu(gu, n))
                    q1, s1 = fp8.swiglu_quantize(gu, n)
                    cases += 1
                    if not (same(q0, q1) and same(s0, s1)):
                        bad += 1
                        print(f"FAIL swiglu_quantize {dtype} n={n} m={m} wide={wide}")
    for n, k in ((512, 256), (1024, 2048), (3072, 1024)):
        w = fp8.Fp8Weight.from_weight(torch.randn(k, n, device="cuda", dtype=torch.bfloat16) / n ** 0.5)
        gu = torch.randn(33, 2 * n, device="cuda", dtype=torch.bfloat16)
        cases += 1
        if not same(fp8.mm(pw.swiglu(gu, n), w), fp8.swiglu_mm(gu, n, w)):
            bad += 1
            print(f"FAIL swiglu_mm n={n} k={k}")
    E, H, I, T, K = 8, 256, 512, 40, 2
    x = torch.randn(T, H, device="cuda", dtype=torch.bfloat16)
    wq, ws = moe.quantize_experts(torch.randn(E, 2 * I, H, device="cuda", dtype=torch.bfloat16) / H ** 0.5)
    dq, ds = moe.quantize_experts(torch.randn(E, H, I, device="cuda", dtype=torch.bfloat16) / I ** 0.5)
    w = {"experts": wq, "experts_scale": ws, "experts_down": dq, "experts_down_scale": ds, "inter": I}
    top, ids = torch.rand(T, K, device="cuda", dtype=torch.bfloat16), torch.randint(0, E, (T, K), device="cuda")
    fused = moe.experts(x, w, top, ids, pw.swiglu)
    plain = moe.experts(x, w, top, ids, lambda gu, n: pw.swiglu(gu, n).clone())   # not pw.swiglu: the unfused path
    cases += 1
    if not same(fused, plain):
        bad += 1
        print("FAIL moe experts")
    print(f"{cases} cases, {bad} differ -> {'ALL PASS' if not bad else 'FAIL'}")
    if bad:
        sys.exit(1)


if __name__ == "__main__":
    main()

# SPDX-License-Identifier: Apache-2.0
