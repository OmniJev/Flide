"""attention_sm90 on Hopper (H100, H200): answers as close to float32 as the Triton kernel's on a state seen whole with
questions that see it and themselves, and the same bits for a question wherever its keys sit (one stream, or the state
as a source of its own), with another request in front, and with a factor of 1 on every query.

    python tests/test_attention_sm90.py
"""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from flide.kernels import attention as ak, gpu

H, HK, D = 16, 4, 128


def stream(jobs, dev):
    """(lo1, hi1, lo2, hi2) per row of jobs [(state length, [question lengths])] laid end to end."""
    cols, at = [[], [], [], []], 0
    for P, qs in jobs:
        p0 = at
        for c, x in zip(cols, (p0, p0 + P, 0, 0)):
            c += [x] * P
        at += P
        for b in qs:
            for c, x in zip(cols, (p0, p0 + P, at, at + b)):
                c += [x] * b
            at += b
    return at, tuple(torch.tensor(c, dtype=torch.int32, device=dev) for c in cols)


def run(q, k1, v1, k2, v2, r, cfg, q_scale=None):
    R = ak.block_ranges(*r, cfg["BLOCK_M"], cfg["BLOCK_N"], exact=True, groups=8)
    meta = tuple(torch.zeros(q.shape[0], dtype=torch.int32, device=q.device) for _ in range(3))
    kmeta = tuple(torch.zeros(k1.shape[0], dtype=torch.int32, device=q.device) for _ in range(3))
    k2meta = tuple(torch.zeros(k2.shape[0], dtype=torch.int32, device=q.device) for _ in range(3))
    return ak.attention(q, k1, v1, k2, v2, meta, kmeta, k2meta, R, D ** -0.5, cfg=cfg, qranges=torch.stack(r),
                        q_scale=q_scale)


def main():
    dev = torch.device("cuda:0")
    torch.manual_seed(0)
    cfg = ak.hopper_config(dev, torch.bfloat16, D)
    triton_cfg = ak.config(dev, torch.bfloat16, D)
    fails = 0
    P, qs = 1500, [40, 7, 130]
    T, r = stream([(P, qs)], dev)
    wide = torch.randn(T, (H + 2 * HK) * D, device=dev, dtype=torch.bfloat16)   # rows of a fused projection
    q = wide[:, :H * D].view(T, H, D)
    k = wide[:, H * D:(H + HK) * D].view(T, HK, D)
    v = wide[:, (H + HK) * D:].view(T, HK, D)
    got = run(q, k, v, k, v, r, cfg)

    j = torch.arange(T, device=dev)[None, :]
    lo1, hi1, lo2, hi2 = (x[:, None] for x in r)
    mask = ((j >= lo1) & (j < hi1)) | ((j >= lo2) & (j < hi2))
    s = torch.einsum("thd,shd->hts", q.float(), k.float().repeat_interleave(H // HK, 1)) * D ** -0.5
    ref = torch.einsum("hts,shd->thd", torch.softmax(s.masked_fill(~mask, float("-inf")), -1),
                       v.float().repeat_interleave(H // HK, 1))
    top = ref.abs().max()
    e90 = float((got.float() - ref).abs().max() / top)
    etr = float((run(q, k, v, k, v, r, triton_cfg).float() - ref).abs().max() / top)
    ok = e90 <= 2 * etr + 1e-3
    fails += not ok
    print(f"{'PASS' if ok else 'FAIL'} against float32: error / max |out| {e90:.2e}, Triton kernel {etr:.2e}")

    rows = torch.arange(P, T, device=dev)
    lo1, hi1, lo2, hi2 = (x[rows] for x in r)
    split = run(q[rows].contiguous(), k[:P].contiguous(), v[:P].contiguous(), k, v, (lo1 - lo1, hi1 - lo1, lo2, hi2),
                cfg)
    T2, r2 = stream([(300, [9]), (P, qs)], dev)
    wide2 = torch.randn(T2, wide.shape[1], device=dev, dtype=torch.bfloat16)
    wide2[T2 - T:] = wide
    q2, k2, v2 = (wide2[:, :H * D].view(T2, H, D), wide2[:, H * D:(H + HK) * D].view(T2, HK, D),
                  wide2[:, (H + HK) * D:].view(T2, HK, D))
    checks = {"the state as a source of its own": (split, got[rows]),
              "another request in front": (run(q2, k2, v2, k2, v2, r2, cfg)[T2 - T:], got),
              "a factor of 1 on every query": (run(q, k, v, k, v, r, cfg, torch.ones(T, device=dev,
                                                                                     dtype=torch.bfloat16)), got)}
    for name, (a, b) in checks.items():
        same = torch.equal(a, b)
        fails += not same
        print(f"{'PASS' if same else 'FAIL'} {name}: {'same bits' if same else 'differ'}")
    print("ALL PASS" if not fails else f"{fails} FAILED")
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    if not torch.cuda.is_available() or not gpu.sm90():
        print("SKIP: needs a Hopper GPU")
        raise SystemExit(0)
    main()

# SPDX-License-Identifier: Apache-2.0
