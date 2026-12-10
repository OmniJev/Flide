"""Gated DeltaNet over a round of more slots than one launch of `_fwd_xo` holds (kernels/gdn.py `flat`; its grid has a
row per slot and head, and CUDA takes 65535 rows): the round runs in parts, and every output and final state has the
bits of the same slots run as two smaller rounds: 5000 branch slots after a prefix, with 16 and 48 value heads
(Qwen3.5 0.8B and 27B). Needs a GPU (the solve's autotuner times on one).

    PYTHONPATH=. python tests/test_gdn_many_slots.py
"""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from flide.kernels import gdn  # noqa: E402

fails = 0


def check(name, ok, detail=""):
    global fails
    fails += not ok
    print(f"{'PASS' if ok else 'FAIL'} {name}{'' if ok else f' ({detail})'}")


def stream(prefix, lens, H, HV, K, V, dev, seed):
    """Per-token inputs of a prefix slot and branch slots of `lens` tokens, all from the prefix's final state."""
    T = prefix + sum(lens)
    gen = torch.Generator().manual_seed(seed)
    rnd = lambda *s: torch.randn(*s, generator=gen)
    q = torch.nn.functional.normalize(rnd(1, T, H, K), dim=-1).to(dev, torch.bfloat16)
    k = torch.nn.functional.normalize(rnd(1, T, H, K), dim=-1).to(dev, torch.bfloat16)
    v = rnd(1, T, HV, V).to(dev, torch.bfloat16)
    a = rnd(1, T, HV).to(dev, torch.bfloat16)
    beta = torch.sigmoid(rnd(1, T, HV)).to(dev)
    return q, k, v, a, beta


def run(x, prefix, lens, A_log, dt_bias):
    q, k, v, a, beta = x
    cu = torch.tensor([0, prefix, *(prefix + torch.tensor(lens).cumsum(0)).tolist()], dtype=torch.int64)
    per = (cu.diff() + 63) // 64
    chunks = torch.stack([torch.repeat_interleave(torch.arange(len(per)), per),
                          torch.arange(int(per.sum())) - torch.repeat_interleave(per.cumsum(0) - per, per)], 1)
    dev = q.device
    h0 = torch.zeros(len(lens), dtype=torch.int32, device=dev)
    return gdn.flat(q, k, v, a, beta, A_log, dt_bias, cu.to(dev), chunks.to(dev), (1,), h0)


def case(prefix, n, H, HV, K, V, dev, seed=0):
    lens = [1 + (i * 7) % 5 for i in range(n)]
    x = stream(prefix, lens, H, HV, K, V, dev, seed)
    gen = torch.Generator().manual_seed(seed + 1)
    A_log = torch.rand(HV, generator=gen).to(dev)
    dt_bias = torch.randn(HV, generator=gen).to(dev)
    o, ht = run(x, prefix, lens, A_log, dt_bias)
    half = n // 2
    at = prefix + sum(lens[:half])
    pre = lambda t: t[:, :prefix]
    first = [t[:, :at] for t in x]
    second = [torch.cat([pre(t), t[:, at:]], 1) for t in x]
    o1, ht1 = run(first, prefix, lens[:half], A_log, dt_bias)
    o2, ht2 = run(second, prefix, lens[half:], A_log, dt_bias)
    whole = torch.cat([o1, o2[:, prefix:]], 1)
    parts = -(-n // (gdn.GRID_Y // HV // 16 * 16))
    check(f"{n} slots, {HV} value heads ({parts} parts): outputs as two rounds of {half} and {n - half}",
          torch.equal(o, whole), f"max gap {(o.float() - whole.float()).abs().max().item():.3e}")
    check(f"{n} slots, {HV} value heads: the prefix's final state", torch.equal(ht, ht1) and torch.equal(ht, ht2))


def main():
    if not torch.cuda.is_available():
        print("SKIP: no GPU")
        return 0
    for HV in (16, 48):
        case(100, 5000, 16, HV, 128, 128, torch.device("cuda"))
    print("ALL PASS" if fails == 0 else f"{fails} FAILED")
    return fails


if __name__ == "__main__":
    sys.exit(main())

# SPDX-License-Identifier: Apache-2.0
