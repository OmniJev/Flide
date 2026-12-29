"""Gated DeltaNet's split path where a card's rule takes it (kernels/gdn.py `flat`, `split_rule`): which graph lengths
split on Turing (Tesla T4) and on sm_86 (A40), on the CPU; then, on any GPU, every output and final state of the fused
recurrence, of the split path, and of the split path as Turing and sm_86 run it, bit for bit, over rounds of one long
request, a prefix with questions, two prefixes, a tree of two levels, a resumed state and a chunk list padded with an
empty slot, and over rounds laid out as the flat graphs lay them out (benchmarks/gdn_split.py), at 16, 32 and 48 value
heads (Qwen3.5 0.8B, 4B and 9B, 27B). On another card those choices are made by hand.

    PYTHONPATH=. python tests/test_gdn_split.py
"""
import os
import sys
from pathlib import Path

os.environ.setdefault("FLIDE_GDN", "triton")   # the fused recurrence in Triton alone, as on Turing

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from benchmarks.gdn_split import MODES, graph_round, results, rounds, run  # noqa: E402
from flide.kernels import gdn, gpu  # noqa: E402

fails = 0


def check(name, ok, detail=""):
    global fails
    fails += not ok
    print(f"{'PASS' if ok else 'FAIL'} {name}{'' if ok else f' ({detail})'}")


def card(kind):
    """Make gpu answer as a Turing part, an sm_86 part or neither; returns what to put back."""
    old = gpu.sm75, gpu.sm86
    gpu.sm75, gpu.sm86 = (lambda device=None: kind == "sm75"), (lambda device=None: kind == "sm86")
    return old


def rule():
    """Which graphs split: on Turing from TURING_SPLIT_T tokens, on sm_86 from SM86_SPLIT_T's tokens for the round's
    value heads, on both while the chunk states fit (a graph's chunk list: flat_dims); elsewhere never."""
    def split(T, n=None, HV=16, size=2):
        return gdn.split_rule(None, T, T // 32 + 16 if n is None else n, HV, 128, 128, size)

    memory = 16 * 2 ** 30
    most = memory // gdn.SPLIT_SHARE // (32 * 128 * 128 * 2)   # chunk-list entries at 32 value heads
    old, gpu_memory = card("sm75"), gpu.memory
    gpu.memory = lambda device=None: memory
    try:
        t = gdn.TURING_SPLIT_T
        check("Turing: a graph of the threshold's length splits, at TURING_O", split(t) == (True, gdn.TURING_O))
        check("Turing: one token shorter does not", not split(t - 1)[0])
        check("Turing: chunk states up to the card's memory over SPLIT_SHARE split", split(t, n=most, HV=32)[0])
        check("Turing: past it they do not", not split(t, n=most + 1, HV=32)[0])
        check("Turing: float32 values count four bytes", not split(t, n=most // 2 + 1, HV=32, size=4)[0])
        card("sm86")
        for heads, t in gdn.SM86_SPLIT_T:
            check(f"sm_86: {heads} value heads split from {t} tokens, at the card's own configuration",
                  split(t, HV=heads) == (True, None) and not split(t - 1, HV=heads)[0])
        first, last = gdn.SM86_SPLIT_T[0][1], gdn.SM86_SPLIT_T[-1][1]
        check("sm_86: more value heads than any entry's take the first entry's length",
              split(first, HV=64)[0] and not split(first - 1, HV=64)[0])
        check("sm_86: fewer take the last entry's", split(last, HV=8)[0] and not split(last - 1, HV=8)[0])
        check("sm_86: past the memory share they do not", not split(16384, n=most + 1, HV=32)[0])
        gpu.memory = lambda device=None: 2 * memory
        check("sm_86: on a card with twice the memory they do", split(16384, n=most + 1, HV=32)[0])
        card("other")
        check("another card never splits by rule", split(16384) == (False, None))
    finally:
        (gpu.sm75, gpu.sm86), gpu.memory = old, gpu_memory


def build(lens, levels, h0, H, HV, dtype, dev, seed, pad=0, resume=False, K=128, V=128):
    """flat's arguments for slots of `lens` tokens (level by level, then the branch slots); `pad` chunks of an empty
    slot at the end of the chunk list, as a graph's padded round has them."""
    if pad:
        lens, h0 = [*lens, 0], [*h0, 0]
    gen = torch.Generator().manual_seed(seed)
    T = sum(lens)
    rnd = lambda *s: torch.randn(*s, generator=gen)
    q = torch.nn.functional.normalize(rnd(1, T, H, K), dim=-1).to(dev, dtype)
    k = torch.nn.functional.normalize(rnd(1, T, H, K), dim=-1).to(dev, dtype)
    v = rnd(1, T, HV, V).to(dev, dtype)
    a = rnd(1, T, HV).to(dev, dtype)
    beta = torch.sigmoid(rnd(1, T, HV)).to(dev)
    A_log = torch.rand(HV, generator=gen).to(dev)
    dt_bias = torch.randn(HV, generator=gen).to(dev)
    cu = torch.tensor([0, *torch.tensor(lens).cumsum(0).tolist()], dtype=torch.int64)
    per = [(n + 63) // 64 for n in lens]
    rows = [(s, j) for s, n in enumerate(per) for j in range(n)] + [(len(lens) - 1, j) for j in range(pad)]
    chunks = torch.tensor(rows, dtype=torch.int64)
    kw = {}
    if resume:
        kw = {"resume": rnd(2, HV, K, V).to(dev), "resume_idx": torch.tensor([1] * levels[0], dtype=torch.int32, device=dev)}
    return ((q, k, v, a, beta, A_log, dt_bias, cu.to(dev), chunks.to(dev), levels,
             torch.tensor(h0, dtype=torch.int32, device=dev)), kw)


CASES = [   # name, slot lengths, levels, h0_idx, extra
    ("one long request", [3000, 0], (1,), [0], {}),
    ("a prefix and eight questions", [1500, 20, 45, 64, 65, 128, 200, 300, 7], (1,), [0] * 8, {}),
    ("two prefixes", [800, 600, 30, 50, 70, 90], (2,), [0, 0, 1, 1], {}),
    ("a tree of two levels", [1000, 400, 300, 200, 30, 60, 90, 120, 150, 10], (1, 3), [0, 0, 0, 1, 1, 2, 2, 3, 3], {}),
    ("a resumed state", [500, 100, 200], (1,), [0, 0], {"resume": True}),
    ("a padded chunk list", [700, 40, 80], (1,), [0, 0], {"pad": 5}),
    ("forty short questions", [100] + [30] * 40, (1,), [0] * 40, {}),
]


def same(name, x, y):
    ok = all(torch.equal(a, b) for a, b in zip(x, y))
    gap = max((a.float() - b.float()).abs().max().item() for a, b in zip(x, y))
    check(name, ok, f"max gap {gap:.3e}")


def runs(dev):
    real = gpu.sm75(dev) or gpu.sm86(dev)
    dtypes = [torch.float16] + ([torch.bfloat16] if torch.cuda.get_device_capability(dev) >= (8, 0) else [])
    for HV in (16, 32, 48):
        for dtype in dtypes:
            for i, (name, lens, levels, h0, extra) in enumerate(CASES):
                args, kw = build(lens, levels, h0, 16, HV, dtype, dev, seed=i, **extra)
                tag = f"{name}, {HV} value heads, {str(dtype)[6:]}"
                old = card("other"), gdn.TURING_SPLIT_T, gdn.SM86_SPLIT_T
                try:
                    fused = gdn.flat(*args, **kw)
                    split = gdn.flat(*args, **kw, split=True)
                    gdn.TURING_SPLIT_T, gdn.SM86_SPLIT_T = 0, ((0, 0),)
                    card("sm75")
                    turing = gdn.flat(*args, **kw)
                    card("sm86")
                    sm86 = gdn.flat(*args, **kw)
                finally:
                    (gpu.sm75, gpu.sm86), gdn.TURING_SPLIT_T, gdn.SM86_SPLIT_T = old
                same(f"{tag}: split as fused", split, fused)
                same(f"{tag}: Turing's split as fused", turing, fused)
                same(f"{tag}: sm_86's split as fused", sm86, fused)
                if real:   # on Turing or sm_86 itself, the rule as it stands
                    same(f"{tag}: as the rule chooses", gdn.flat(*args, **kw), fused)
            for i, (name, prefixes, branches, h0) in enumerate(rounds()):
                built = graph_round(prefixes, branches, h0, HV, dtype, dev, seed=i)
                if built is None or built[0] > 4096:   # (the longer graphs: the benchmark)
                    continue
                T, args = built
                out = {m: results(run(args, m), len(prefixes)) for m in MODES}
                for m in MODES:
                    if m != "fused":
                        same(f"{name} in a graph of {T}, {HV} value heads, {str(dtype)[6:]}: {m} as fused", out[m],
                             out["fused"])
                if real:
                    same(f"{name} in a graph of {T}, {HV} value heads, {str(dtype)[6:]}: as the rule chooses",
                         results(gdn.flat(*args), len(prefixes)), out["fused"])


def main():
    rule()
    if torch.cuda.is_available():
        print(f"on {torch.cuda.get_device_name()}")
        runs(torch.device("cuda"))
    else:
        print("no GPU: the rule alone")
    print("ALL PASS" if fails == 0 else f"{fails} FAILED")
    return fails


if __name__ == "__main__":
    sys.exit(main())

# SPDX-License-Identifier: Apache-2.0
