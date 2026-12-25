"""Gated DeltaNet's fused recurrence against its split path (kernels/gdn.py `flat`), on rounds laid out as a flat graph
lays them out: the smallest graph length of FLAT_LADDER that holds the round, slots and chunk list padded to that
graph's fixed sizes (graphs.flat_dims), the rest of the stream one padding slot. Rounds of one request, several
requests, a prefix with questions and several requests with questions, at 16, 32 and 48 value heads (Qwen3.5 0.8B and
2B; 4B and 9B; 27B). Four launches each, every one captured in a CUDA graph and timed by replaying it, as the server
runs a round (a call outside a graph also pays for launching its kernels, which on short rounds is most of the time),
CUDA events in rotating order: fused and split at this card's own launch configuration and at Turing's (TURING_O, eight
warps a block), every output and final state compared bit for bit with fused. `rule` is what this card's rule picks
for that graph, `best` the quickest of the four.

    python -m benchmarks.gdn_split
"""
from __future__ import annotations

import statistics
import sys

import numpy as np
import torch

from flide.backbones.qwen35.graphs import flat_dims
from flide.backbones.qwen35.session_round import FLAT_LADDER, chunk_list
from flide.kernels import gdn

MODES = {"fused": (False, False), "fused8": (False, True), "split": (True, False), "split8": (True, True)}


def graph_round(prefixes, branches, h0, HV, dtype, dev, seed=0, H=16, K=128, V=128):
    """(T, flat's arguments) for a round of prefix slots of `prefixes` tokens and branch slots of `branches` tokens
    (branch i from prefix h0[i]) in the smallest flat graph that holds it; None when its chunks do not fit there."""
    real = sum(prefixes) + sum(branches)
    T = next(t for t in FLAT_LADDER if t >= real)
    P, B, C = flat_dims(T)
    lens = np.zeros(P + B, dtype=np.int64)
    lens[: len(prefixes)] = prefixes
    lens[P: P + len(branches)] = branches
    lens[P + len(branches)] = T - real   # the padding slot
    if len(prefixes) > P or len(branches) + 2 > B or sum(-(-lens // 64)) > C:
        return None
    idx = np.zeros(B, dtype=np.int32)
    idx[: len(h0)] = h0
    offsets = np.zeros(P + B + 1, dtype=np.int64)
    chunks = np.zeros((C, 2), dtype=np.int32)
    chunk_list(lens, offsets, chunks)
    gen = torch.Generator().manual_seed(seed)
    rnd = lambda *s: torch.randn(*s, generator=gen)
    q = torch.nn.functional.normalize(rnd(1, T, H, K), dim=-1).to(dev, dtype)
    k = torch.nn.functional.normalize(rnd(1, T, H, K), dim=-1).to(dev, dtype)
    v = rnd(1, T, HV, V).to(dev, dtype)
    a = rnd(1, T, HV).to(dev, dtype)
    beta = torch.sigmoid(rnd(1, T, HV)).to(dev)
    A_log, dt_bias = torch.rand(HV, generator=gen).to(dev), torch.randn(HV, generator=gen).to(dev)
    cu = torch.from_numpy(np.concatenate([[0], np.cumsum(lens)]).astype(np.int32))
    return T, (q, k, v, a, beta, A_log, dt_bias, cu.to(dev), torch.from_numpy(chunks).to(dev), (P,),
               torch.from_numpy(idx).to(dev))


def rounds():
    """(name, prefix lengths, branch lengths, the prefix of each branch)."""
    for L in (100, 200, 350, 450, 1000, 1400, 1500, 2000, 4000, 8000, 16000):
        yield f"one request of {L}", [L], [], []
    for m in (3, 4, 8, 16, 32):
        yield f"{m} requests of 400", [400] * m, [], []
    for P in (512, 2048):
        for n in (4, 16, 64):
            yield f"prefix {P}, {n} questions of 30", [P], [30] * n, [0] * n
    for m, L, n in ((2, 512, 2), (4, 512, 2), (8, 512, 2), (2, 2048, 2), (4, 2048, 2), (4, 1500, 8)):
        yield f"{m} requests of {L}, {n} questions each", [L] * m, [30] * (n * m), [i // n for i in range(n * m)]


def results(out, n):
    """The outputs and the final states of the first n prefix slots: those of the empty slots are never written."""
    return out[0], out[1][:n]


def run(args, mode):
    """flat at one of MODES: (split path or not, at TURING_O or at this card's own configuration)."""
    split, eight = MODES[mode]
    rule, config = gdn.split_rule, gdn._config_o
    gdn.split_rule = lambda *a: (split, gdn.TURING_O if eight else None)
    gdn._config_o = (lambda HV: dict(gdn.TURING_O)) if eight else config
    try:
        return gdn.flat(*args)
    finally:
        gdn.split_rule, gdn._config_o = rule, config


def captured(args, mode):
    """flat at `mode` in a CUDA graph (compiled and tuned before, outside it) and the outputs its replays write."""
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = run(args, mode)
    return graph, out


def timed(fn, n=5):
    s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    s.record()
    for _ in range(n):
        fn()
    e.record()
    e.synchronize()
    return s.elapsed_time(e) / n


def main():
    dev = torch.device("cuda")
    dtype = torch.bfloat16 if torch.cuda.get_device_capability(dev) >= (8, 0) else torch.float16
    print(f"== {torch.cuda.get_device_name()}, torch {torch.__version__}, {str(dtype)[6:]}; rules: Turing from "
          f"{gdn.TURING_SPLIT_T} tokens, sm_86 {gdn.SM86_SPLIT_T} (value heads, tokens), chunk states up to "
          f"1/{gdn.SPLIT_SHARE} of the card's memory; ratio = fused ms / that mode's ms")
    print(f"{'round':40} {'HV':>3} {'T':>6} {'fused':>8} {'fused8':>8} {'split':>8} {'split8':>8} "
          f"{'f/s':>5} {'f/s8':>5} {'f/f8':>5} {'rule':>6} {'best':>7}  bits")
    bad = 0
    for HV in (16, 32, 48):
        for i, (name, prefixes, branches, h0) in enumerate(rounds()):
            built = graph_round(prefixes, branches, h0, HV, dtype, dev, seed=i)
            if built is None:
                continue
            T, args = built
            for m in MODES:   # compile and tune outside the graphs
                run(args, m)
            torch.cuda.synchronize()
            graphs = {m: captured(args, m) for m in MODES}
            ms = {m: [] for m in MODES}
            order = list(MODES)
            for r in range(12):
                for m in order[r % 4:] + order[: r % 4]:
                    ms[m].append(timed(graphs[m][0].replay))
            med = {m: statistics.median(ms[m]) for m in MODES}
            out = {m: results(o, len(prefixes)) for m, (_, o) in graphs.items()}
            same = all(torch.equal(x, y) for m in MODES for x, y in zip(out["fused"], out[m]))
            gap = max((x.float() - y.float()).abs().max().item() for m in MODES for x, y in zip(out["fused"], out[m]))
            bad += not same
            del graphs, out
            picks = gdn.split_rule(dev, T, args[8].shape[0], HV, 128, 128, args[2].element_size())[0]
            f = med["fused"]
            print(f"{name:40} {HV:3} {T:6} {f:8.3f} {med['fused8']:8.3f} {med['split']:8.3f} {med['split8']:8.3f} "
                  f"{f / med['split']:5.2f} {f / med['split8']:5.2f} {f / med['fused8']:5.2f} "
                  f"{'split' if picks else 'fused':>6} {min(med, key=med.get):>7}  "
                  f"{'same' if same else f'DIFFER by {gap:.1e}'}", flush=True)
    print(f"== done, {bad} rounds whose bits differ")
    return bool(bad)


if __name__ == "__main__":
    if not torch.cuda.is_available():
        raise SystemExit("Requires a GPU")
    sys.exit(main())

# SPDX-License-Identifier: Apache-2.0
