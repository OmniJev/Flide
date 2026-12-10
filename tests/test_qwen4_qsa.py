"""Qwen4's sparse attention kernels (backbones/qwen4/qsa.py) against the torch reference (decoder.qsa_select and
decoder.sparse_attention) on a packed batch of long prefixes with branches, at a small budget so most queries are far:
the groups each far query keeps, the far rows' attention, and every other row left as it was. Once reading one way and
once under block attention, where a prefix query sees its whole prefix and a branch query its whole sequence (plus a
sequence of its own, one block). Without a GPU in Triton's interpreter and float32, with one in bfloat16.

    CUDA_VISIBLE_DEVICES= PYTHONPATH=. python tests/test_qwen4_qsa.py      (interpreter)
    PYTHONPATH=. python tests/test_qwen4_qsa.py                            (GPU)
"""
import math
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import torch

if not torch.cuda.is_available():
    os.environ.setdefault("TRITON_INTERPRET", "1")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from flide.backbones.pack import Job, pack  # noqa: E402
from flide.backbones.qwen4.decoder import qsa_select, sparse_attention  # noqa: E402
from flide.backbones.qwen4.ops import _rms, _rope, last_seen  # noqa: E402
from flide.backbones.qwen4.qsa import QsaMeta, qsa_attend, qsa_attend_rows, qsa_far, qsa_keep  # noqa: E402
from flide.formats.base import Read  # noqa: E402

fails = 0


def check(name, ok, detail=""):
    global fails
    fails += not ok
    print(f"{'PASS' if ok else 'FAIL'} {name}{'' if ok else f' ({detail})'}")


def main():
    run(False)
    run(True)
    print("ALL PASS" if fails == 0 else f"{fails} FAILED")
    return fails


def run(blocks: bool):
    print(f"-- {'block attention' if blocks else 'one way'}")
    torch.manual_seed(0)
    gpu = torch.cuda.is_available()
    dev, dt = ("cuda", torch.bfloat16) if gpu else ("cpu", torch.float32)
    ratio, top, D, nh = 4, 8, 32, 2          # causal_len 35: a query past position 34 is far
    hidden, H, kv, hd, R = 64, 4, 2, 32, 16
    causal_len = top * ratio + ratio - 1
    norm = lambda: SimpleNamespace(weight=(0.1 * torch.randn(D)).to(dev, dt), eps=1e-6)
    idx = SimpleNamespace(index_qk_proj=SimpleNamespace(weight=(torch.randn(nh * D + D, hidden) / 8).to(dev, dt)),
                          q_layernorm=norm(), k_layernorm=norm(), flide_qsa=(ratio, top, D, nh))
    # a prefix of 70 with three branches (one past the prefix's last whole group), a prefix of 45 with one branch of
    # 30 (packed as a branch), and a short one that stays causal
    jobs = [Job(list(range(1, 71)), [list(range(5)), list(range(19)), list(range(3))], [(Read(None),)] * 3),
            Job(list(range(1, 46)), [list(range(30)), list(range(2))], [(Read(None),)] * 2),
            Job(list(range(1, 12)), [list(range(4))], [(Read(None),)])]
    if blocks:   # and sequences of their own as the schedule packs them under blocks: the whole sequence one prefix
        jobs += [Job(list(range(3, 53)), [[52]], [(Read(None, None, (-2,)),)]),
                 Job(list(range(3, 30)), [[29]], [(Read(None, None, (-2,)),)])]
        for j in jobs:
            j.blocks = True
    b = pack(jobs, dev)
    T = b.n_tokens
    pos = b.positions.long()
    last = last_seen(*b.key_ranges.T).long()   # the last key each query sees: itself one way
    want = []   # the stream: every prefix, then every branch
    for j in jobs:
        want += [len(j.prefix) - 1 if blocks else p for p in range(len(j.prefix))]
    for j in jobs:
        P = len(j.prefix)
        want += [P + len(s) - 1 if blocks else P + t for s in j.suffixes for t in range(len(s))]
    check("each query's last key: " + ("its prefix's end, a branch query its sequence's" if blocks else "itself"),
          last.tolist() == want)
    inv = 1.0 / (10000 ** (torch.arange(0, R, 2, device=dev).float() / R))
    ang = torch.cat([pos[:, None].float() * inv[None]] * 2, dim=-1)
    cos, sin = ang.cos().to(dt), ang.sin().to(dt)
    # a shared direction in every token, so the indexer's scores are mostly positive and rarely tie at relu's 0
    x = (0.5 * torch.randn(T, hidden) + 2 * torch.randn(hidden)[None]).to(dev, dt)
    q = torch.randn(T, H, hd, device=dev).to(dt)
    k = torch.randn(T, kv, hd, device=dev).to(dt)
    v = torch.randn(T, kv, hd, device=dev).to(dt)
    o = torch.randn(T, H, hd, device=dev).to(dt)
    scale = 1 / math.sqrt(hd)
    r = b.key_ranges
    meta = QsaMeta(b.positions.int().contiguous(), b.branch.int().contiguous(), r[:, 0], r[:, 1], r[:, 2], r[:, 3],
                   r.stride(0), ratio, causal_len, b.n_jobs + b.n_branches + 1, int(pos.max()) // ratio + 1, hd, dt)
    rows, sel_ref = qsa_select(idx, x, cos, sin, b, causal_len)
    check(f"far queries: {rows.numel()} of {T}", rows.numel() > 0)
    keep = qsa_keep(idx, x, cos, sin, meta)
    # the reference's scores (qsa_select's steps): a kept group scores at least every whole group left out (ties may
    # fall either way)
    qk = (x.float() @ idx.index_qk_proj.weight.float().T).to(dt)
    kraw = qk[:, nh * D: (nh + 1) * D]
    qi = _rope(_rms(qk[:, : nh * D].reshape(T, nh, D), idx.q_layernorm), cos, sin).float()
    bad = 0
    whole = (last + 1) // ratio
    check("far queries: those whose last key is past the causal range",
          sorted(rows.tolist()) == torch.nonzero(last >= causal_len).flatten().tolist())
    for n, row in enumerate(rows.tolist()):
        w = int(whole[row])
        lo1, hi1, lo2 = (int(r[row, c]) for c in range(3))
        P = hi1 - lo1
        rowof = lambda p_: lo1 + p_ if int(b.branch[row]) < 0 or p_ < P else lo2 + p_ - P
        grows = torch.tensor([[rowof(j_ * ratio + t) for t in range(ratio)] for j_ in range(w)], device=dev)
        g = kraw.index_select(0, grows.flatten()).view(w, ratio, D).float().mean(1).to(dt)
        g = _rope(_rms(g, idx.k_layernorm), cos.index_select(0, grows[:, 0]), sin.index_select(0, grows[:, 0])).float()
        sc = torch.einsum("hd,nd->hn", qi[row], g).relu().sum(0) / math.sqrt(D)
        at = {int(x_): p_ for p_ in range(int(last[row]) + 1) for x_ in [rowof(p_)]}   # stream row -> position
        ref_kept = torch.zeros(w, dtype=torch.bool, device=dev)
        ref_kept[[at[x_] // ratio for x_ in sel_ref[n].tolist() if x_ >= 0 and at[x_] < w * ratio]] = True
        tail = sorted(at[x_] for x_ in sel_ref[n].tolist() if x_ >= 0 and at[x_] >= w * ratio)
        for kept in (keep[row, :w].bool(), ref_kept):
            low = sc[kept].min() < sc[~kept].max() - 1e-5 * sc.abs().max() if (~kept).any() else False
            bad += bool(kept.sum() != top or low)
        bad += tail != list(range(w * ratio, int(last[row]) + 1))
    check("kept groups, kernels' and reference's: the indexer's top groups (ties either way), then the incomplete one",
          bad == 0, f"{bad} rows")
    sel = torch.full((rows.numel(), top * ratio + ratio - 1), -1, dtype=torch.long, device=dev)
    for n, row in enumerate(rows.tolist()):   # the same choice as key rows, for the reference attention
        lo1, hi1, lo2 = (int(r[row, c]) for c in range(3))
        P = hi1 - lo1
        rowof = lambda p_: lo1 + p_ if int(b.branch[row]) < 0 or p_ < P else lo2 + p_ - P
        w = int(whole[row])
        ps = [j_ * ratio + t for j_ in keep[row, :w].nonzero().flatten().tolist() for t in range(ratio)]
        ps += list(range(w * ratio, int(last[row]) + 1))
        sel[n, : len(ps)] = torch.tensor([rowof(p_) for p_ in ps], device=dev)
    ref = o.clone()
    ref[rows] = sparse_attention(q.index_select(0, rows), k, v, rows, sel, b, scale)
    mine = o.clone()
    qsa_attend(q, k, v, mine, keep, meta, scale)
    near = torch.ones(T, dtype=torch.bool, device=dev)
    near[rows] = False
    check("other rows untouched", torch.equal(mine[near], o[near]))
    gap = (mine[rows].float() - ref[rows].float()).abs().max().item()
    tol = 2e-2 if gpu else 1e-5
    check(f"far rows' attention over the same groups, largest gap {gap:.1e} (<= {tol:g})", gap <= tol)
    ranked = torch.sort(keep.to(torch.int8), dim=1, descending=True, stable=True).indices[:, :top]
    chosen = ranked[:, torch.randperm(top, device=dev)].contiguous()   # each row's kept groups, in no order
    for ng in (4, 16):   # a step of groups that divides the kept ones and one that does not (a GPU's products need
        # 16 keys a step or more)
        per = o.clone()
        qsa_attend_rows(q, k, v, per, chosen, meta, scale, causal_len, ng=ng)
        gap = (per[rows].float() - ref[rows].float()).abs().max().item()
        check(f"a program per query ({ng} groups a step) against the reference, largest gap {gap:.1e} (<= {tol:g}); "
              f"other rows untouched", gap <= tol and torch.equal(per[near], o[near]))
    late = int(last[rows].float().median())
    split = o.clone()
    qsa_attend_rows(q, k, v, split, chosen, meta, scale, late, ng=4)
    from_late = near.clone()
    from_late[rows] = last[rows] < late
    check(f"only queries whose last key is at {late} or past it", torch.equal(split[from_late], o[from_late]))
    both = o.clone()
    qsa_far(idx, x, q, k, v, both, cos, sin, meta, scale)
    check("qsa_far = qsa_keep then qsa_attend", torch.equal(both, mine))
    from flide.backbones.qwen4 import qsa

    saved = qsa.ROWS_FROM, qsa.ROWS_MIN_L2, qsa.ROWS_MIN_SMEM, qsa.ROWS_LONGEST
    # a round past ROWS_FROM: tiles below it, a program per query from it (on any GPU)
    qsa.ROWS_FROM, qsa.ROWS_MIN_L2, qsa.ROWS_MIN_SMEM, qsa.ROWS_LONGEST = late, 0, 0, 0
    try:
        meta2 = QsaMeta(b.positions.int().contiguous(), b.branch.int().contiguous(), r[:, 0], r[:, 1], r[:, 2],
                        r[:, 3], r.stride(0), ratio, causal_len, b.n_jobs + b.n_branches + 1,
                        int(pos.max()) // ratio + 1, hd, dt)
        mixed = o.clone()
        qsa_far(idx, x, q, k, v, mixed, cos, sin, meta2, scale)
        qsa.warm_rows(dev, dt, hd, q.shape[1], k.shape[1], idx.flide_qsa[1], ratio)
    finally:
        qsa.ROWS_FROM, qsa.ROWS_MIN_L2, qsa.ROWS_MIN_SMEM, qsa.ROWS_LONGEST = saved
    below = torch.zeros(T, dtype=torch.bool, device=dev)
    below[rows] = last[rows] < late
    gap = (mixed[rows].float() - ref[rows].float()).abs().max().item()
    check(f"qsa_far split at position {late}: rows below it as the tiles alone give them, every far row against the "
          f"reference (largest gap {gap:.1e})", meta2.rows_from == late and torch.equal(mixed[below], mine[below])
          and torch.equal(mixed[near], o[near]) and gap <= tol)
    check("warm_rows runs the program per query in each layout", True)
    # AMD's choice (qsa._first_top): the groups a stable sort keeps, ties (relu zeros, -0.0) to the first ones, past
    # 4096 groups a row too, and in a CUDA graph on a GPU
    S = torch.randn(64, 4097, device=dev).round(decimals=1).relu()
    S[:, ::7], S[:, 1::7], S[3], S[5, -40:] = -0.0, 0.0, float("-inf"), float("-inf")
    want = S.argsort(dim=1, descending=True, stable=True)[:, :512].sort(1).values
    got = qsa._first_top(S, 512)
    same = torch.equal(got.sort(1).values, want)
    if gpu:
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            got = qsa._first_top(S, 512)
        g.replay()
        same = same and torch.equal(got.sort(1).values, want)
    check("the first tied groups by topk, as a stable sort keeps them" + (", in a CUDA graph" if gpu else ""), same)


if __name__ == "__main__":
    sys.exit(main())

# SPDX-License-Identifier: Apache-2.0
