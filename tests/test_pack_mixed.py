"""pack() on random micro-batches that mix every kind of job (plain text, text resuming a saved state, text cut at
session marks, pictures with M-RoPE positions and an offset, block attention, a two-way prefix, set segments, media in
the branches) without a GPU: each job's tokens, their 1-D and M-RoPE positions, its reads and its media rows are the
same as when the job is packed alone. A column built in job order while the stream lays prefixes out level by level
(test_pack_pos3.py) shows up here as a job whose tokens moved.

    python tests/test_pack_mixed.py
"""
import random
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from flide.backbones.pack import Job, pack
from flide.formats.base import Read

TRIALS = 3000


def make(rnd: random.Random, kind: str) -> Job:
    P = rnd.randint(2, 40)
    sufs = [[rnd.randint(0, 99) for _ in range(rnd.randint(1, 6))] for _ in range(rnd.randint(1, 4))]
    start = rnd.randint(1, P - 1) if kind == "resumed" else 0
    reads = []
    for s in sufs:
        at = [-1] + ([rnd.randint(start, P - 1) - P - len(s)] if rnd.random() < 0.3 else [])
        reads.append(tuple(Read(head=rnd.choice(["a", "b"]), positions=(p,)) for p in at))
    kw = {}
    if kind == "resumed":
        kw = {"start": start, "resume": object()}
    elif kind == "marked":
        kw = {"marks": tuple(sorted(rnd.sample(range(1, P), rnd.randint(1, min(3, P - 1)))))}
    elif kind == "picture":
        rope = np.stack([np.arange(P), np.arange(P) // 2, np.arange(P) % 5]) + rnd.randint(0, 900)
        kw = {"positions": torch.as_tensor(rope), "offset": rnd.randint(0, 30), "vision": {"job": kind}}
    elif kind in ("blocks", "prefix_two_way"):
        kw = {kind: True}
    elif kind == "set":
        cut = sorted(rnd.sample(range(1, P), min(rnd.randint(1, 3), P - 1)))
        kw = {"segments": tuple(cut) + (P,)}
    elif kind == "media":
        kw = {"media": [([(0, rnd.randint(1, len(s)))], f"m{k}") if rnd.random() < 0.5 else None
                        for k, s in enumerate(sufs)]}
    return Job(prefix=[rnd.randint(100, 199) for _ in range(P)], suffixes=sufs, reads=reads, **kw)


def view(b, j: int) -> dict:
    """Job j's tokens keyed by (branch of the job or -1, position): token, 1-D position, three M-RoPE positions;
    its reads keyed by (branch of the job, read, head) as the keys of the rows they gather; its media rows' keys."""
    ids, pos, job, br = (x.cpu().numpy() for x in (b.input_ids, b.positions, b.job, b.branch))
    p3 = b.pos3.cpu().numpy() if b.pos3 is not None else np.repeat(pos[None], 3, 0)
    first = {}
    for k, owner in enumerate(b.branch_job.tolist()):
        first.setdefault(owner, k)
    key = [(int(br[r]) - first[j] if br[r] >= 0 else -1, int(pos[r])) for r in range(len(ids))]
    toks = {key[r]: (int(ids[r]), int(pos[r]), *map(int, p3[:, r])) for r in range(len(ids)) if job[r] == j}
    reads = {}
    for g in b.groups:
        rows = b.reads[g.layer].tolist()[g.start:g.end]
        at = 0
        for branch, ri, n in g.owners:
            if b.branch_job[branch] == j:
                reads[(branch - first[j], ri, g.head)] = [key[r] for r in rows[at:at + n]]
            at += n
    media = [key[r] for r in (b.media_rows.tolist() if b.media_rows is not None else []) if job[r] == j]
    return {"tokens": toks, "reads": reads, "media": media}


def main():
    rnd = random.Random(0)
    kinds = ["text", "resumed", "marked", "picture", "blocks", "prefix_two_way", "set", "media"]
    fails, mixes = 0, set()
    for trial in range(TRIALS):
        picks = [rnd.choice(kinds) for _ in range(rnd.randint(2, 6))]
        if "set" in picks:   # set attention takes no session states in its micro-batch
            picks = [k for k in picks if k not in ("resumed", "marked")] or ["set"]
        jobs = [make(rnd, k) for k in picks]
        b = pack(jobs, "cpu")
        for j, job in enumerate(jobs):
            alone, mixed = view(pack([job], "cpu"), 0), view(b, j)
            if alone != mixed:
                fails += 1
                what = [f for f in alone if alone[f] != mixed[f]]
                print(f"FAIL trial {trial}: job {j} ({picks[j]}) beside {picks[:j] + picks[j + 1:]}: {what} differ")
                break
        mixes.add(frozenset(picks))
        if fails >= 5:
            break
    print(f"{TRIALS} micro-batches, {len(mixes)} different mixes")
    print("ALL PASS" if not fails else f"{fails} FAILED")
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()

# SPDX-License-Identifier: Apache-2.0
