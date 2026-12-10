"""M-RoPE positions of a packed micro-batch without a GPU: a job with pictures beside text jobs that resume a saved state
or are cut at session marks, each stream token at its own position (a resumed prefix leaves out its first tokens, and
marks lay prefixes out level by level).

    python tests/test_pack_pos3.py
"""
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from flide.backbones.pack import Job, pack
from flide.formats.base import Read

LAST = (Read(head=None, positions=(-1,)),)


def text(P, start=0, marks=()):
    return Job(prefix=list(range(100, 100 + P)), suffixes=[[7, 8, 9]], reads=[LAST], start=start,
               resume=object() if start else None, marks=marks)


def picture(P, offset):
    rope = np.stack([np.arange(P), np.arange(P) // 2, np.arange(P) % 5]) + 1000
    return Job(prefix=list(range(500, 500 + P)), suffixes=[[3, 4], [5]], reads=[LAST, LAST],
               positions=torch.as_tensor(rope), offset=offset)


def wrong(jobs) -> str:
    """'' when every stream token has its own position: a picture job's rope over its prefix and P + offset + i over
    its branches, any other token its 1-D position."""
    b = pack(jobs, "cpu")
    pos, job, br = (x.numpy() for x in (b.positions, b.job, b.branch))
    if b.pos3 is None or tuple(b.pos3.shape) != (3, b.n_tokens):
        return f"pos3 {None if b.pos3 is None else tuple(b.pos3.shape)} for {b.n_tokens} tokens"
    want = np.repeat(pos[None], 3, 0)
    for j, x in enumerate(jobs):
        if x.positions is not None:
            rows = np.where((job == j) & (br < 0))[0]
            want[:, rows] = x.positions.numpy()[:, pos[rows]]
            rows = np.where((job == j) & (br >= 0))[0]
            want[:, rows] = pos[rows] + x.offset
    n = int((b.pos3.numpy() != want).any(0).sum())
    return f"{n} of {b.n_tokens} tokens at another position" if n else ""


def main():
    fails = 0
    for name, jobs in [("a picture job alone", [picture(40, 3)]),
                       ("beside a text job", [text(30), picture(40, 3)]),
                       ("beside a resumed text job", [text(30, start=12), picture(40, 3)]),
                       ("beside a text job cut at a mark", [text(30, marks=(16,)), picture(40, 3)]),
                       ("between a marked and a resumed text job", [text(30, marks=(16,)), picture(40, 3),
                                                                     text(25, start=9)])]:
        err = wrong(jobs)
        fails += bool(err)
        print(f"{'FAIL' if err else 'PASS'} {name}{f' ({err})' if err else ''}")
    print("ALL PASS" if not fails else f"{fails} FAILED")
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()

# SPDX-License-Identifier: Apache-2.0
