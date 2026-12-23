"""Grouping and splitting same-prefix plans, without a GPU."""
import sys
from dataclasses import dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch  # noqa: E402

from flide.runtime.merge import group, split  # noqa: E402
from flide.runtime.online import _adds  # noqa: E402


@dataclass
class FakePlan:
    prefix: list
    suffixes: list
    reads: object
    attention: str = "causal"
    positions: object = None
    offset: int = 0
    vision: object = None
    branch_media: object = None
    media_keys: object = None
    adapter: object = None
    tokens: int = 0


def plan(prefix, branches, tag="r", **kw):
    return FakePlan(prefix=list(prefix), suffixes=[list(b) for b in branches], reads=(tag,), **kw)


def main():
    fails = 0

    def check(name, ok, detail=""):
        nonlocal fails
        fails += not ok
        print(f"{'PASS' if ok else 'FAIL'} {name}{'' if ok else f' ({detail})'}")

    a = plan([1, 2, 3, 4], [[10], [11]])
    b = plan([1, 2, 3, 4], [[20]])
    c = plan([9, 9], [[30]])
    groups = group([a, b, c])
    check("two same-prefix plans form one group", len(groups) == 2, len(groups))
    merged, parts = groups[0]
    check("branches are concatenated", merged.suffixes == [[10], [11], [20]], merged.suffixes)
    check("reads follow the branches", merged.reads == [(("r",), ("r",), ("r",))][0] or len(merged.reads) == 3,
          merged.reads)
    check("the odd plan keeps its own place", groups[1][1] == [(2, 1)], groups[1][1])

    outputs = [["A0", "A1", "A2"], ["C0"]]
    back = split(outputs, groups, 3)
    check("outputs are split back per plan", back[0] == ["A0", "A1"] and back[1] == ["A2"] and back[2] == ["C0"], back)

    d = plan([], [[40]])
    e = plan([1], [[50]])
    check("an empty prefix never merges", len(group([d, d], )) == 2, [len(g[1]) for g in group([d, d])])
    check("different prefixes stay apart", len(group([e, c])) == 2, len(group([e, c])))

    # placeholder tokens are the same for any picture: the pictures' keys say whether two prefixes are
    one, two = [(1, 3, 11)], [(1, 3, 12)]
    seen = lambda keys: plan([1, 7, 7, 4], [[60]], vision={"of": keys}, media_keys=keys)   # noqa: E731
    pictured = group([seen(one), seen(two), seen(one)])
    check("the same picture merges, another stays apart", [p for _, p in pictured] == [[(0, 1), (2, 1)], [(1, 1)]],
          [p for _, p in pictured])
    check("a merged plan keeps the picture", pictured[0][0].vision == {"of": one}, pictured[0][0].vision)
    check("pictures without keys never merge", len(group([seen(None), seen(None)])) == 2)

    # each adapter has a prefix of its own: the batcher counts it for each (the engine runs a round an adapter)
    mine = lambda name: plan([1, 2, 3, 4], [[70]], adapter=name, tokens=5)   # noqa: E731
    asked, seen = [mine("x"), mine("y"), mine("x"), mine(None)], set()
    check("plans of two adapters stay apart", [p for _, p in group(asked)] == [[(0, 1), (2, 1)], [(1, 1)], [(3, 1)]])
    counted = [_adds(p, seen) for p in asked]
    check("a round counts the prefix once an adapter", counted == [5, 5, 1, 5], counted)

    print("ALL PASS" if not fails else f"{fails} FAILED")
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()

# SPDX-License-Identifier: Apache-2.0
