"""Session cache marks without a GPU: where a prefix is saved, and what a shorter shared prefix matches.

    python tests/test_session_marks.py
"""
import collections
import sys
from pathlib import Path
from types import SimpleNamespace

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from flide.backbones.qwen35.graphs import RequestGraphs
from flide.backbones.qwen35.session_round import SessionRound
from flide.runtime.engine import session_saves
from flide.runtime.session import SessionCache, Entry
from flide.states import BLOCK, SessionItem


def tensors(x):
    if isinstance(x, torch.Tensor):
        return [x]
    if isinstance(x, dict):
        x = list(x.values())
    return [t for v in x for t in tensors(v)] if isinstance(x, (list, tuple)) else []


def held(x) -> int:
    """Bytes of the allocations behind the tensors of `x` (an entry, or its states and keys)."""
    parts = tensors([x.states, x.kv] if isinstance(x, Entry) else x)
    return sum({t.untyped_storage().data_ptr(): t.untyped_storage().nbytes() for t in parts}.values())


def counted(x) -> int:
    """The bytes an entry counts, with the 256-byte alignment of each of its parts."""
    parts = tensors([x.states, x.kv] if isinstance(x, Entry) else x)
    return sum((t.numel() * t.element_size() + 255) // 256 * 256 for t in parts)


def saving_graphs():
    """Request graphs on the CPU with only what their snapshots and a session flat round's saves read (a round of one
    request, its replay a no-op): two attention layers, one recurrent one."""
    plen, kd = 600, 16
    g = RequestGraphs.__new__(RequestGraphs)
    g.device = torch.device("cpu")
    g.K = {i: torch.randn(1024, 2, 64) for i in (3, 7)}
    g.V = {i: torch.randn(1024, 2, 64) for i in (3, 7)}
    for name in ("S_mark", "S_mark2"):
        setattr(g, name, {0: torch.randn(1, 4, 32, 32)})
    for name in ("conv_mark", "conv_mark2"):
        setattr(g, name, {0: [torch.randn(1, kd, 3) for _ in range(3)]})
    g.conv = {0: [torch.randn(1, kd)]}
    g.sess = {"snapS": {0: torch.randn(1, 4, 32, 32)}, "snapS2": {0: torch.randn(1, 4, 32, 32)},
              "snapconvT": {0: torch.randn(1, 3 * kd, 4)}, "snapconvT2": {0: torch.randn(1, 3 * kd, 4)},
              "K": {i: torch.randn(1024, 2, 64) for i in (3, 7)}, "V": {i: torch.randn(1024, 2, 64) for i in (3, 7)},
              "S": {0: torch.randn(1, 4, 32, 32)}, "convT": {0: torch.randn(1, 3 * kd, 4)}}   # where a resume writes
    g.bb = SimpleNamespace(midloop=None)
    g.capture = lambda key: True
    g.graphs = collections.defaultdict(lambda: SimpleNamespace(replay=lambda: None))
    g._stage_sflat = lambda rnd, T: None
    g.out_flat = torch.zeros(4, 8)
    return g, plen


def main():
    fails = 0

    def check(name, ok, detail=""):
        nonlocal fails
        fails += not ok
        print(f"{'PASS' if ok else 'FAIL'} {name}{'' if ok else f' ({detail})'}")

    cache = SessionCache(1 << 30, min_tokens=1024, stride=256)

    check("a prefix below the floor saves nothing", cache.marks(500) == (), cache.marks(500))
    check("a prefix saves the last stride mark and the one before it", cache.marks(1024) == (512, 768),
          cache.marks(1024))
    check("a prefix of 2918 saves 2560 and 2816", cache.marks(2918) == (2560, 2816), cache.marks(2918))
    check("a resume past the earlier mark keeps only the later one", cache.marks(2918, start=2800) == (2816,),
          cache.marks(2918, start=2800))
    check("a resume past the later mark saves nothing", cache.marks(2918, start=2900) == (),
          cache.marks(2918, start=2900))

    # a request that shares the preamble but diverges before the last stride mark still finds the earlier one
    tokens = list(range(2918))
    marked = cache.marks(len(tokens))
    cache.insert(Entry(tokens, {p: {"S": torch.zeros(4)} for p in marked}, {}))
    sibling = list(range(2734)) + list(range(50000, 50300))
    _, pos = cache.match(sibling)
    check("a sibling that diverges before the last mark matches the earlier one", pos == 2560, pos)
    longer = list(range(3000))
    _, pos = cache.match(longer)
    check("an extension matches the last mark", pos == 2816, pos)
    _, missed = cache.match(list(range(2000)) + list(range(50000, 51000)))
    check("a prefix that shares no mark misses", missed == 0, missed)

    # the levels of a session flat round end on chunks of a fresh request's (its GDN chunks then fall where they would
    # without the cache, so --batch-invariant keeps its bits): at a stride mark or at the sequence's end, with or
    # without a save point (a prefix of 270 from the start has none; 0.2.4 split it at 14)
    low = SessionCache(1 << 30, min_tokens=256, stride=256)
    off = []
    for n in range(200, 1400):
        for start in (0, 256, 512, 768):
            if start >= n:
                continue
            marks = low.marks(n, start)
            item = SessionItem(list(range(n)), [[1], [2]], object() if start else None, start, marks[-1] if marks else None,
                               marks[0] if len(marks) > 1 else None)
            (cuts,) = SessionRound([item]).cuts
            if list(cuts) != sorted(cuts) or any(b != n and b % BLOCK for b in cuts):
                off.append((n, start, marks, cuts))
    check("every level of a session flat round ends on a fresh request's chunk", not off, off[:4])
    check("a prefix with no save point runs as one level", low.marks(270) == ()
          and SessionRound([SessionItem(list(range(270)), [[1], [2]])]).cuts == [(0, 270, 270, 270)], low.marks(270))

    # what the continuation graphs hand back, in each of their forms, as the list the engine saves from
    snap = ({0: "S"}, {})
    check("a list of saves stays as it is", session_saves([(512, snap), (768, snap)], 768) == [(512, snap), (768, snap)])
    check("no save without a mark", session_saves(None, None) == [])
    check("an empty list saves nothing", session_saves([], None) == [])
    check("one snapshot of the stepwise path saves at the mark", session_saves(snap, 768) == [(768, snap)])

    # an entry holds no memory beyond the bytes it counts toward the budget: the earlier of the two save points keeps
    # only its states, its keys and values being a prefix of the later point's (#78)
    g, plen = saving_graphs()
    states, kv = g.snapshot_mark(512)
    earlier, _ = g.snapshot_mark2(256)
    check("the continuation graphs' earlier save point holds only its states", held(earlier) <= counted(earlier),
          (held(earlier), counted(earlier)))
    entry = Entry(list(range(512)), {**earlier, **states}, kv)
    check("a continuation graph entry holds what it counts", held(entry) <= counted(entry),
          (held(entry), counted(entry)))
    for marks in ((256, 512), (None, 512)):
        g, plen = saving_graphs()
        _, snaps = g.run_sflat([SessionItem(list(range(plen)), [[1, 2]], None, 0, marks[1], marks[0])])
        ((pos, (states, kv)),) = snaps[0]
        entry = Entry(list(range(pos)), states, kv)
        check(f"a session flat graph entry with marks {marks} holds what it counts", held(entry) <= counted(entry),
              (held(entry), counted(entry)))
        check(f"a session flat graph entry with marks {marks} keeps the whole prefix's keys",
              all(k.shape[0] == plen for pair in kv.values() for k in pair), [k.shape[0] for pair in kv.values() for k in pair])
        check(f"a session flat graph entry with marks {marks} keeps a state at each",
              sorted(states) == sorted(m for m in marks if m), sorted(states))

    print("ALL PASS" if not fails else f"{fails} FAILED")
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()

# SPDX-License-Identifier: Apache-2.0
