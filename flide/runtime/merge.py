"""What the requests of a round have in common, computed once.

The same prefix: they run as one multi-branch plan (`group`, `split`). Eight requests over one 6,045-token prefix: 1,224
ms as separate plans, 174 ms as one plan with eight branches, and the outputs are bit-for-bit equal **when the invariant
products are on** (without them the merged shape rounds differently, 6.2e-02, so merging is an approximation there). See
#62. A group is only formed when the plans are the same computation around different branches: same prefix, the same
pictures in it (Plan.media_keys; without keys, none), same attention mode, same positions, the same LoRA adapter (media
inside branches go along with their branches). Everything else passes through untouched, and the outputs are split back
so each plan's `data` and `finish` are exactly as before.

Prefixes that only start alike, with the session cache on: one request runs the start, the others go on from the state it
has there (`shared_starts`; Engine._run_sflat runs them so). The batcher fills a round by the same measure
(`shared_tokens`).
"""
from __future__ import annotations

from dataclasses import replace

from ..states import BLOCK
from .session import chain, clear_of, same_start

# a start shorter than this is run by each request that has it, unless it holds a picture; a request's own save point this
# far past the cuts before it is worth another replay (Engine._run_sflat)
MERGE_MIN_TOKENS = 512


def _reads(plan) -> list:
    """One read tuple per branch, whether the plan carries a shared tuple or a list."""
    return list(plan.reads) if isinstance(plan.reads, list) else [plan.reads] * len(plan.suffixes)


def _key(plan):
    if not plan.prefix or not plan.suffixes or getattr(plan, "vllm_ref", None) is not None:
        return None   # a vllm_ref plan lends and gives back its own vLLM request's blocks (integrations.vllm_kv)
    if plan.vision is not None and plan.media_keys is None:
        return None
    positions = None if plan.positions is None else tuple(int(v) for v in plan.positions.reshape(-1).tolist())
    return (tuple(plan.prefix), plan.attention, plan.offset, positions, tuple(plan.media_keys or ()), plan.adapter)


def group(plans):
    """`[(plan to run, [(original index, branches it contributes), ...])]`, in the order the plans were given.

    Plans that cannot share a prefix appear alone, with their own branches, so the caller runs the same list it would
    have run without this module.
    """
    groups: dict = {}
    order = []
    for i, plan in enumerate(plans):
        if plan is None:
            order.append((i, None))
            continue
        key = _key(plan)
        if key is None:
            order.append((i, None))
            continue
        if key not in groups:
            groups[key] = []
            order.append((i, key))
        groups[key].append(i)

    out = []
    for i, key in order:
        if key is None:
            out.append((plans[i], [(i, len(plans[i].suffixes))] if plans[i] is not None else []))
            continue
        idx = groups[key]
        suffixes, reads = [], []
        media = [] if any(plans[j].branch_media is not None for j in idx) else None
        for j in idx:
            suffixes.extend(plans[j].suffixes)
            reads.extend(_reads(plans[j]))
            if media is not None:
                media.extend(plans[j].branch_media or [None] * len(plans[j].suffixes))
        merged = replace(plans[i], suffixes=suffixes, reads=reads, branch_media=media)
        out.append((merged, [(j, len(plans[j].suffixes)) for j in idx]))
    return out


def split(outputs, groups, n=None):
    """`out[original index]` = that plan's own branch outputs, taken back out of the merged ones."""
    out = [None] * (n if n is not None else sum(len(parts) for _, parts in groups))
    for slot, (_, parts) in enumerate(groups):
        merged = outputs[slot]
        at = 0
        for i, n in parts:
            out[i] = merged[at: at + n]
            at += n
    return out


def shared_starts(plans: dict, held: dict, levels: int) -> tuple[dict, dict]:
    """Which of `plans` (index -> plan) start alike: ({plan: (carrier, length)}, {carrier: the lengths others start
    from}). A carrier runs its own prefix, cut at those lengths; each of the others starts from the state it has there. The
    shortest of them carries: the cuts take the save points a request has, and it has the least past them to lose.

    The plans are walked as the tree their prefixes make, block by block from `held`, the tokens the session cache has of
    each, and cut where they part when they had MERGE_MIN_TOKENS tokens in common since the last cut, or a picture: once,
    and with `levels` 2 once more below that (a rubric all of them read, then a document some of them read). Every cut
    lies clear of pictures (session.clear_of), under the batch-invariant products on a whole block, as a request's own
    save points do, so there a request keeps the bits it gets alone."""
    chains = {i: chain(p) for i, p in plans.items()}
    up: dict = {}
    cuts: dict = {}

    def alike(i, j, k: int) -> int:
        """Blocks two plans that agree on k have in common: their chains agree up to there and nowhere after."""
        lo, hi = k, min(len(chains[i]), len(chains[j])) - 1
        while lo < hi:
            mid = (lo + hi + 1) // 2
            lo, hi = (mid, hi) if chains[i][mid] == chains[j][mid] else (lo, mid - 1)
        return lo

    def walk(members, k: int, base: int, levels: int) -> None:
        """Cut plans that agree on k blocks and run from token `base` on."""
        groups: dict = {}
        for i in members:
            if len(chains[i]) > k + 1:
                groups.setdefault(chains[i][k + 1], []).append(i)
        for group in groups.values():
            if len(group) < 2:
                continue
            a = min(group, key=lambda i: len(plans[i].prefix))
            rest = [i for i in group if i != a]
            part = min(alike(a, i, k + 1) for i in rest)
            end, media = len(plans[a].prefix), plans[a].media_keys or ()
            n = clear_of(media, min(part, (end - 1) // BLOCK) * BLOCK, end)   # each keeps a token past the cut
            worth = n - base >= MERGE_MIN_TOKENS or any(base <= lo and hi <= n for lo, hi, _ in media)
            if not worth or not all(same_start(plans[a].prefix, media, plans[i].prefix, plans[i].media_keys, n)
                                    for i in rest):
                walk(group, part, base, levels)
                continue
            cuts.setdefault(a, []).append(n)
            up.update((i, (a, n)) for i in rest)
            if levels > 1:
                walk(group, part, n, levels - 1)

    starts: dict = {}
    for i in plans:
        starts.setdefault(held[i], []).append(i)
    for start, members in starts.items():
        walk(members, start // BLOCK, start, levels)
    return up, cuts


def shared_tokens(plan, held: int, seen: set) -> int:
    """Tokens at the start of a plan that an earlier request of its round runs too, past the first `held`, which the
    session cache has: `seen` holds the block hashes of those requests' prefixes. None under MERGE_MIN_TOKENS."""
    blocks = chain(plan)
    lo, hi = 0, len(blocks) - 1
    while lo < hi:   # a prefix's hashes are in `seen` up to where the last request like it parts, and nowhere after
        mid = (lo + hi + 1) // 2
        lo, hi = (mid, hi) if blocks[mid] in seen else (lo, mid - 1)
    n = lo * BLOCK - held
    return n if n >= MERGE_MIN_TOKENS else 0

# SPDX-License-Identifier: Apache-2.0
