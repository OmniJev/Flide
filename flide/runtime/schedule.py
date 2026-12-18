"""Cut plans into micro-batches under a token budget.

Plans are sorted by token count so a micro-batch holds plans of similar size. A plan larger than the
budget is split by its suffixes into pieces that each carry the full prefix; a piece that still exceeds
the budget (one long branch, or a prefix longer than the budget with up to a budget of branches on it)
gets a micro-batch of its own. A backbone that keeps a recurrent state for every prefix level of a micro-batch
caps their number too (`group`'s `slots`).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

from ..formats.base import Plan, Read
from ..backbones.pack import Job


@dataclass
class Piece:
    request: int                 # index into the plans
    branches: list[int]          # branch indices of that plan carried by this piece
    job: Job


@dataclass
class MicroBatch:
    pieces: list[Piece] = field(default_factory=list)
    tokens: int = 0


def _piece(i: int, plan: Plan, branches: list[int], session: dict | None = None, first: bool = True) -> Piece:
    """`session` (start, resume, marks) resumes the prefix from a saved state; only the first piece of a plan
    saves states at the marks."""
    extra = {}
    if session:
        extra = {"start": session.get("start", 0), "resume": session.get("resume"),
                 "marks": session.get("marks", ()) if first else ()}
    media = None if plan.branch_media is None else [plan.branch_media[b] for b in branches]
    job = Job(plan.prefix, [plan.suffixes[b] for b in branches], [plan.branch_reads(b) for b in branches],
              plan.vision, plan.positions, plan.offset, blocks=plan.attention == "blocks",
              prefix_two_way=plan.attention == "prefix", media=media, **extra)
    return Piece(i, branches, job)


def split_plan(i: int, plan: Plan, budget: int, session: dict | None = None) -> list[Piece]:
    if plan.branch_media is not None and (not plan.prefix or len(plan.branch_media) != len(plan.suffixes)):
        raise ValueError("media inside branches needs a prefix and one entry per branch")
    if not plan.prefix:
        if plan.attention == "prefix":
            raise ValueError("attention \"prefix\" needs a prefix")
        # sequences of their own: each is a job whose last token is its one branch; under block attention the whole
        # sequence is the job's prefix (one block) and a copy of its last token the branch, which nothing reads
        blocks = plan.attention in ("blocks", "set")
        if plan.vision is not None and plan.attention not in ("blocks", "set"):
            raise ValueError("a plan without a prefix takes media under block or set attention only")
        out = []
        for b, s in enumerate(plan.suffixes):
            if len(s) < 2:
                raise ValueError("a sequence of its own needs at least two tokens")
            if blocks:
                reads = tuple(Read(r.head, r.layer, tuple(p - 1 if p < 0 else p for p in r.positions))
                              for r in plan.branch_reads(b))
                vision = plan.vision[b] if isinstance(plan.vision, list) else plan.vision   # "set": one per sequence
                media = {} if vision is None else {"vision": vision, "positions": plan.positions[b],
                                                   "offset": plan.offset[b]}
                if plan.attention == "set":   # each sequence holds the request's media at its head
                    out.append(Piece(i, [b], Job(s, [s[-1:]], [reads], segments=tuple(plan.segments[b]), **media)))
                else:
                    out.append(Piece(i, [b], Job(s, [s[-1:]], [reads], blocks=True, **media)))
            else:
                out.append(Piece(i, [b], Job(s[:-1], [s[-1:]], [plan.branch_reads(b)])))
        return out
    if plan.tokens - (session or {}).get("start", 0) <= budget:
        return [_piece(i, plan, list(range(len(plan.suffixes))), session)]
    P = len(plan.prefix) - (session or {}).get("start", 0)
    # the branch tokens a piece takes on top of its prefix: what the budget leaves; a prefix that fills the budget alone
    # runs whole in every piece anyway, so a piece of one branch saves no memory and computes the prefix once per branch;
    # its pieces take up to a budget of branch tokens instead
    room = budget if P >= budget else budget - P
    pieces, cur, size = [], [], 0
    for b, s in enumerate(plan.suffixes):
        if cur and size + len(s) > room:
            pieces.append(_piece(i, plan, cur, session, first=not pieces))
            cur, size = [], 0
        cur.append(b)
        size += len(s)
    pieces.append(_piece(i, plan, cur, session, first=not pieces))
    return pieces


def schedule(plans: Sequence[Plan | None], budget: int, sessions: dict | None = None,
             slots: int | None = None) -> list[MicroBatch]:
    pieces = []
    for i, p in enumerate(plans):
        if p is not None:
            pieces.extend(split_plan(i, p, budget, (sessions or {}).get(i)))
    return group(pieces, budget, slots)


def levels(job: Job) -> int:
    """The prefix levels a job puts in a micro-batch: its prefix cut at the marks inside it, as `pack` cuts it."""
    return 1 + len({m for m in job.marks if job.start < m < len(job.prefix)})


def group(pieces: list[Piece], budget: int, slots: int | None = None) -> list[MicroBatch]:
    """Pieces into micro-batches of at most `budget` tokens, shortest first; with `slots`, also of at most that many
    prefix levels (a backbone that holds a recurrent state for every level of a micro-batch: its `state_slots`)."""
    pieces = sorted(pieces, key=lambda x: x.job.tokens)
    batches: list[MicroBatch] = []
    cur = MicroBatch()
    held = 0
    for piece in pieces:
        t = piece.job.tokens
        n = levels(piece.job) if slots is not None else 0
        if cur.pieces and (cur.tokens + t > budget or (slots is not None and held + n > slots)):
            batches.append(cur)
            cur = MicroBatch()
            held = 0
        cur.pieces.append(piece)
        cur.tokens += t
        held += n
    if cur.pieces:
        batches.append(cur)
    return batches

# SPDX-License-Identifier: Apache-2.0
