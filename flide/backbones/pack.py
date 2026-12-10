"""A micro-batch as one flat token stream, with no batch dimension and no padding.

A job is one shared prefix plus n suffixes (the branches of one plan, or part of them). The stream holds
every prefix of the micro-batch first and every suffix after them:

    [prefix_0 | prefix_1 | ... | suffix_0_0 | suffix_0_1 | ... | suffix_1_0 | ...]

Per-token layers do not care about the order. Linear-attention layers run in two calls, one over the
prefix part and one over the suffix part, so both parts are contiguous. Full attention reads the job,
branch and position of every token from this metadata.

Sessions. A job can resume from a saved state (`start` > 0, `resume`): its prefix tokens before `start` are not
in the stream, the backbone loads their recurrent state and keys instead. A job can also ask for its state at
`marks` inside the prefix. Then the prefix part is cut into levels at the marks,

    [level 0 of every job | level 1 | ... | suffixes]

and linear-attention layers run one call per level, each starting from the state the level before left. Full
attention then reads prefix keys from a context buffer that holds every job's whole prefix in order (saved
keys first), so a job's prefix needs no contiguous span of the stream.

Block attention (`blocks`): every prefix query's key range runs to the end of its prefix and every branch query's to
the end of its branch, so full attention is bidirectional inside each block and causal across them.

Media inside branches (`media`): the stream rows of every span become `media_rows`, in stream order, and the values
`media`, in the same order; the backbone writes `embed_media(media)` over those rows. Media in the prefix
(`prefix_media`, a live stream's new part: Plan.stream) come first, at the stream rows of their prefix positions.

Reads become gather indices into the stream, one index tensor per layer key, and a list of groups that
say which rows of which layer go to which head and back to which branch and read.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Sequence

import numpy as np
import torch

from ..formats.base import Read
from ..ranges import runs

if TYPE_CHECKING:
    import torch


@dataclass
class Job:
    """One plan, or some of its branches, as the stream takes it: the shared prefix, the branches (`suffixes`) and
    what to read in each (`reads`, one tuple per branch). The other fields carry media, rotary positions, a session
    resume and marks, and the plan's attention."""

    prefix: list[int]
    suffixes: list[list[int]]
    reads: list[tuple[Read, ...]]
    vision: Any = None
    positions: Any = None          # [3, P] rotary positions of the prefix, or None for 0..P-1
    offset: int = 0                # suffix tokens start at rotary position P + offset
    start: int = 0                 # prefix tokens before this come from `resume`, not from the stream
    resume: Any = None             # saved state at `start` (states.Entry), when start > 0
    marks: tuple[int, ...] = ()    # prefix positions to save the state at (the end of a level)
    blocks: bool = False           # full attention block-bidirectional (Plan.attention "blocks")
    prefix_two_way: bool = False   # the prefix alone read both ways, the branches one way (Plan.attention "prefix")
    segments: tuple[int, ...] = ()  # the prefix as a state then questions (Plan.attention "set"): their ends
    media: Any = None              # per branch None or (spans, value), as Plan.branch_media
    prefix_media: Any = None       # None or (spans, value) at prefix positions, all at or after `start`

    @property
    def tokens(self) -> int:
        """Tokens this job puts in the stream."""
        return len(self.prefix) - self.start + sum(len(s) for s in self.suffixes)


@dataclass
class ReadGroup:
    """The rows one head reads at one layer: `start` to `end` of that layer's gathered rows, and in `owners`, run by
    run, the branch and the read each belongs to."""

    layer: int | None
    head: str | None
    start: int                                    # rows [start, end) of the layer's gathered rows
    end: int
    owners: list[tuple[int, int, int]] = field(default_factory=list)   # (branch in batch, read index, rows)


@dataclass
class PackedBatch:
    """The stream pack() builds for a micro-batch, as tensors on the device: each token's id, position, job and
    branch, the bounds of every prefix and branch, the rows each read gathers, and what attention, media and sessions
    need. [T] marks one entry per token of the stream, [J] per job, [B] per branch."""

    input_ids: "torch.Tensor"     # [T] long
    positions: "torch.Tensor"     # [T] long, prefix 0..P-1, every suffix restarts at P
    job: "torch.Tensor"           # [T] long, job index of every token
    branch: "torch.Tensor"        # [T] long, -1 on prefix tokens, branch index on suffix tokens
    cu_prefix: "torch.Tensor"     # [J+1] long, prefix boundaries inside the prefix part
    cu_suffix: "torch.Tensor"     # [B+1] long, suffix boundaries inside the suffix part
    cu_prefix_cpu: "torch.Tensor"
    cu_suffix_cpu: "torch.Tensor"
    branch_job: "torch.Tensor"    # [B] long, job index of every branch
    reads: dict                   # {layer key: [rows] long stream indices}
    groups: list[ReadGroup]
    n_prefix_tokens: int
    n_jobs: int
    n_branches: int
    key_ranges: "torch.Tensor | None" = None  # [T, 4] int32 per query: lo, hi in the prefix part; lo, hi in the branch part
    set_ranges: "torch.Tensor | None" = None  # [T, 4] int32: key_ranges with "set" jobs' prefixes read state and question
    embeds: "torch.Tensor | None" = None   # [T, hidden] in stream order, when the family supplies embeddings
    pos3: "torch.Tensor | None" = None     # [3, T] M-RoPE positions; None: all three equal `positions`
    vision: list = field(default_factory=list)  # vision inputs of the jobs that have media, in job order
    cache: dict = field(default_factory=dict)   # per-batch values shared by every layer (attention metadata)
    levels: list = field(default_factory=list)  # prefix levels: dicts lo, hi, cu, cu_cpu, jobs, jobs_cpu, ends
    ctx: dict | None = None        # context buffer layout when prefixes are not contiguous in the stream
    resumes: list = field(default_factory=list)  # (job, Entry, start)
    marks: dict = field(default_factory=dict)    # job -> marks; the forward fills `saved`
    saved: dict = field(default_factory=dict)    # job -> {"states": {pos: {...}}, "kv": {layer: (K, V)}}
    jobs: list = field(default_factory=list)  # the jobs packed (tensor parallel ranks pack them again)
    attn_runs: int = 0   # runs of consecutive queries of one group (ranges.runs), for the attention tiles
    media_rows: "torch.Tensor | None" = None   # [N] long stream rows of the branches' media, values' rows in order
    media: list = field(default_factory=list)   # the branch media values whose rows those are, in that order

    @property
    def n_tokens(self) -> int:
        """Tokens in the stream."""
        return int(self.input_ids.shape[0])


def pack(jobs: Sequence[Job], device) -> PackedBatch:
    """`jobs` as one stream on `device`, in the order the module docstring shows. ValueError for a job it cannot
    pack: an empty prefix or branch, a resume outside the prefix, a session with images or with block attention, set
    segments that do not rise to the end of the prefix, branch media outside its branch, or prefix media outside the
    part of the prefix it computes."""
    bounds = []
    for j, job in enumerate(jobs):
        if not job.prefix or not job.suffixes or any(len(s) == 0 for s in job.suffixes):
            raise ValueError(f"job {j} needs a non-empty prefix and non-empty suffixes")
        P = len(job.prefix)
        if not 0 <= job.start < P or (job.start > 0) != (job.resume is not None):
            raise ValueError(f"job {j}: resume start {job.start} needs a saved state and must be inside its {P} prefix tokens")
        if (job.start or job.marks) and (job.positions is not None or job.offset or job.vision is not None):
            raise ValueError(f"job {j}: sessions take text-only prefixes")
        if (job.blocks or job.prefix_two_way or job.segments) and (job.start or job.marks):
            raise ValueError(f"job {j}: block attention takes no session states")
        if job.segments and (job.blocks or job.prefix_two_way or job.segments[-1] != P
                             or any(a >= b for a, b in zip((0,) + tuple(job.segments), job.segments))):
            raise ValueError(f"job {j}: set segments {job.segments} must rise to its {P} prefix tokens, causal otherwise")
        if job.media is not None and len(job.media) != len(job.suffixes):
            raise ValueError(f"job {j}: {len(job.media)} branch media entries for {len(job.suffixes)} branches")
        if job.prefix_media is not None and any(a < job.start or rows < 1 or a + rows > P
                                                for a, rows in job.prefix_media[0]):
            raise ValueError(f"job {j}: prefix media outside its prefix tokens {job.start} to {P}")
        bounds.append([job.start] + sorted({m for m in job.marks if job.start < m < P}) + [P])
    split = any(len(b) > 2 or b[0] > 0 for b in bounds)
    ctx_start, at = [], 0
    for job in jobs:
        ctx_start.append(at)
        at += len(job.prefix)
    # per-token columns, filled slice by slice (lists of Python ints are slow to turn into tensors)
    T = sum(job.tokens for job in jobs)
    ids = np.empty(T, np.int64)
    pos = np.empty(T, np.int64)
    job_of = np.empty(T, np.int64)
    branch_of = np.empty(T, np.int64)
    ranges = np.empty((T, 4), np.int64)
    n = 0
    # stream index of every prefix position in the stream, per job: (lo, hi, stream lo) per segment
    segs: list[list[tuple[int, int, int]]] = [[] for _ in jobs]
    levels = []
    for k in range(max(len(b) - 1 for b in bounds)):
        lo = n
        lens, owners, ends = [], [], []
        for j, job in enumerate(jobs):
            if k + 1 >= len(bounds[j]):
                continue
            a, e = bounds[j][k], bounds[j][k + 1]
            m = e - a
            base = ctx_start[j] if split else n - a
            segs[j].append((a, e, n))
            r = ranges[n: n + m]
            r[:, 0] = base
            r[:, 1] = base + e if job.blocks or job.prefix_two_way else np.arange(base + a + 1, base + e + 1)
            r[:, 2:] = 0
            ids[n: n + m] = job.prefix[a:e]
            pos[n: n + m] = np.arange(a, e)
            job_of[n: n + m] = j
            branch_of[n: n + m] = -1
            n += m
            lens.append(m)
            owners.append(j)
            if k + 2 < len(bounds[j]):   # the segment ends at a mark, not at the end of the prefix
                ends.append((len(owners) - 1, j, e))
        cu = [0]
        for m in lens:
            cu.append(cu[-1] + m)
        levels.append({"lo": lo, "hi": n, "cu_list": cu, "jobs_list": owners, "ends": ends})
    n_prefix = n

    def stream_index(j: int, a: int) -> int:
        """The stream row of prefix position `a` of job `j`; the positions before a resume are not in the stream."""
        for lo, hi, st in segs[j]:
            if lo <= a < hi:
                return st + a - lo
        raise ValueError(f"read at prefix position {a} of job {j}, which resumed from a saved state at {jobs[j].start}")

    cu_s = [0]
    branch_job: list[int] = []
    gather: dict = {}
    groups: dict[tuple, ReadGroup] = {}
    pending: dict[tuple, list] = {}
    media_rows: list = []
    media: list = []
    for j, job in enumerate(jobs):
        if job.prefix_media is not None:
            spans, value = job.prefix_media
            media_rows.extend(stream_index(j, a + i) for a, rows in spans for i in range(rows))
            media.append(value)
    b = 0
    for j, job in enumerate(jobs):
        P = len(job.prefix)
        p_lo = ctx_start[j] if split else segs[j][0][2]
        for k, (s, reads) in enumerate(zip(job.suffixes, job.reads)):
            start, m = n, len(s)
            if job.media is not None and job.media[k] is not None:
                spans, value = job.media[k]
                for a, rows in spans:
                    if a < 0 or rows < 1 or a + rows > m:
                        raise ValueError(f"media rows {a} to {a + rows} outside a branch of {m} tokens")
                    media_rows.extend(range(start + a, start + a + rows))
                media.append(value)
            r = ranges[n: n + m]
            r[:, 0] = p_lo
            r[:, 1] = p_lo + P
            r[:, 2] = start
            r[:, 3] = start + m if job.blocks else np.arange(start + 1, start + m + 1)
            ids[n: n + m] = s
            pos[n: n + m] = np.arange(P, P + m)
            job_of[n: n + m] = j
            branch_of[n: n + m] = b
            n += m
            cu_s.append(cu_s[-1] + m)
            branch_job.append(j)
            L = P + m
            for ri, read in enumerate(reads):
                rows = []
                for p in read.positions:
                    a = L + p if p < 0 else p
                    if not 0 <= a < L:
                        raise ValueError(f"read position {p} outside a branch of {L} tokens")
                    rows.append(stream_index(j, a) if a < P else start + a - P)
                pending.setdefault((read.layer, read.head), []).append((b, ri, rows))
            b += 1
    for (layer, head), items in pending.items():
        idx = gather.setdefault(layer, [])
        g = groups[(layer, head)] = ReadGroup(layer, head, len(idx), len(idx))
        for br, ri, rows in items:
            idx.extend(rows)
            g.owners.append((br, ri, len(rows)))
        g.end = len(idx)

    def t(x):
        return torch.tensor(x, dtype=torch.long, device=device)

    def arr(x, dtype=np.int64):
        return torch.from_numpy(np.ascontiguousarray(x, dtype=dtype)).to(device)

    set_ranges = None
    if any(job.segments for job in jobs):   # "set": a state token sees the whole prefix, a question's the state and itself
        if split:
            raise ValueError("set attention takes no session states in its micro-batch")
        set_ranges = ranges.copy()
        for j, job in enumerate(jobs):
            if not job.segments:
                continue
            lo = segs[j][0][2]
            S, P = job.segments[0], len(job.prefix)
            set_ranges[lo: lo + S] = (lo, lo + P, 0, 0)
            for a, e in zip(job.segments, job.segments[1:]):
                set_ranges[lo + a: lo + e] = (lo, lo + S, lo + a, lo + e)

    pos3 = None
    if any(j.positions is not None or j.offset for j in jobs):   # by stream row, as `pos`: a resumed prefix leaves out
        p3 = np.repeat(pos[None], 3, 0)                         # its first tokens and marks cut prefixes into levels
        for j, job in enumerate(jobs):
            if job.positions is not None:
                rope = torch.as_tensor(job.positions, dtype=torch.long).reshape(3, len(job.prefix)).cpu().numpy()
                for a, e, st in segs[j]:
                    p3[:, st: st + e - a] = rope[:, a:e]
        p3[:, n_prefix:] += np.array([job.offset for job in jobs], np.int64)[job_of[n_prefix:]]
        pos3 = arr(p3)

    for lv in levels:
        lv["cu_cpu"] = torch.tensor(lv["cu_list"], dtype=torch.long)
        lv["cu"] = lv["cu_cpu"].to(device)
        lv["jobs"] = t(lv["jobs_list"])
    ctx = None
    if split:
        plen = np.array([len(job.prefix) for job in jobs], np.int64)
        starts = np.array(ctx_start, np.int64)
        index = starts[job_of[:n_prefix]] + pos[:n_prefix]
        cjob = np.repeat(np.arange(len(jobs)), plen)
        cpos = np.arange(at) - np.repeat(starts, plen)
        ctx = {"len": at, "start": ctx_start, "P": plen.tolist(), "index": arr(index),
               "meta": (arr(cjob, np.int32), torch.full((at,), -1, dtype=torch.int32, device=device), arr(cpos, np.int32))}
    cu_p = levels[0]["cu_list"] if len(levels) == 1 else [0]
    return PackedBatch(input_ids=arr(ids), positions=arr(pos), job=arr(job_of), branch=arr(branch_of),
                       cu_prefix=t(cu_p), cu_suffix=t(cu_s),
                       cu_prefix_cpu=torch.tensor(cu_p, dtype=torch.long), cu_suffix_cpu=torch.tensor(cu_s, dtype=torch.long),
                       branch_job=t(branch_job), reads={k: t(v) for k, v in gather.items()},
                       groups=list(groups.values()), n_prefix_tokens=n_prefix, n_jobs=len(jobs), n_branches=b,
                       key_ranges=arr(ranges, np.int32), pos3=pos3,
                       set_ranges=None if set_ranges is None else arr(set_ranges, np.int32),
                       vision=[j.vision for j in jobs if j.vision is not None], levels=levels, ctx=ctx,
                       resumes=[(j, job.resume, job.start) for j, job in enumerate(jobs) if job.start],
                       marks={j: tuple(bounds[j][1:-1]) for j in range(len(jobs)) if len(bounds[j]) > 2},
                       jobs=list(jobs), attn_runs=runs(ranges, by_row=True),
                       media_rows=t(media_rows) if media_rows else None, media=media)

# SPDX-License-Identifier: Apache-2.0
