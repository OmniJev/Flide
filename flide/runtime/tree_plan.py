"""Single-pass N-level Prefix-Tree planning (`TreePlan`) for --prefix-tree.

Groups a batch of concurrent requests that share partial prefixes (e.g., 4k shared rubric -> 1k unique document ->
5 questions) into a depth-bounded, breadth-first packed token stream so:
  - Shared internal trunks run once per round instead of once per request.
  - All internal splits align to `page_size` (64 tokens on GPU, matching GDN's 64-token chunk boundary); any trailing
    sub-page remainder merges cleanly into the child segment.
  - When a request resumes from cached pages (`start > 0`), Span 0 (`key_ranges[0:2]`) holds its exact logical slice
    into the concatenated `page_table` (backed by the static `K_pool/V_pool`), and live prefix depth is
    capped so cached Span 0 + live prefix + live branch never overflows `max_depth` spans (`[6, T]` for `max_depth=3`).
  - Gated DeltaNet executes depth-level by depth-level with read-only parent slot indices and `write_slot = -1` on
    leaf branches (zero leaf state copies).
  - Single-request rounds bypass trie construction entirely (0 us overhead).
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from typing import Any, Sequence

import numpy as np

from ..states import PAGE


def hash_blocks(
    tokens: Sequence[int] | np.ndarray,
    page_size: int = PAGE,
    media_keys: dict[int, bytes] | Sequence[bytes] | None = None,
) -> list[bytes]:
    """Chained 128-bit blake2b digests over full `page_size`-token blocks.

    When `media_keys` is supplied (either `{block_idx: digest_bytes}` or a per-block sequence), each block's digest
    mixes in its media salt so identical <|image_pad|> token runs from different images always diverge.
    """
    arr = tokens if isinstance(tokens, np.ndarray) and tokens.dtype == np.int32 else np.asarray(tokens, dtype=np.int32)
    n_blocks = len(arr) // page_size
    if n_blocks == 0:
        return []
    out: list[bytes] = []
    prev = b"\x00" * 16
    is_dict = isinstance(media_keys, dict)
    for b in range(n_blocks):
        blk = arr[b * page_size : (b + 1) * page_size]
        h = hashlib.blake2b(digest_size=16)
        h.update(prev)
        h.update(blk.tobytes())
        if media_keys is not None:
            salt = media_keys.get(b, b"") if is_dict else (media_keys[b] if b < len(media_keys) else b"")
            if salt:
                h.update(b"|media|")
                h.update(salt)
        prev = h.digest()
        out.append(prev)
    return out


def precompute_prefix_hashes(
    tokens: Sequence[int] | np.ndarray,
    page_size: int = PAGE,
    media_keys: dict[int, bytes] | Sequence[bytes] | None = None,
) -> list[bytes]:
    """Compute 128-bit chained block digests on CPU planner threads so the GPU thread never hashes tokens."""
    return hash_blocks(tokens, page_size=page_size, media_keys=media_keys)


@dataclass
class TreeRequest:
    """One request entering a prefix-tree round."""

    prefix: Sequence[int]
    suffixes: Sequence[Sequence[int]]
    start: int = 0                                   # prefix tokens already resident in the paged KV cache
    cached_pages: Sequence[int] = ()                 # physical pages covering prefix[:start]
    media_keys: dict[int, bytes] | Sequence[bytes] | None = None
    block_hashes: Sequence[bytes] | None = None      # optional precomputed hashes from planner thread
    positions: np.ndarray | None = None              # optional [3, P] M-RoPE positions for prefix
    offset: int | None = None                        # optional M-RoPE suffix offset (suffix starts at P + offset)
    save_mark: int = 0                               # optional page-aligned save point inside the request's own tail


@dataclass
class TreeNode:
    """One packed segment in a TreePlan (either a shared/unique prefix node or a leaf branch)."""

    node_id: int
    depth: int
    parent_id: int                     # -1 for roots (depth 0)
    tokens: np.ndarray                 # [L] int32 token IDs
    stream_lo: int                     # start offset in packed stream
    stream_hi: int                     # end offset in packed stream (exclusive)
    pos_start: int                     # logical causal start position of first token in this node
    parent_state_slot: int             # -1 if starts from zero/resume; else parent's GDN write slot
    write_state_slot: int              # >= 0 for internal nodes; -1 for leaves (skip GDN state writeback)
    is_leaf: bool
    request_indices: list[int] = field(default_factory=list)
    branch_index: int = -1             # >= 0 on leaf branch nodes
    cached_start: int = 0              # inherited cached prefix length (root nodes only)
    cached_pages: tuple[int, ...] = ()
    cached_page_base: int = 0          # page offset inside concatenated TreePlan.page_table


@dataclass
class TreeLevel:
    """Breadth-first execution level: all nodes at `depth` sit contiguously in the packed stream."""

    depth: int
    node_ids: list[int]
    stream_lo: int
    stream_hi: int
    cu_seqlens: np.ndarray             # [len(node_ids) + 1] int32 relative to stream_lo
    parent_state_slots: np.ndarray     # [len(node_ids)] int32 (-1 if zero/cached resume)
    write_state_slots: np.ndarray      # [len(node_ids)] int32 (-1 on leaves => skip writeback)
    is_leaf_level: bool


@dataclass
class TreePlan:
    """Complete flat metadata for executing a batch of prefix-sharing requests in one single-pass forward."""

    input_ids: np.ndarray              # [T] int32 packed token stream
    positions: np.ndarray              # [T] int64 exact causal position of every token
    pos3: np.ndarray | None            # [3, T] int64 M-RoPE positions when any request carries media
    key_ranges: np.ndarray             # [2 * max_depth, T] int32 causal spans per token (default [6, T] for D<=3)
    page_table: np.ndarray             # [N_cached_pages] int32 concatenated physical pages for Span 0
    has_cached_span0: bool             # True when Span 0 indexes K_pool/V_pool via `page_table`
    nodes: list[TreeNode]
    levels: list[TreeLevel]
    branch_node_ids: list[list[int]]   # branch_node_ids[req_idx][branch_idx] -> leaf TreeNode.node_id
    branch_read_pos: list[list[int]]   # stream index of the last token of each branch
    num_state_slots: int               # total internal GDN state slots allocated (leaves excluded!)
    raw_tokens: int
    packed_tokens: int
    max_depth: int
    page_size: int
    bypassed: bool = False             # True for single-request 0 us bypass

    @property
    def n_tokens(self) -> int:
        return int(len(self.input_ids))

    @property
    def dedup_ratio(self) -> float:
        return self.raw_tokens / max(1, self.packed_tokens)


class _BuildNode:
    """Temporary prefix-trie node used during batch TreePlan construction."""

    __slots__ = (
        "depth",
        "parent",
        "tokens",
        "pos_start",
        "cached_start",
        "cached_pages",
        "cached_page_base",
        "req_indices",
        "children",
    )

    def __init__(
        self,
        depth: int,
        parent: "_BuildNode | None",
        tokens: np.ndarray,
        pos_start: int,
        cached_start: int = 0,
        cached_pages: tuple[int, ...] = (),
        cached_page_base: int = 0,
    ):
        self.depth = depth
        self.parent = parent
        self.tokens = tokens
        self.pos_start = pos_start
        self.cached_start = cached_start
        self.cached_pages = cached_pages
        self.cached_page_base = cached_page_base
        self.req_indices: list[int] = []
        self.children: list[_BuildNode] = []


def _media_salt_at(media_keys: Any, block_idx: int) -> bytes:
    if media_keys is None:
        return b""
    if isinstance(media_keys, dict):
        return bytes(media_keys.get(block_idx, b""))
    return bytes(media_keys[block_idx]) if block_idx < len(media_keys) else b""


def _common_aligned_blocks(
    req_indices: list[int],
    arrs: list[np.ndarray],
    hashes: list[list[bytes]],
    start_block: int,
    page_size: int,
    media_keys_list: Sequence[Any] | None = None,
) -> int:
    """Largest number of full `page_size` blocks from `start_block` shared identically by all `req_indices`."""
    min_blocks = min(len(hashes[i]) for i in req_indices)
    if min_blocks <= start_block:
        return 0
    ref = req_indices[0]
    ref_h = hashes[ref]
    ref_a = arrs[ref]
    k = 0
    while start_block + k < min_blocks:
        b = start_block + k
        target_h = ref_h[b]
        ref_mk = _media_salt_at(media_keys_list[ref], b) if media_keys_list is not None else b""
        lo, hi = b * page_size, (b + 1) * page_size
        ref_slice = ref_a[lo:hi]
        ok = True
        for idx in req_indices[1:]:
            if (
                hashes[idx][b] != target_h
                or not np.array_equal(arrs[idx][lo:hi], ref_slice)
                or (media_keys_list is not None and _media_salt_at(media_keys_list[idx], b) != ref_mk)
            ):
                ok = False
                break
        if not ok:
            break
        k += 1
    return k


SPLIT_MAX_DEPTH = 2   # a split tail's second half sits at prefix depth 2 at most: 3 prefix levels and, with a paged
# span 0, 5 spans for a leaf (what the tree graphs carry)


def _tail_node(
    idx: int,
    arrs: list[np.ndarray],
    starts: list[int],
    cached_pages_list: list[tuple[int, ...]],
    cached_page_bases: list[int],
    cur_pos: int,
    depth: int,
    parent: "_BuildNode | None",
    save_marks: Sequence[int] | None,
    page_size: int,
) -> _BuildNode:
    """Request `idx`'s own tail from `cur_pos`: one node, or two split at its save point (page-aligned, inside the tail,
    the second half at most SPLIT_MAX_DEPTH deep), so the state there is a node's end and the round can save it as
    the session cache saves a request's own mark."""
    m = int(save_marks[idx]) if save_marks is not None else 0
    split = cur_pos < m < len(arrs[idx]) and m % page_size == 0 and depth + 1 <= SPLIT_MAX_DEPTH
    node = _BuildNode(
        depth=depth,
        parent=parent,
        tokens=arrs[idx][cur_pos:m] if split else arrs[idx][cur_pos:],
        pos_start=cur_pos,
        cached_start=starts[idx] if parent is None else 0,
        cached_pages=cached_pages_list[idx] if parent is None else (),
        cached_page_base=cached_page_bases[idx] if parent is None else 0,
    )
    if split:
        rest = _BuildNode(depth=depth + 1, parent=node, tokens=arrs[idx][m:], pos_start=m)
        rest.req_indices.append(idx)
        node.children.append(rest)
    else:
        node.req_indices.append(idx)
    return node


def _build_prefix_subtree(
    req_indices: list[int],
    arrs: list[np.ndarray],
    hashes: list[list[bytes]],
    starts: list[int],
    cached_pages_list: list[tuple[int, ...]],
    cached_page_bases: list[int],
    cur_pos: int,
    depth: int,
    max_prefix_depth: int,
    page_size: int,
    parent: _BuildNode | None,
    media_keys_list: Sequence[Any] | None = None,
    save_marks: Sequence[int] | None = None,
) -> list[_BuildNode]:
    """Recursively group `req_indices` into shared `page_size`-aligned prefix segments up to `max_prefix_depth`; each
    request's own tail split at its save point (`_tail_node`)."""
    if not req_indices:
        return []

    if len(req_indices) == 1 or depth >= max_prefix_depth:
        return [
            _tail_node(idx, arrs, starts, cached_pages_list, cached_page_bases, cur_pos, depth, parent, save_marks,
                       page_size)
            for idx in req_indices
        ]

    b_cur = cur_pos // page_size
    groups: dict[bytes, list[int]] = {}
    singles: list[int] = []
    for idx in req_indices:
        if b_cur < len(hashes[idx]):
            groups.setdefault(hashes[idx][b_cur], []).append(idx)
        else:
            singles.append(idx)

    verified_groups: list[list[int]] = []
    for bucket in groups.values():
        if len(bucket) == 1:
            singles.append(bucket[0])
            continue
        sub_buckets: list[list[int]] = []
        lo, hi = b_cur * page_size, (b_cur + 1) * page_size
        for idx in bucket:
            placed = False
            idx_mk = _media_salt_at(media_keys_list[idx], b_cur) if media_keys_list is not None else b""
            for sb in sub_buckets:
                sb_mk = _media_salt_at(media_keys_list[sb[0]], b_cur) if media_keys_list is not None else b""
                if np.array_equal(arrs[idx][lo:hi], arrs[sb[0]][lo:hi]) and idx_mk == sb_mk:
                    sb.append(idx)
                    placed = True
                    break
            if not placed:
                sub_buckets.append([idx])
        for sb in sub_buckets:
            if len(sb) > 1:
                verified_groups.append(sb)
            else:
                singles.append(sb[0])

    nodes: list[_BuildNode] = []
    for grp in verified_groups:
        n_shared_blocks = _common_aligned_blocks(
            grp, arrs, hashes, b_cur, page_size, media_keys_list=media_keys_list
        )
        shared_tok = n_shared_blocks * page_size
        next_pos = cur_pos + shared_tok
        trunk = _BuildNode(
            depth=depth,
            parent=parent,
            tokens=arrs[grp[0]][cur_pos:next_pos],
            pos_start=cur_pos,
            cached_start=starts[grp[0]] if parent is None else 0,
            cached_pages=cached_pages_list[grp[0]] if parent is None else (),
            cached_page_base=cached_page_bases[grp[0]] if parent is None else 0,
        )
        done_here = [i for i in grp if len(arrs[i]) == next_pos]
        with_tail = [i for i in grp if len(arrs[i]) > next_pos]
        trunk.req_indices.extend(done_here)
        if with_tail:
            trunk.children.extend(
                _build_prefix_subtree(
                    with_tail,
                    arrs,
                    hashes,
                    starts,
                    cached_pages_list,
                    cached_page_bases,
                    next_pos,
                    depth + 1,
                    max_prefix_depth,
                    page_size,
                    parent=trunk,
                    media_keys_list=media_keys_list,
                    save_marks=save_marks,
                )
            )
        nodes.append(trunk)

    for idx in singles:
        nodes.append(_tail_node(idx, arrs, starts, cached_pages_list, cached_page_bases, cur_pos, depth, parent,
                                save_marks, page_size))

    return nodes


def _positions_to_np(positions: Any) -> np.ndarray:
    """Safely convert CPU/CUDA tensor or array of M-RoPE positions to [3, P] int64 numpy array."""
    if hasattr(positions, "detach"):
        return positions.detach().cpu().reshape(3, -1).numpy().astype(np.int64, copy=False)
    return np.asarray(positions, dtype=np.int64).reshape(3, -1)


def build_tree_plan(
    requests: Sequence[TreeRequest],
    page_size: int = PAGE,
    max_depth: int = 3,
) -> TreePlan:
    """Build a single-pass breadth-first `TreePlan` for `requests` (max_depth=3 => 3-span `[6, T]` attention)."""
    if not requests:
        raise ValueError("build_tree_plan requires at least one request")
    if max_depth < 2:
        raise ValueError(f"max_depth must be >= 2 (at least prefix + branch), got {max_depth}")
    for ri, r in enumerate(requests):
        if not r.suffixes or any(len(s) == 0 for s in r.suffixes):
            raise ValueError(f"request {ri} must have non-empty suffixes")
        if r.start < 0 or r.start > len(r.prefix) or r.start % page_size != 0:
            raise ValueError(f"request {ri}: start {r.start} must be in [0, {len(r.prefix)}] and aligned to {page_size}")
        if r.start > 0 and len(r.cached_pages) < r.start // page_size:
            raise ValueError(
                f"request {ri}: start={r.start} needs {r.start // page_size} cached_pages, got {len(r.cached_pages)}"
            )

    raw_tokens = sum((len(r.prefix) - r.start) + sum(len(s) for s in r.suffixes) for r in requests)
    span_rows = 2 * max_depth
    any_cached = any(r.start > 0 for r in requests)
    if any_cached and max_depth < 3:
        raise ValueError("cached Span 0 + live prefix + live branch requires max_depth >= 3")

    # ---- Fast 0 us single-request bypass --------------------------------------------------------
    if len(requests) == 1:
        req = requests[0]
        pre = np.asarray(req.prefix[req.start :], dtype=np.int32)
        sufs = [np.asarray(s, dtype=np.int32) for s in req.suffixes]
        P_live = len(pre)
        P_total = len(req.prefix)
        T = P_live + sum(len(s) for s in sufs)

        split_mark = (
            int(req.save_mark)
            if req.save_mark and req.start < req.save_mark < P_total and req.save_mark % page_size == 0
            else 0
        )
        needed_depth = 2 + int(any_cached) + int(bool(split_mark))
        eff_depth = max(max_depth, needed_depth)
        s_rows = 2 * eff_depth

        input_ids = np.empty(T, dtype=np.int32)
        positions = np.empty(T, dtype=np.int64)
        key_ranges = np.zeros((s_rows, T), dtype=np.int32)
        pos3 = np.empty((3, T), dtype=np.int64) if req.positions is not None else None
        page_table = (
            np.asarray(req.cached_pages[: req.start // page_size], dtype=np.int32)
            if any_cached
            else np.empty(0, dtype=np.int32)
        )

        input_ids[:P_live] = pre
        positions[:P_live] = np.arange(req.start, P_total, dtype=np.int64)
        if pos3 is not None:
            p_arr = _positions_to_np(req.positions)
            pos3[:, :P_live] = p_arr[:, req.start : P_total]
            base_mrope = (
                P_total + int(req.offset)
                if req.offset is not None
                else (int(p_arr.max()) + 1 if p_arr.size else P_total)
            )
        else:
            base_mrope = P_total + (int(req.offset) if req.offset is not None else 0)

        live_p0_span = 1 if any_cached else 0
        if split_mark:
            m_live = split_mark - req.start
            live_p1_span = live_p0_span + 1
            live_b_span = live_p0_span + 2
            if any_cached and P_live > 0:
                key_ranges[0, :P_live] = 0
                key_ranges[1, :P_live] = req.start
            key_ranges[2 * live_p0_span, :m_live] = 0
            key_ranges[2 * live_p0_span + 1, :m_live] = np.arange(1, m_live + 1, dtype=np.int32)
            key_ranges[2 * live_p0_span, m_live:P_live] = 0
            key_ranges[2 * live_p0_span + 1, m_live:P_live] = m_live
            key_ranges[2 * live_p1_span, m_live:P_live] = m_live
            key_ranges[2 * live_p1_span + 1, m_live:P_live] = np.arange(m_live + 1, P_live + 1, dtype=np.int32)
            nodes = [
                TreeNode(
                    node_id=0,
                    depth=0,
                    parent_id=-1,
                    tokens=pre[:m_live],
                    stream_lo=0,
                    stream_hi=m_live,
                    pos_start=req.start,
                    parent_state_slot=-1,
                    write_state_slot=0,
                    is_leaf=False,
                    request_indices=[],
                    cached_start=req.start,
                    cached_pages=tuple(int(p) for p in page_table.tolist()),
                    cached_page_base=0,
                ),
                TreeNode(
                    node_id=1,
                    depth=1,
                    parent_id=0,
                    tokens=pre[m_live:],
                    stream_lo=m_live,
                    stream_hi=P_live,
                    pos_start=split_mark,
                    parent_state_slot=0,
                    write_state_slot=1,
                    is_leaf=False,
                    request_indices=[0],
                ),
            ]
            br_parent_id, br_parent_slot, br_depth, n_state_slots = 1, 1, 2, 2
        else:
            live_b_span = live_p0_span + 1
            if any_cached and P_live > 0:
                key_ranges[0, :P_live] = 0
                key_ranges[1, :P_live] = req.start
            if P_live > 0:
                key_ranges[2 * live_p0_span, :P_live] = 0
                key_ranges[2 * live_p0_span + 1, :P_live] = np.arange(1, P_live + 1, dtype=np.int32)
            nodes = [
                TreeNode(
                    node_id=0,
                    depth=0,
                    parent_id=-1,
                    tokens=pre,
                    stream_lo=0,
                    stream_hi=P_live,
                    pos_start=req.start,
                    parent_state_slot=-1,
                    write_state_slot=0,
                    is_leaf=False,
                    request_indices=[0],
                    cached_start=req.start,
                    cached_pages=tuple(int(p) for p in page_table.tolist()),
                    cached_page_base=0,
                )
            ]
            br_parent_id, br_parent_slot, br_depth, n_state_slots = 0, 0, 1, 1

        br_nodes: list[int] = []
        br_reads: list[int] = []
        cu_br = [0]
        at = P_live
        for bi, s in enumerate(sufs):
            m = len(s)
            input_ids[at : at + m] = s
            positions[at : at + m] = np.arange(P_total, P_total + m, dtype=np.int64)
            if pos3 is not None:
                pos3[:, at : at + m] = np.arange(base_mrope, base_mrope + m, dtype=np.int64)
            if any_cached:
                key_ranges[0, at : at + m] = 0
                key_ranges[1, at : at + m] = req.start
            if split_mark:
                m_live = split_mark - req.start
                key_ranges[2 * live_p0_span, at : at + m] = 0
                key_ranges[2 * live_p0_span + 1, at : at + m] = m_live
                key_ranges[2 * (live_p0_span + 1), at : at + m] = m_live
                key_ranges[2 * (live_p0_span + 1) + 1, at : at + m] = P_live
            elif P_live > 0:
                key_ranges[2 * live_p0_span, at : at + m] = 0
                key_ranges[2 * live_p0_span + 1, at : at + m] = P_live
            key_ranges[2 * live_b_span, at : at + m] = at
            key_ranges[2 * live_b_span + 1, at : at + m] = np.arange(at + 1, at + m + 1, dtype=np.int32)
            nid = len(nodes)
            nodes.append(
                TreeNode(
                    node_id=nid,
                    depth=br_depth,
                    parent_id=br_parent_id,
                    tokens=s,
                    stream_lo=at,
                    stream_hi=at + m,
                    pos_start=P_total,
                    parent_state_slot=br_parent_slot,
                    write_state_slot=-1,
                    is_leaf=True,
                    request_indices=[0],
                    branch_index=bi,
                )
            )
            br_nodes.append(nid)
            br_reads.append(at + m - 1)
            at += m
            cu_br.append(at - P_live)

        if split_mark:
            m_live = split_mark - req.start
            levels = [
                TreeLevel(
                    depth=0,
                    node_ids=[0],
                    stream_lo=0,
                    stream_hi=m_live,
                    cu_seqlens=np.array([0, m_live], dtype=np.int32),
                    parent_state_slots=np.array([-1], dtype=np.int32),
                    write_state_slots=np.array([0], dtype=np.int32),
                    is_leaf_level=False,
                ),
                TreeLevel(
                    depth=1,
                    node_ids=[1],
                    stream_lo=m_live,
                    stream_hi=P_live,
                    cu_seqlens=np.array([0, P_live - m_live], dtype=np.int32),
                    parent_state_slots=np.array([0], dtype=np.int32),
                    write_state_slots=np.array([1], dtype=np.int32),
                    is_leaf_level=False,
                ),
                TreeLevel(
                    depth=2,
                    node_ids=br_nodes,
                    stream_lo=P_live,
                    stream_hi=T,
                    cu_seqlens=np.asarray(cu_br, dtype=np.int32),
                    parent_state_slots=np.full(len(br_nodes), 1, dtype=np.int32),
                    write_state_slots=np.full(len(br_nodes), -1, dtype=np.int32),
                    is_leaf_level=True,
                ),
            ]
        else:
            levels = [
                TreeLevel(
                    depth=0,
                    node_ids=[0],
                    stream_lo=0,
                    stream_hi=P_live,
                    cu_seqlens=np.array([0, P_live], dtype=np.int32),
                    parent_state_slots=np.array([-1], dtype=np.int32),
                    write_state_slots=np.array([0], dtype=np.int32),
                    is_leaf_level=False,
                ),
                TreeLevel(
                    depth=1,
                    node_ids=br_nodes,
                    stream_lo=P_live,
                    stream_hi=T,
                    cu_seqlens=np.asarray(cu_br, dtype=np.int32),
                    parent_state_slots=np.zeros(len(br_nodes), dtype=np.int32),
                    write_state_slots=np.full(len(br_nodes), -1, dtype=np.int32),
                    is_leaf_level=True,
                ),
            ]
        return TreePlan(
            input_ids=input_ids,
            positions=positions,
            pos3=pos3,
            key_ranges=key_ranges,
            page_table=page_table,
            has_cached_span0=any_cached,
            nodes=nodes,
            levels=levels,
            branch_node_ids=[br_nodes],
            branch_read_pos=[br_reads],
            num_state_slots=n_state_slots,
            raw_tokens=raw_tokens,
            packed_tokens=T,
            max_depth=eff_depth,
            page_size=page_size,
            bypassed=True,
        )

    # ---- Multi-request prefix-tree construction -------------------------------------------------
    arrs = [np.asarray(r.prefix, dtype=np.int32) for r in requests]
    starts = [int(r.start) for r in requests]
    cached_pages_list = [tuple(int(p) for p in r.cached_pages[: r.start // page_size]) for r in requests]
    hashes: list[list[bytes]] = []
    for r, arr in zip(requests, arrs):
        if r.block_hashes is not None:
            hashes.append(list(r.block_hashes[: len(arr) // page_size]))
        else:
            hashes.append(hash_blocks(arr, page_size=page_size, media_keys=r.media_keys))

    # Concatenate unique cached page tables so heterogeneous batches with distinct cached prefixes share one 1D table!
    by_resume: dict[tuple[int, tuple[int, ...]], list[int]] = {}
    for idx in range(len(requests)):
        by_resume.setdefault((starts[idx], cached_pages_list[idx]), []).append(idx)

    concat_pages: list[int] = []
    cached_page_bases = [0] * len(requests)
    for (st, cpages), grp in by_resume.items():
        base = len(concat_pages)
        if st > 0:
            concat_pages.extend(cpages)
        for idx in grp:
            cached_page_bases[idx] = base
    page_table = np.asarray(concat_pages, dtype=np.int32)

    # When any_cached is True, Span 0 is reserved for K_pool/V_pool (`has_cached_span0=True`).
    # If a batch mixes cached requests (st > 0) with uncached sibling groups (st == 0, len(grp) > 1),
    # widen eff_max_depth to 4 so uncached W4 rubric bursts keep their L0+L1+leaf dedup intact!
    has_uncached_group = any(st == 0 and len(grp) > 1 for (st, _), grp in by_resume.items())
    eff_max_depth = max(max_depth, 4) if (any_cached and has_uncached_group) else max_depth
    span_rows = 2 * eff_max_depth

    media_keys_list = [r.media_keys for r in requests]
    root_b_nodes: list[_BuildNode] = []
    for (st, _), grp in by_resume.items():
        # Cached groups use Span 0 (paged) + live prefixes (0..eff_max_depth-3) + leaf.
        # Uncached groups in a mixed batch leave Span 0 empty and use Spans 1..eff_max_depth-1.
        grp_max_prefix_depth = (eff_max_depth - 3) if any_cached else (eff_max_depth - 2)
        root_b_nodes.extend(
            _build_prefix_subtree(
                grp,
                arrs,
                hashes,
                starts,
                cached_pages_list,
                cached_page_bases,
                cur_pos=st,
                depth=0,
                max_prefix_depth=grp_max_prefix_depth,
                page_size=page_size,
                parent=None,
                media_keys_list=media_keys_list,
                save_marks=[int(r.save_mark) for r in requests],
            )
        )

    prefix_by_depth: dict[int, list[_BuildNode]] = {}
    stack = list(root_b_nodes)
    while stack:
        bn = stack.pop(0)
        prefix_by_depth.setdefault(bn.depth, []).append(bn)
        stack.extend(bn.children)

    max_p_depth = max(prefix_by_depth) if prefix_by_depth else 0
    leaf_depth = max_p_depth + 1
    # a split tail adds a level: the leaves under it read one span more
    eff_max_depth = max(eff_max_depth, (1 if any_cached else 0) + leaf_depth + 1)
    span_rows = 2 * eff_max_depth

    nodes: list[TreeNode] = []
    levels: list[TreeLevel] = []
    bnode_to_id: dict[int, int] = {}
    req_terminal_node: dict[int, int] = {}
    state_slot_cursor = 0
    stream_cursor = 0

    for d in range(max_p_depth + 1):
        bnodes = prefix_by_depth.get(d, [])
        if not bnodes:
            continue
        lvl_lo = stream_cursor
        lvl_ids: list[int] = []
        cu = [0]
        p_slots: list[int] = []
        w_slots: list[int] = []
        for bn in bnodes:
            nid = len(nodes)
            bnode_to_id[id(bn)] = nid
            parent_nid = -1 if bn.parent is None else bnode_to_id[id(bn.parent)]
            parent_slot = -1 if parent_nid == -1 else nodes[parent_nid].write_state_slot
            w_slot = state_slot_cursor
            state_slot_cursor += 1
            L = len(bn.tokens)
            tn = TreeNode(
                node_id=nid,
                depth=d,
                parent_id=parent_nid,
                tokens=bn.tokens,
                stream_lo=stream_cursor,
                stream_hi=stream_cursor + L,
                pos_start=bn.pos_start,
                parent_state_slot=parent_slot,
                write_state_slot=w_slot,
                is_leaf=False,
                request_indices=list(bn.req_indices),
                cached_start=bn.cached_start,
                cached_pages=bn.cached_pages,
                cached_page_base=bn.cached_page_base,
            )
            nodes.append(tn)
            for ri in bn.req_indices:
                req_terminal_node[ri] = nid
            stream_cursor += L
            lvl_ids.append(nid)
            cu.append(stream_cursor - lvl_lo)
            p_slots.append(parent_slot)
            w_slots.append(w_slot)
        levels.append(
            TreeLevel(
                depth=d,
                node_ids=lvl_ids,
                stream_lo=lvl_lo,
                stream_hi=stream_cursor,
                cu_seqlens=np.asarray(cu, dtype=np.int32),
                parent_state_slots=np.asarray(p_slots, dtype=np.int32),
                write_state_slots=np.asarray(w_slots, dtype=np.int32),
                is_leaf_level=False,
            )
        )

    lvl_lo = stream_cursor
    br_level_ids: list[int] = []
    cu_br = [0]
    br_p_slots: list[int] = []
    br_w_slots: list[int] = []
    branch_node_ids: list[list[int]] = [[] for _ in requests]
    branch_read_pos: list[list[int]] = [[] for _ in requests]

    for ri, req in enumerate(requests):
        parent_nid = req_terminal_node[ri]
        parent_slot = nodes[parent_nid].write_state_slot
        p_total = len(req.prefix)
        for bi, suf in enumerate(req.suffixes):
            s_arr = np.asarray(suf, dtype=np.int32)
            L = len(s_arr)
            nid = len(nodes)
            tn = TreeNode(
                node_id=nid,
                depth=leaf_depth,
                parent_id=parent_nid,
                tokens=s_arr,
                stream_lo=stream_cursor,
                stream_hi=stream_cursor + L,
                pos_start=p_total,
                parent_state_slot=parent_slot,
                write_state_slot=-1,
                is_leaf=True,
                request_indices=[ri],
                branch_index=bi,
            )
            nodes.append(tn)
            branch_node_ids[ri].append(nid)
            branch_read_pos[ri].append(stream_cursor + L - 1)
            stream_cursor += L
            br_level_ids.append(nid)
            cu_br.append(stream_cursor - lvl_lo)
            br_p_slots.append(parent_slot)
            br_w_slots.append(-1)

    levels.append(
        TreeLevel(
            depth=leaf_depth,
            node_ids=br_level_ids,
            stream_lo=lvl_lo,
            stream_hi=stream_cursor,
            cu_seqlens=np.asarray(cu_br, dtype=np.int32),
            parent_state_slots=np.asarray(br_p_slots, dtype=np.int32),
            write_state_slots=np.asarray(br_w_slots, dtype=np.int32),
            is_leaf_level=True,
        )
    )

    T = stream_cursor
    input_ids = np.empty(T, dtype=np.int32)
    positions = np.empty(T, dtype=np.int64)
    key_ranges = np.zeros((span_rows, T), dtype=np.int32)
    has_pos3 = any(r.positions is not None for r in requests)
    pos3 = np.empty((3, T), dtype=np.int64) if has_pos3 else None

    chains: list[list[TreeNode]] = []
    for tn in nodes:
        chain: list[TreeNode] = []
        cur: TreeNode | None = tn
        while cur is not None:
            chain.append(cur)
            cur = nodes[cur.parent_id] if cur.parent_id >= 0 else None
        chain.reverse()
        chains.append(chain)

    live_span_offset = 1 if any_cached else 0

    for tn, chain in zip(nodes, chains):
        lo, hi = tn.stream_lo, tn.stream_hi
        L = hi - lo
        if L == 0:
            continue
        input_ids[lo:hi] = tn.tokens
        positions[lo:hi] = np.arange(tn.pos_start, tn.pos_start + L, dtype=np.int64)
        if pos3 is not None:
            owner_ri = _preferred_pos3_req(tn, nodes, requests)
            req = requests[owner_ri]
            if req.positions is not None:
                p_arr = _positions_to_np(req.positions)
                if not tn.is_leaf:
                    pos3[:, lo:hi] = p_arr[:, tn.pos_start : tn.pos_start + L]
                else:
                    base_m = (
                        len(req.prefix) + int(req.offset)
                        if req.offset is not None
                        else (int(p_arr.max()) + 1 if p_arr.size else len(req.prefix))
                    )
                    pos3[:, lo:hi] = np.arange(base_m, base_m + L, dtype=np.int64)
            else:
                pos3[:, lo:hi] = positions[lo:hi]

        # Span 0: cached pages in K_pool/V_pool (offset by root's cached_page_base).
        root_tn = chain[0]
        if any_cached and root_tn.cached_start > 0:
            base_tok = root_tn.cached_page_base * page_size
            key_ranges[0, lo:hi] = base_tok
            key_ranges[1, lo:hi] = base_tok + root_tn.cached_start

        # Live ancestor spans starting at `live_span_offset`.
        for s_idx, anc in enumerate(chain):
            slot = live_span_offset + s_idx
            if slot >= eff_max_depth:
                raise RuntimeError(f"span slot {slot} exceeded eff_max_depth {eff_max_depth}")
            if anc is tn:
                key_ranges[2 * slot, lo:hi] = lo
                key_ranges[2 * slot + 1, lo:hi] = np.arange(lo + 1, hi + 1, dtype=np.int32)
            else:
                key_ranges[2 * slot, lo:hi] = anc.stream_lo
                key_ranges[2 * slot + 1, lo:hi] = anc.stream_hi

    return TreePlan(
        input_ids=input_ids,
        positions=positions,
        pos3=pos3,
        key_ranges=key_ranges,
        page_table=page_table,
        has_cached_span0=any_cached,
        nodes=nodes,
        levels=levels,
        branch_node_ids=branch_node_ids,
        branch_read_pos=branch_read_pos,
        num_state_slots=state_slot_cursor,
        raw_tokens=raw_tokens,
        packed_tokens=T,
        max_depth=eff_max_depth,
        page_size=page_size,
        bypassed=False,
    )


def _preferred_pos3_req(tn: TreeNode, nodes: list[TreeNode], requests: Sequence[TreeRequest]) -> int:
    """Pick an owning/descendant request that carries explicit M-RoPE positions when present."""
    candidates: list[int] = list(tn.request_indices)
    stack = [tn.node_id]
    while stack:
        nid = stack.pop()
        for other in nodes:
            if other.parent_id == nid:
                candidates.extend(other.request_indices)
                stack.append(other.node_id)
    for ri in candidates:
        if requests[ri].positions is not None:
            return ri
    return candidates[0] if candidates else 0


class PackedTokenTracker:
    """Incremental O(blocks) deduplicated packed-token accumulator for RadixBatcher._take_ordered()."""

    def __init__(self, page_size: int = PAGE):
        self.page_size = page_size
        self.seen_blocks: set[tuple[int, bytes]] = set()
        self.total = 0

    def added_tokens(self, plan: Any, cached_start: int = 0) -> int:
        """Tokens `plan` would add to the current round without mutating tracker state."""
        prefix = getattr(plan, "prefix", ())
        suffixes = getattr(plan, "suffixes", ())
        start_block = cached_start // self.page_size
        p_len = len(prefix)
        n_full = p_len // self.page_size
        hashes = getattr(plan, "_radix_hashes", None)
        if hashes is None and n_full > start_block:
            hashes = hash_blocks(prefix, page_size=self.page_size, media_keys=getattr(plan, "media_keys", None))
        add = 0
        if hashes is not None:
            local_seen: set[tuple[int, bytes]] = set()
            for b in range(start_block, min(n_full, len(hashes))):
                key = (start_block, hashes[b])
                if key not in self.seen_blocks and key not in local_seen:
                    local_seen.add(key)
                    add += self.page_size
            add += max(0, p_len - max(cached_start, n_full * self.page_size))
        else:
            add += max(0, p_len - cached_start)
        add += sum(len(s) for s in suffixes)
        return add

    def add(self, plan: Any, cached_start: int = 0) -> int:
        """Commit `plan` into the tracker and return the updated deduplicated total."""
        prefix = getattr(plan, "prefix", ())
        suffixes = getattr(plan, "suffixes", ())
        start_block = cached_start // self.page_size
        p_len = len(prefix)
        n_full = p_len // self.page_size
        hashes = getattr(plan, "_radix_hashes", None)
        if hashes is None and n_full > start_block:
            hashes = hash_blocks(prefix, page_size=self.page_size, media_keys=getattr(plan, "media_keys", None))
        if hashes is not None:
            for b in range(start_block, min(n_full, len(hashes))):
                key = (start_block, hashes[b])
                if key not in self.seen_blocks:
                    self.seen_blocks.add(key)
                    self.total += self.page_size
            self.total += max(0, p_len - max(cached_start, n_full * self.page_size))
        else:
            self.total += max(0, p_len - cached_start)
        self.total += sum(len(s) for s in suffixes)
        return self.total


def estimate_packed_tokens(
    plans: Sequence[Any],
    cached_starts: Sequence[int] | None = None,
    page_size: int = PAGE,
) -> int:
    """Fast O(total_blocks) estimate of deduplicated packed tokens across `plans`."""
    tracker = PackedTokenTracker(page_size=page_size)
    for idx, plan in enumerate(plans):
        st = int(cached_starts[idx]) if cached_starts is not None else 0
        tracker.add(plan, cached_start=st)
    return tracker.total

# SPDX-License-Identifier: Apache-2.0
