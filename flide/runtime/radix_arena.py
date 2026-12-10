"""Patricia-compressed RadixKVArena: paged prefix-tree KV and GDN state cache for --experimental-prefix-tree.

Extends Flide's states.KVArena page layout (PAGE=64 rows per page on GPU, static per-layer K/V pools) with:
  1. Index-0 dump page eagerly mapped at init; allocatable pages start at 1..max_pages so padding writes to page 0
     never fault even under lazy CUDA VMM backing.
  2. Patricia-compressed edges keyed by 128-bit blake2b chained block digests with exact np.array_equal verification
     (sub-10 us lookups at 5k tokens and zero silent hash-collision corruption).
  3. Unified KV + GDN mark byte budgeting and O(1) leaf-only Segmented LRU (probation / protected) eviction that never
     evicts an ancestor while any child or in-flight pin holds it.
  4. CUDA-event-gated pin release (match_and_pin / unpin_on_event / reap_events) walking the live parent chain on
     release so mid-edge splits while pinned can never leak pin counts.
  5. Optional media_keys block salts so distinct images/videos never collide on identical <|image_pad|> tokens.
  6. Chronological signed int32 op-log (`StepPlan`) for deterministic Rank-0 -> worker TP > 1 synchronization.
"""
from __future__ import annotations

import hashlib
import math
from collections import OrderedDict
from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np

from ..states import PAGE, ArenaRows, Entry, _bytes
from .cuda_vmm import LazyArenaBuffer

DUMP_PAGE = 0          # page 0 is reserved for padding/unused writes and is never allocated
PROTECTED = 0.75       # protected segment share of total byte budget (mirrors runtime/session.py)
DEFAULT_STRIDE = 256   # default GDN mark stride (multiple of GDN 64-token chunk)
DEFAULT_MARGIN = 32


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


def _normalize_media_keys(
    n_blocks: int,
    media_keys: dict[int, bytes] | Sequence[bytes] | None,
) -> tuple[bytes, ...]:
    if media_keys is None:
        return (b"",) * n_blocks
    if isinstance(media_keys, dict):
        return tuple(bytes(media_keys.get(i, b"")) for i in range(n_blocks))
    return tuple(bytes(media_keys[i]) if i < len(media_keys) else b"" for i in range(n_blocks))


def _cast_mark_state(state: Any, dtype_name: str):
    """Convert GDN recurrent state tensors to `dtype_name` ('fp32' default bit-exact, 'bf16' opt-in 2x smaller)."""
    if state is None or dtype_name == "fp32":
        return state
    try:
        import torch
    except ImportError:
        return state
    target = torch.bfloat16 if dtype_name == "bf16" else torch.float32
    if isinstance(state, torch.Tensor):
        if state.is_floating_point() and state.dtype != target:
            return state.to(target)
        return state
    if isinstance(state, dict):
        out = {}
        for k, v in state.items():
            # Compress the 2D/3D recurrent matrix S (both single tensor and Qwen3.5 `{layer: tensor}` dict);
            # keep small 4-tap conv windows exact.
            if k == "S":
                if isinstance(v, torch.Tensor) and v.is_floating_point():
                    out[k] = v.to(target)
                elif isinstance(v, dict):
                    out[k] = {
                        lk: (lv.to(target) if isinstance(lv, torch.Tensor) and lv.is_floating_point() else lv)
                        for lk, lv in v.items()
                    }
                else:
                    out[k] = v
            elif isinstance(v, dict):
                out[k] = _cast_mark_state(v, dtype_name)
            else:
                out[k] = v
        return out
    return state


def _restore_mark_state(state: Any):
    """Restore any compressed bf16 recurrent state S back to fp32 on resume (no-op for fp32)."""
    if state is None:
        return state
    try:
        import torch
    except ImportError:
        return state
    if isinstance(state, dict):
        out = {}
        for k, v in state.items():
            if k == "S":
                if isinstance(v, torch.Tensor) and v.dtype == torch.bfloat16:
                    out[k] = v.float()
                elif isinstance(v, dict):
                    out[k] = {
                        lk: (lv.float() if isinstance(lv, torch.Tensor) and lv.dtype == torch.bfloat16 else lv)
                        for lk, lv in v.items()
                    }
                else:
                    out[k] = v
            elif isinstance(v, dict):
                out[k] = _restore_mark_state(v)
            else:
                out[k] = v
        return out
    return state


def _slice_kv_payload(kv_payload: Any, length: int, *, clone: bool = True):
    """Slice a Qwen3.5 `{layer: (K, V)}` KV dict to `[:length]` with owned storage when splitting an edge."""
    if not isinstance(kv_payload, dict):
        return None
    out = {}
    for layer, pair in kv_payload.items():
        if isinstance(pair, tuple) and len(pair) == 2 and hasattr(pair[0], "shape"):
            k, v = pair[0], pair[1]
            if k.shape[0] < length or v.shape[0] < length:
                return None
            out[layer] = (k[:length].clone(), v[:length].clone()) if clone else (k[:length], v[:length])
        else:
            return None
    return out if out else None


def _free_kv_payload(kv_payload: Any) -> None:
    free_kv = getattr(kv_payload, "free", None)
    if callable(free_kv):
        free_kv()


class RadixNode:
    """One compressed Patricia edge holding `k >= 1` contiguous full pages (`k * page_size` tokens)."""

    __slots__ = (
        "node_id",
        "parent",
        "edge_tokens",
        "edge_hashes",
        "edge_media_keys",
        "pages",
        "mark_states",
        "kv_payload",
        "payload_bytes",
        "children",
        "pin_count",
        "segment",
        "kv_bytes",
        "mark_bytes",
        "depth_tokens",
        "compat_entry_ids",
    )

    def __init__(
        self,
        node_id: int,
        parent: "RadixNode | None",
        edge_tokens: np.ndarray,
        edge_hashes: tuple[bytes, ...],
        edge_media_keys: tuple[bytes, ...],
        pages: list[int],
        kv_bytes: int = 0,
        mark_states: dict[int, Any] | None = None,
        mark_bytes: int = 0,
        kv_payload: Any = None,
        payload_bytes: int = 0,
        segment: str = "probation",
    ):
        self.node_id = node_id
        self.parent = parent
        self.edge_tokens = edge_tokens
        self.edge_hashes = edge_hashes
        self.edge_media_keys = edge_media_keys
        self.pages = pages
        self.mark_states: dict[int, Any] = dict(mark_states) if mark_states else {}
        self.kv_payload = kv_payload
        self.payload_bytes = payload_bytes
        self.children: dict[bytes, RadixNode] = {}
        self.pin_count = 0
        self.segment = segment
        self.kv_bytes = kv_bytes
        self.mark_bytes = mark_bytes
        parent_depth = parent.depth_tokens if parent is not None else 0
        self.depth_tokens = parent_depth + len(edge_tokens)
        self.compat_entry_ids: set[int] = set()

    @property
    def total_bytes(self) -> int:
        return self.kv_bytes + self.payload_bytes + self.mark_bytes

    @property
    def is_leaf(self) -> bool:
        return not self.children


@dataclass
class PinHandle:
    """In-flight pin over a root-to-node prefix chain; released only after the owning GPU event finishes."""

    deepest_node: RadixNode | None
    matched_tokens: int
    pages: list[int]
    mark_pos: int
    mark_state: Any
    mark_node: RadixNode | None = None
    released: bool = False


@dataclass
class StepPlan:
    """Compact chronological int32 lockstep broadcast payload for TP > 1 worker ranks.

    `ops` encodes exact chronological page stack mutations: `+pid` = pop/allocate page `pid`, `-pid` = push/evict
    page `pid`. Replaying `ops` in order guarantees bit-identical `free_pages` across all TP ranks even on rounds
    with interleaved allocations and evictions.
    """

    ops: np.ndarray            # [N_ops] int32 signed page IDs (+pid alloc, -pid evict)
    page_table: np.ndarray     # [N_read] int32 physical page IDs for active batch
    write_pages: np.ndarray    # [N_write] int32 destination physical page IDs (0 = dump page)
    mark_slots: np.ndarray     # [N_marks] int32 mark slot indices
    step_id: int = 0           # monotonic lockstep counter (>0 validated by worker ranks)
    reset: bool = False        # True when Rank 0 cleared the arena before this step


class RadixKVArena:
    """Patricia radix prefix cache with static paged KV pools, index-0 dump page, and O(1) leaf-only SLRU."""

    def __init__(
        self,
        budget_bytes: int,
        page_size: int = PAGE,
        min_tokens: int = 256,
        stride: int = DEFAULT_STRIDE,
        margin: int = DEFAULT_MARGIN,
        mark_dtype: str = "fp32",
        layers: dict | None = None,
        device="cpu",
        dtype=None,
        use_vmm: bool = True,
        page_bytes: int | None = None,
    ):
        if mark_dtype not in ("fp32", "bf16"):
            raise ValueError(f"session_mark_dtype must be 'fp32' or 'bf16', got {mark_dtype!r}")
        if page_size <= 0 or page_size % 16 != 0:
            raise ValueError(f"page_size must be a positive multiple of 16, got {page_size}")

        self._budget = max(0, int(budget_bytes))
        self.page_size = int(page_size)
        self.min_tokens = int(min_tokens)
        self.stride = int(stride)
        self.margin = int(margin)
        self.mark_dtype = mark_dtype
        self.use_vmm = bool(use_vmm)
        self.device = device
        self.dtype = dtype
        self._explicit_page_bytes = int(page_bytes) if page_bytes is not None else 0

        # Physical pools: K[layer] / V[layer] of shape ((max_pages + 1) * page_size, *head_shape), page 0 = dump page.
        self.K: dict[int, Any] = {}
        self.V: dict[int, Any] = {}
        self._buffers: list[LazyArenaBuffer] = []
        self.layer_shapes: dict[int, tuple[tuple[int, ...], tuple[int, ...]]] = {}
        self.row_bytes = 0
        self.page_bytes = self._explicit_page_bytes
        self.max_pages = 0
        self.free_pages: list[int] = []
        self._next_logical_page = 1
        # External KVArena store (Gemma4/Qwen2/Qwen3); None on Qwen3.5 so Engine does not call backbone.session_rows.
        self.store = None

        # Patricia trie root (depth 0, holds no pages).
        self._next_id = 1
        self.root = RadixNode(
            node_id=0,
            parent=None,
            edge_tokens=np.empty(0, dtype=np.int32),
            edge_hashes=(),
            edge_media_keys=(),
            pages=[],
            segment="protected",
        )
        # O(1) leaf-only SLRU queues: node_id -> RadixNode.
        self._probation: OrderedDict[int, RadixNode] = OrderedDict()
        self._protected: OrderedDict[int, RadixNode] = OrderedDict()
        self._protected_bytes = 0
        self._pending_unpins: list[tuple[Any, PinHandle]] = []

        # Bookkeeping & SessionCache-compatible telemetry.
        self.used_kv_bytes = 0
        self.used_payload_bytes = 0
        self.used_mark_bytes = 0
        self.hits = 0
        self.misses = 0
        self.saved_tokens = 0
        self.evictions = 0
        self.replaced = 0
        self.returning = 0
        self.splits = 0
        self.collision_rejects = 0
        self.pinned: set[int] = set()   # compatibility set of id(Entry) pinned by Engine
        self._step_ops: list[int] = []  # chronological signed int32 op-log (+pid alloc, -pid evict)
        self._step_id = 0
        self._pending_reset = False

        if layers is not None:
            self.attach_layers(layers, device=device, dtype=dtype, use_vmm=use_vmm)
        else:
            self._configure_logical_budget(self._budget)

    @property
    def uses_vmm(self) -> bool:
        """True only when at least one attached LazyArenaBuffer is actually backed by CUDA VMM."""
        return any(b.uses_vmm for b in self._buffers)

    @property
    def k_pools(self) -> dict[int, Any]:
        """Static per-layer paged K pools backed by LazyArenaBuffer (fixed virtual base pointer for CUDA graphs)."""
        return self.K

    @property
    def v_pools(self) -> dict[int, Any]:
        """Static per-layer paged V pools backed by LazyArenaBuffer (fixed virtual base pointer for CUDA graphs)."""
        return self.V

    def ensure_pages_committed(self, page_ids: Sequence[int] | int) -> None:
        """Commit CUDA VMM physical granules for all referenced `page_ids` BEFORE CUDA graph replay.

        Must be called outside CUDA graph capture/replay (never inside a graph body). Safe no-op when no VMM
        buffers are attached or all referenced pages are already committed.
        """
        if not self._buffers:
            return
        if isinstance(page_ids, int):
            max_pid = int(page_ids)
        else:
            max_pid = 0
            for p in page_ids:
                pi = int(p)
                if pi > max_pid:
                    max_pid = pi
        if max_pid > 0:
            for buf in self._buffers:
                buf.ensure_page(max_pid)

    def release_reserved_pages(self, pages: Sequence[int]) -> None:
        """Return unused pre-reserved physical pages to `free_pages` (recording `-pid` in `_step_ops`)."""
        seen = set(self.free_pages)
        for p in reversed(pages):
            pi = int(p)
            if pi != DUMP_PAGE and pi not in seen:
                seen.add(pi)
                self.free_pages.append(pi)
                self._step_ops.append(-pi)

    @property
    def _pool_mode(self) -> bool:
        """True when physical KV pools are attached or an explicit per-page byte unit was configured."""
        return bool(self.layer_shapes) or self._explicit_page_bytes > 0

    @property
    def budget(self) -> int:
        return self._budget

    @budget.setter
    def budget(self, nbytes: int) -> None:
        self.set_budget(nbytes)

    def set_budget(self, nbytes: int) -> None:
        """Set or resize the cache byte budget (called by Engine._auto_cache() when --session-cache-gb auto)."""
        nbytes = max(0, int(nbytes))
        self._budget = nbytes
        if self.layer_shapes:
            if not self.root.children:
                self.attach_layers(self.layer_shapes, device=self.device, dtype=self.dtype, use_vmm=self.use_vmm)
        elif not self.root.children:
            self._configure_logical_budget(nbytes)
        while self._budget > 0 and self.used > self._budget:
            if not self._evict_one_leaf():
                break

    def _configure_logical_budget(self, nbytes: int) -> None:
        if nbytes <= 0:
            self.max_pages = 0
            self.free_pages = []
            self._next_logical_page = 1
            return
        if self._explicit_page_bytes > 0:
            self.page_bytes = self._explicit_page_bytes
            self._init_logical_pages(max(1, nbytes // self.page_bytes))
        else:
            # Entry-payload / store compat mode: never pre-materialize millions of logical page IDs.
            # Account strictly via real `payload_bytes + mark_bytes`, minting logical page IDs lazily.
            self.page_bytes = 0
            self.max_pages = 0
            self.free_pages = []
            self._next_logical_page = 1

    def _init_logical_pages(self, n_pages: int) -> None:
        self.max_pages = max(0, int(n_pages))
        # Pop from end => monotonic 1, 2, 3, ... allocation order so lazy CUDA VMM commits minimally.
        # Page 0 is strictly excluded (reserved as dump page).
        self.free_pages = list(range(self.max_pages, 0, -1))

    def attach(self, store) -> None:
        """SessionCache-compatible attach(KVArena) for full-attention-only backbones (Gemma4/Qwen2/Qwen3)."""
        self.store = store
        self.set_budget(store.capacity)

    def reserve(self, need: dict, keep=()):
        """SessionCache-compatible reserve(need, keep=()) against an attached KVArena store."""
        if self.store is None:
            return None
        skip = self.pinned | {id(e) for e in keep if e is not None}
        while True:
            rows = self.store.alloc(need)
            if rows is not None:
                return ArenaRows(self.store, rows)
            if not self._evict_one_leaf(skip_compat_ids=skip):
                return None

    def attach_layers(self, layers: dict, device=None, dtype=None, use_vmm: bool | None = None) -> None:
        """Allocate per-layer static K/V pools with page 0 eagerly mapped as the dump page."""
        import torch

        dev = torch.device(device if device is not None else self.device)
        dt = dtype if dtype is not None else (self.dtype or torch.bfloat16)
        vmm = self.use_vmm if use_vmm is None else bool(use_vmm)
        self.device, self.dtype = dev, dt
        elem = torch.empty(0, dtype=dt).element_size()

        norm_layers: dict[int, tuple[tuple[int, ...], tuple[int, ...]]] = {}
        row_bytes = 0
        for layer_idx, spec in layers.items():
            if len(spec) == 3:
                _, ks, vs = spec
            else:
                ks, vs = spec
            ks_t, vs_t = tuple(ks), tuple(vs)
            norm_layers[layer_idx] = (ks_t, vs_t)
            row_bytes += (math.prod(ks_t) + math.prod(vs_t)) * elem

        self.layer_shapes = norm_layers
        self.row_bytes = row_bytes
        self.page_bytes = row_bytes * self.page_size
        n_pages = (self._budget // self.page_bytes) if self.page_bytes > 0 else 0
        self._init_logical_pages(n_pages)

        self.close()
        self.K, self.V = {}, {}
        total_rows = (self.max_pages + 1) * self.page_size
        for layer_idx, (ks, vs) in norm_layers.items():
            k_page_bytes = self.page_size * math.prod(ks) * elem
            v_page_bytes = self.page_size * math.prod(vs) * elem
            kb = LazyArenaBuffer((total_rows,) + ks, dev, dt, page_bytes=k_page_bytes, use_vmm=vmm)
            vb = LazyArenaBuffer((total_rows,) + vs, dev, dt, page_bytes=v_page_bytes, use_vmm=vmm)
            self._buffers.extend((kb, vb))
            self.K[layer_idx] = kb.tensor
            self.V[layer_idx] = vb.tensor

    @property
    def used(self) -> int:
        return self.used_kv_bytes + self.used_payload_bytes + self.used_mark_bytes

    @property
    def capacity(self) -> int:
        return self._budget

    @property
    def hbudget(self) -> int:
        return int(self._budget * PROTECTED)

    def dump_row(self) -> int:
        """Starting row index of the eagerly mapped index-0 dump page (always 0)."""
        return DUMP_PAGE * self.page_size

    def dump(self, kind: str = "full") -> int:
        return self.dump_row()

    def close(self) -> None:
        for buf in self._buffers:
            buf.close()
        self._buffers.clear()

    # ---- O(1) leaf-only SLRU maintenance --------------------------------------------------------

    def _enqueue_leaf(self, node: RadixNode) -> None:
        if node is self.root or not node.is_leaf or node.pin_count > 0:
            return
        nid = node.node_id
        self._probation.pop(nid, None)
        if nid in self._protected:
            self._protected.move_to_end(nid)
            return
        if node.segment == "protected":
            self._protected[nid] = node
            self._protected_bytes += node.total_bytes
            self._demote_protected(keep_id=nid)
        else:
            self._probation[nid] = node

    def _dequeue_leaf(self, node: RadixNode) -> None:
        nid = node.node_id
        self._probation.pop(nid, None)
        if nid in self._protected:
            del self._protected[nid]
            self._protected_bytes = max(0, self._protected_bytes - node.total_bytes)

    def _touch_node(self, node: RadixNode) -> None:
        """Promote hit node to protected (if leaf & unpinned, update SLRU queues in O(1))."""
        if node is self.root:
            return
        if node.segment != "protected":
            if node.node_id in self._probation:
                del self._probation[node.node_id]
                node.segment = "protected"
                if node.is_leaf and node.pin_count == 0:
                    self._protected[node.node_id] = node
                    self._protected_bytes += node.total_bytes
                    self._demote_protected(keep_id=node.node_id)
            else:
                node.segment = "protected"
        elif node.node_id in self._protected:
            self._protected.move_to_end(node.node_id)

    def _demote_protected(self, keep_id: int | None = None) -> None:
        cap = self.hbudget
        while self._protected_bytes > cap and self._protected:
            nid, oldest = next(iter(self._protected.items()))
            if nid == keep_id and len(self._protected) == 1:
                break
            if nid == keep_id:
                self._protected.move_to_end(nid)
                nid, oldest = next(iter(self._protected.items()))
            del self._protected[nid]
            self._protected_bytes = max(0, self._protected_bytes - oldest.total_bytes)
            oldest.segment = "probation"
            self._probation[nid] = oldest

    # ---- CUDA-event-gated pinning & eviction ----------------------------------------------------

    def _pin_chain_to_root(self, leaf: RadixNode) -> None:
        """Increment pin_count along `leaf -> ... -> root`, removing `leaf` from leaf queues if needed."""
        cur: RadixNode | None = leaf
        while cur is not None and cur is not self.root:
            if cur.pin_count == 0 and cur.is_leaf:
                self._dequeue_leaf(cur)
            cur.pin_count += 1
            cur = cur.parent

    def _unpin_chain_to_root(self, leaf: RadixNode) -> None:
        """Decrement pin_count along the CURRENT `leaf -> ... -> root` chain.

        Walking `cur = cur.parent` dynamically guarantees that any `mid` node inserted by `_split_edge` while `leaf`
        was pinned is also unpinned cleanly (zero pin leaks!).
        """
        cur: RadixNode | None = leaf
        while cur is not None and cur is not self.root:
            cur.pin_count = max(0, cur.pin_count - 1)
            if cur.pin_count == 0 and cur.is_leaf:
                self._enqueue_leaf(cur)
            cur = cur.parent

    def reap_events(self) -> int:
        """Release any PinHandles whose GPU completion event has finished. Returns count reaped."""
        if not self._pending_unpins:
            return 0
        still_pending: list[tuple[Any, PinHandle]] = []
        reaped = 0
        for ev, handle in self._pending_unpins:
            done = True
            if ev is not None:
                query = getattr(ev, "query", None)
                if callable(query):
                    done = bool(query())
                elif callable(ev):
                    done = bool(ev())
            if done:
                self._release_pin_now(handle)
                reaped += 1
            else:
                still_pending.append((ev, handle))
        self._pending_unpins = still_pending
        return reaped

    def _release_pin_now(self, handle: PinHandle) -> None:
        if handle.released:
            return
        handle.released = True
        if handle.deepest_node is not None:
            self._unpin_chain_to_root(handle.deepest_node)

    def unpin_on_event(self, handle: PinHandle, event: Any = None) -> None:
        """Schedule `handle` to release its pages once `event` completes (immediately if `event is None`)."""
        if handle.released:
            return
        if event is None:
            self._release_pin_now(handle)
        else:
            self._pending_unpins.append((event, handle))

    def _pop_evictable_leaf(self, skip_compat_ids: set[int]) -> RadixNode | None:
        """Pop the LRU unpinned leaf not blocked by `skip_compat_ids` (probation first, then protected)."""
        for nid, node in list(self._probation.items()):
            if not (skip_compat_ids and (node.compat_entry_ids & skip_compat_ids)):
                del self._probation[nid]
                return node
        for nid, node in list(self._protected.items()):
            if not (skip_compat_ids and (node.compat_entry_ids & skip_compat_ids)):
                del self._protected[nid]
                self._protected_bytes = max(0, self._protected_bytes - node.total_bytes)
                return node
        return None

    def _find_backing_kv(self, node: RadixNode, pos: int):
        """Return a valid KV payload covering `[0:pos]` for `node` in compat mode (direct or sliced from descendant)."""
        if node.kv_payload is not None:
            return node.kv_payload
        if self.store is not None:
            return None
        stack = list(node.children.values())
        while stack:
            cur = stack.pop()
            if isinstance(cur.kv_payload, dict):
                sliced = _slice_kv_payload(cur.kv_payload, pos, clone=False)
                if sliced is not None:
                    return sliced
            stack.extend(cur.children.values())
        return None

    def _drop_node_payload(self, node: RadixNode) -> None:
        if node.kv_payload is None:
            return
        pb = node.payload_bytes
        _free_kv_payload(node.kv_payload)
        node.kv_payload = None
        node.payload_bytes = 0
        self.used_payload_bytes = max(0, self.used_payload_bytes - pb)
        if node.node_id in self._protected:
            self._protected_bytes = max(0, self._protected_bytes - pb)

    def _drop_superseded_linear_ancestor_payload(self, parent: RadixNode) -> None:
        """In compat mode, a single-child linear extension's KV strictly covers its parent's prefix: drop the
        parent's redundant full `kv_payload` so growing agent sessions stay at 1x HBM (matching SessionCache)."""
        if self.layer_shapes or parent is self.root or parent.kv_payload is None:
            return
        if len(parent.children) != 1 or parent.pin_count > 0:
            return
        if self.pinned and (parent.compat_entry_ids & self.pinned):
            return
        if isinstance(parent.kv_payload, dict) or self.store is not None:
            self._drop_node_payload(parent)
            if self.store is not None and parent.mark_states:
                mb = parent.mark_bytes
                parent.mark_states.clear()
                parent.mark_bytes = 0
                self.used_mark_bytes = max(0, self.used_mark_bytes - mb)
                if parent.node_id in self._protected:
                    self._protected_bytes = max(0, self._protected_bytes - mb)
            self.replaced += 1

    def _evict_one_leaf(self, skip_compat_ids: set[int] | None = None) -> bool:
        """Evict one unpinned leaf node in O(1) (probation LRU first, then protected LRU)."""
        self.reap_events()
        skip = self.pinned if skip_compat_ids is None else (self.pinned | skip_compat_ids)
        victim = self._pop_evictable_leaf(skip)
        if victim is None:
            return False
        assert victim.is_leaf and victim.pin_count == 0
        parent = victim.parent
        # If parent in compat dict-mode dropped its own kv_payload to avoid 5x-8x W5 duplication and is now becoming
        # a leaf with live marks, transfer a sliced owned prefix KV back up to parent before freeing victim.
        if (
            not self.layer_shapes
            and self.store is None
            and parent is not None
            and parent is not self.root
            and len(parent.children) == 1
            and parent.kv_payload is None
            and parent.mark_states
            and isinstance(victim.kv_payload, dict)
        ):
            p_kv = _slice_kv_payload(victim.kv_payload, parent.depth_tokens, clone=True)
            if p_kv is not None:
                pb = _bytes(p_kv)
                if self._budget == 0 or (self.used - victim.total_bytes + pb) <= self._budget:
                    parent.kv_payload = p_kv
                    parent.payload_bytes = pb
                    self.used_payload_bytes += pb
                else:
                    mb = parent.mark_bytes
                    parent.mark_states.clear()
                    parent.mark_bytes = 0
                    self.used_mark_bytes = max(0, self.used_mark_bytes - mb)
        if parent is not None:
            parent.children.pop(victim.edge_hashes[0], None)
        for p in reversed(victim.pages):
            if p != DUMP_PAGE:
                self.free_pages.append(p)
                self._step_ops.append(-p)
        _free_kv_payload(victim.kv_payload)
        self.used_kv_bytes = max(0, self.used_kv_bytes - victim.kv_bytes)
        self.used_payload_bytes = max(0, self.used_payload_bytes - victim.payload_bytes)
        self.used_mark_bytes = max(0, self.used_mark_bytes - victim.mark_bytes)
        victim.pages.clear()
        victim.mark_states.clear()
        victim.kv_payload = None
        victim.compat_entry_ids.clear()
        self.evictions += 1
        if parent is not None and parent is not self.root and parent.is_leaf and parent.pin_count == 0:
            self._enqueue_leaf(parent)
        return True

    def reserve_pages(self, n_pages: int, extra_bytes: int = 0, extra_mark_bytes: int = 0) -> list[int] | None:
        """Allocate `n_pages` physical pages (all >= 1) plus byte headroom for marks/payloads."""
        self.reap_events()
        if not self._pool_mode:
            need_total = extra_bytes + extra_mark_bytes
            if self._budget > 0 and need_total > self._budget:
                return None
            while self._budget > 0 and self.used + need_total > self._budget:
                if not self._evict_one_leaf():
                    return None
            pages: list[int] = []
            for _ in range(n_pages):
                if self.free_pages:
                    pid = self.free_pages.pop()
                else:
                    pid = self._next_logical_page
                    self._next_logical_page += 1
                pages.append(pid)
                self._step_ops.append(pid)
            return pages

        need_kv = n_pages * self.page_bytes
        need_total = need_kv + extra_bytes + extra_mark_bytes
        if self._budget > 0 and need_total > self._budget:
            return None
        if n_pages > self.max_pages and self.max_pages > 0:
            return None

        while (
            len(self.free_pages) < n_pages
            or (self._budget > 0 and self.used + need_total > self._budget)
        ):
            if not self._evict_one_leaf():
                return None

        pages = [self.free_pages.pop() for _ in range(n_pages)]
        if pages:
            try:
                max_pid = max(pages)
                for buf in self._buffers:
                    buf.ensure_page(max_pid)
            except BaseException:
                # Roll back popped pages in reverse order so free_pages never leaks on VMM/capture errors.
                for p in reversed(pages):
                    self.free_pages.append(p)
                raise
            for p in pages:
                self._step_ops.append(p)
        return pages

    # ---- Patricia match, pin, and logarithmic edge-splitting insert -----------------------------

    def _traverse(
        self,
        tokens: Sequence[int] | np.ndarray,
        media_keys: dict[int, bytes] | Sequence[bytes] | None = None,
        precomputed_hashes: Sequence[bytes] | None = None,
    ) -> tuple[RadixNode | None, int, list[int], int, Any, RadixNode | None]:
        """Walk compressed Patricia edges verifying BOTH 128-bit digests and exact token + media equality."""
        arr = (
            tokens
            if isinstance(tokens, np.ndarray) and tokens.dtype == np.int32
            else np.asarray(tokens, dtype=np.int32)
        )
        n_tok = len(arr)
        max_blocks = max(0, (n_tok - 1) // self.page_size)
        if max_blocks == 0 or not self.root.children:
            return None, 0, [], 0, None, None

        hashes = (
            list(precomputed_hashes[:max_blocks])
            if precomputed_hashes is not None
            else hash_blocks(arr[: max_blocks * self.page_size], self.page_size, media_keys=media_keys)
        )
        mkeys = _normalize_media_keys(max_blocks, media_keys)

        deepest: RadixNode | None = None
        pages: list[int] = []
        matched_blocks = 0
        last_mark_pos = 0
        last_mark_state = None
        last_mark_node: RadixNode | None = None
        node = self.root

        while matched_blocks < len(hashes):
            child = node.children.get(hashes[matched_blocks])
            if child is None:
                break
            edge_len = len(child.edge_hashes)
            avail = min(edge_len, len(hashes) - matched_blocks)
            k = 0
            while k < avail and child.edge_hashes[k] == hashes[matched_blocks + k]:
                k += 1
            if k == 0:
                break

            tok_lo = matched_blocks * self.page_size
            tok_hi = (matched_blocks + k) * self.page_size
            if (
                not np.array_equal(child.edge_tokens[: k * self.page_size], arr[tok_lo:tok_hi])
                or child.edge_media_keys[:k] != mkeys[matched_blocks : matched_blocks + k]
            ):
                self.collision_rejects += 1
                verified = 0
                while verified < k:
                    b_lo = verified * self.page_size
                    b_hi = (verified + 1) * self.page_size
                    if (
                        np.array_equal(child.edge_tokens[b_lo:b_hi], arr[tok_lo + b_lo : tok_lo + b_hi])
                        and child.edge_media_keys[verified] == mkeys[matched_blocks + verified]
                    ):
                        verified += 1
                    else:
                        break
                k = verified
                if k == 0:
                    break

            deepest = child
            pages.extend(child.pages[:k])
            matched_blocks += k
            matched_tok_now = matched_blocks * self.page_size
            for mpos, mstate in child.mark_states.items():
                if mpos <= matched_tok_now and mpos > last_mark_pos:
                    # In compat Entry-payload mode (no attached pools and no explicit page_bytes), only treat a mark
                    # as matchable if a valid backing KV payload exists (direct or via a dict-KV descendant).
                    if not self._pool_mode and self._find_backing_kv(child, mpos) is None:
                        continue
                    last_mark_pos = mpos
                    last_mark_state = mstate
                    last_mark_node = child
            if k < edge_len:
                break
            node = child

        return deepest, matched_blocks * self.page_size, pages, last_mark_pos, last_mark_state, last_mark_node

    def peek(
        self,
        tokens: Sequence[int] | np.ndarray,
        media_keys: dict[int, bytes] | Sequence[bytes] | None = None,
        precomputed_hashes: Sequence[bytes] | None = None,
        require_mark: bool = False,
    ) -> int:
        """Deepest resumable token position (0 if none) without mutating SLRU or pins."""
        _, matched_tok, _, mark_pos, _, _ = self._traverse(
            tokens, media_keys=media_keys, precomputed_hashes=precomputed_hashes
        )
        if require_mark:
            return mark_pos
        return mark_pos if mark_pos > 0 else matched_tok

    def match_and_pin(
        self,
        tokens: Sequence[int] | np.ndarray,
        media_keys: dict[int, bytes] | Sequence[bytes] | None = None,
        precomputed_hashes: Sequence[bytes] | None = None,
        require_mark: bool = False,
    ) -> PinHandle:
        """Match the longest verified prefix, pin every node on the chain, and update SLRU in O(depth)."""
        self.reap_events()
        deepest, matched_tok, pages, mark_pos, mark_state, mark_node = self._traverse(
            tokens, media_keys=media_keys, precomputed_hashes=precomputed_hashes
        )
        effective_tok = mark_pos if (require_mark and mark_pos > 0) else (0 if require_mark else matched_tok)
        if effective_tok == 0 or deepest is None:
            self.misses += 1
            return PinHandle(deepest_node=None, matched_tokens=0, pages=[], mark_pos=0, mark_state=None, released=True)

        pin_target = mark_node if (require_mark and mark_node is not None) else deepest
        effective_pages = pages[: effective_tok // self.page_size]
        self._pin_chain_to_root(pin_target)
        cur: RadixNode | None = pin_target
        while cur is not None and cur is not self.root:
            self._touch_node(cur)
            cur = cur.parent

        self.hits += 1
        self.saved_tokens += effective_tok
        return PinHandle(
            deepest_node=pin_target,
            matched_tokens=effective_tok,
            pages=effective_pages,
            mark_pos=mark_pos,
            mark_state=_restore_mark_state(mark_state),
            mark_node=mark_node,
        )

    def insert_prefix(
        self,
        tokens: Sequence[int] | np.ndarray,
        pages: Sequence[int] | None = None,
        mark_states: dict[int, Any] | None = None,
        kv_payload: Any = None,
        media_keys: dict[int, bytes] | Sequence[bytes] | None = None,
        precomputed_hashes: Sequence[bytes] | None = None,
        promoted: bool = False,
        pages_reserved: bool = False,
        reserved_pages: Sequence[int] | None = None,
    ) -> RadixNode | None:
        """Insert a full-block-aligned prefix into the Patricia trie, splitting any mid-edge divergence cleanly."""
        arr = np.asarray(tokens, dtype=np.int32)
        n_blocks = len(arr) // self.page_size
        existing_path_pages: set[int] = set()

        def _release_unused(keep: Sequence[int] = ()) -> None:
            if not pages_reserved or pages is None:
                return
            candidates = reserved_pages if reserved_pages is not None else pages
            keep_set = existing_path_pages | {int(p) for p in keep}
            unused = [int(p) for p in candidates if int(p) != DUMP_PAGE and int(p) not in keep_set]
            if unused:
                self.release_reserved_pages(unused)

        if n_blocks == 0:
            _release_unused()
            return None
        arr = arr[: n_blocks * self.page_size].copy()
        hashes = (
            list(precomputed_hashes[:n_blocks])
            if precomputed_hashes is not None
            else hash_blocks(arr, self.page_size, media_keys=media_keys)
        )
        mkeys = _normalize_media_keys(n_blocks, media_keys)

        norm_marks: dict[int, Any] = {}
        if mark_states:
            for mpos, mval in mark_states.items():
                if 0 < mpos <= len(arr) and mpos % self.page_size == 0:
                    norm_marks[mpos] = _cast_mark_state(mval, self.mark_dtype)

        node = self.root
        b_idx = 0
        pending_split: tuple[RadixNode, int] | None = None
        while b_idx < n_blocks:
            child = node.children.get(hashes[b_idx])
            if child is None:
                break
            edge_len = len(child.edge_hashes)
            avail = min(edge_len, n_blocks - b_idx)
            k = 0
            while (
                k < avail
                and child.edge_hashes[k] == hashes[b_idx + k]
                and child.edge_media_keys[k] == mkeys[b_idx + k]
                and np.array_equal(
                    child.edge_tokens[k * self.page_size : (k + 1) * self.page_size],
                    arr[(b_idx + k) * self.page_size : (b_idx + k + 1) * self.page_size],
                )
            ):
                k += 1
            if k == 0:
                # 128-bit collision at first block of child: reject without corrupting existing edge.
                self.collision_rejects += 1
                _release_unused()
                return None

            existing_path_pages.update(child.pages[:k])
            if k < edge_len:
                # Guard against mid-edge 128-bit collision on block `k` BEFORE splitting `child`!
                if b_idx + k < n_blocks and child.edge_hashes[k] == hashes[b_idx + k]:
                    self.collision_rejects += 1
                    _release_unused()
                    return None
                pending_split = (child, k)
                b_idx += k
                break
            node = child
            b_idx += edge_len

        # Perform deferred split only after verifying block `k` will not collide in `mid.children`.
        if pending_split is not None:
            node = self._split_edge(*pending_split)

        # Attach any new mark states landing on already-present prefix nodes.
        if norm_marks and b_idx > 0:
            cur: RadixNode | None = node
            while cur is not None and cur is not self.root:
                lo_tok = cur.parent.depth_tokens if cur.parent is not None else 0
                hi_tok = cur.depth_tokens
                added = 0
                for mpos, mval in list(norm_marks.items()):
                    if lo_tok < mpos <= hi_tok and mpos not in cur.mark_states:
                        # In compat mode without attached pools, never attach a mark to a node that has no backing KV
                        # unless we can safely slice owned KV (or a dict-KV descendant already backs it).
                        sliced_kv = None
                        sliced_pb = 0
                        if not self._pool_mode and cur.kv_payload is None:
                            if self._find_backing_kv(cur, mpos) is None:
                                sliced_kv = _slice_kv_payload(kv_payload, hi_tok, clone=True)
                                if sliced_kv is None:
                                    continue
                                sliced_pb = _bytes(sliced_kv)
                        mb = _bytes(mval)
                        need_extra = mb + sliced_pb
                        if self._budget == 0 or self.used + need_extra <= self._budget:
                            if sliced_kv is not None:
                                cur.kv_payload = sliced_kv
                                cur.payload_bytes = sliced_pb
                                self.used_payload_bytes += sliced_pb
                            cur.mark_states[mpos] = mval
                            cur.mark_bytes += mb
                            self.used_mark_bytes += mb
                            added += need_extra
                            del norm_marks[mpos]
                if added and cur.node_id in self._protected:
                    self._protected_bytes += added
                    self._demote_protected(keep_id=cur.node_id)
                cur = cur.parent

        if b_idx >= n_blocks:
            if kv_payload is not None:
                if node.kv_payload is None and not self.layer_shapes:
                    pb = _bytes(kv_payload)
                    if self._budget == 0 or self.used + pb <= self._budget:
                        node.kv_payload = kv_payload
                        node.payload_bytes = pb
                        self.used_payload_bytes += pb
                        if node.node_id in self._protected:
                            self._protected_bytes += pb
                            self._demote_protected(keep_id=node.node_id)
                    else:
                        _free_kv_payload(kv_payload)
                else:
                    # Existing node already owns its KV payload (or physical pools are used): free duplicate payload.
                    _free_kv_payload(kv_payload)
            _release_unused()
            self._touch_node(node)
            return node

        # Guard against an existing child colliding on hashes[b_idx].
        if hashes[b_idx] in node.children:
            self.collision_rejects += 1
            _release_unused()
            return None

        rem_blocks = n_blocks - b_idx
        rem_marks = {p: v for p, v in norm_marks.items() if p > b_idx * self.page_size}
        rem_mark_bytes = sum(_bytes(v) for v in rem_marks.values())
        payload_b = _bytes(kv_payload) if (kv_payload is not None and not self.layer_shapes) else 0

        # Pin the target parent chain BEFORE reserving/evicting so eviction can NEVER detach `node`!
        pinned_parent = node is not self.root
        if pinned_parent:
            self._pin_chain_to_root(node)
        try:
            kv_b = rem_blocks * self.page_bytes if self._pool_mode else 0
            if pages is not None:
                new_pages = list(pages[b_idx:n_blocks]) if len(pages) == n_blocks else list(pages[:rem_blocks])
                if any(p == DUMP_PAGE for p in new_pages):
                    raise ValueError("page 0 is reserved as the dump page and cannot be stored in the radix trie")
                if len(new_pages) != rem_blocks:
                    raise ValueError(f"expected {rem_blocks} pages for uncached suffix, got {len(new_pages)}")
                need_total = kv_b + payload_b + rem_mark_bytes
                if self._budget > 0 and need_total > self._budget:
                    _release_unused()
                    return None
                while self._budget > 0 and self.used + need_total > self._budget:
                    if not self._evict_one_leaf():
                        _release_unused()
                        return None
                if new_pages:
                    max_pid = max(new_pages)
                    for buf in self._buffers:
                        buf.ensure_page(max_pid)
                    if not pages_reserved:
                        self._step_ops.extend(new_pages)
            else:
                new_pages = self.reserve_pages(rem_blocks, extra_bytes=payload_b, extra_mark_bytes=rem_mark_bytes)
                if new_pages is None:
                    return None

            if node is not self.root and node.is_leaf:
                self._dequeue_leaf(node)

            seg = "protected" if promoted else "probation"
            leaf = RadixNode(
                node_id=self._next_id,
                parent=node,
                edge_tokens=arr[b_idx * self.page_size :].copy(),
                edge_hashes=tuple(hashes[b_idx:]),
                edge_media_keys=mkeys[b_idx:],
                pages=new_pages,
                kv_bytes=kv_b,
                mark_states=rem_marks,
                mark_bytes=rem_mark_bytes,
                kv_payload=kv_payload,
                payload_bytes=payload_b,
                segment=seg,
            )
            self._next_id += 1
            node.children[leaf.edge_hashes[0]] = leaf
            self.used_kv_bytes += kv_b
            self.used_payload_bytes += payload_b
            self.used_mark_bytes += rem_mark_bytes
            self._enqueue_leaf(leaf)
            _release_unused(keep=new_pages)
            return leaf
        finally:
            if pinned_parent:
                self._unpin_chain_to_root(node)
                # After unpinning parent, drop redundant ancestor KV on a single-child linear chain (1x W5 HBM).
                self._drop_superseded_linear_ancestor_payload(node)

    def _split_edge(self, child: RadixNode, split_blocks: int) -> RadixNode:
        """Split `parent -> child` at `split_blocks` into `parent -> mid -> child` with zero KV page copying."""
        parent = child.parent
        assert parent is not None
        was_leaf = child.is_leaf
        was_prob = child.node_id in self._probation
        was_prot = child.node_id in self._protected
        if was_leaf:
            self._dequeue_leaf(child)

        split_tok = split_blocks * self.page_size
        mid_depth = parent.depth_tokens + split_tok

        mid_marks = {p: v for p, v in child.mark_states.items() if p <= mid_depth}
        tail_marks = {p: v for p, v in child.mark_states.items() if p > mid_depth}
        mid_kv_bytes = split_blocks * self.page_bytes if self._pool_mode else 0
        tail_kv_bytes = (len(child.pages) - split_blocks) * self.page_bytes if self._pool_mode else 0

        mid_kv_payload = None
        mid_payload_bytes = 0
        if mid_marks and not self._pool_mode:
            # Clone sliced dict KV so `mid` owns independent storage (no dangling view into child on eviction).
            # For non-sliceable ArenaRows (Gemma4/Qwen2/3), do not leave unbacked marks on `mid`.
            mid_kv_payload = _slice_kv_payload(child.kv_payload, mid_depth, clone=True)
            if mid_kv_payload is not None:
                mid_payload_bytes = _bytes(mid_kv_payload)
                self.used_payload_bytes += mid_payload_bytes
            elif self._find_backing_kv(child, max(mid_marks)) is None:
                dropped_mb = sum(_bytes(v) for v in mid_marks.values())
                self.used_mark_bytes = max(0, self.used_mark_bytes - dropped_mb)
                mid_marks = {}

        mid_mark_bytes = sum(_bytes(v) for v in mid_marks.values())
        tail_mark_bytes = sum(_bytes(v) for v in tail_marks.values())

        mid = RadixNode(
            node_id=self._next_id,
            parent=parent,
            edge_tokens=child.edge_tokens[:split_tok].copy(),
            edge_hashes=child.edge_hashes[:split_blocks],
            edge_media_keys=child.edge_media_keys[:split_blocks],
            pages=child.pages[:split_blocks],
            kv_bytes=mid_kv_bytes,
            mark_states=mid_marks,
            mark_bytes=mid_mark_bytes,
            kv_payload=mid_kv_payload,
            payload_bytes=mid_payload_bytes,
            segment=child.segment,
        )
        self._next_id += 1
        mid.pin_count = child.pin_count

        child.parent = mid
        child.edge_tokens = child.edge_tokens[split_tok:].copy()
        child.edge_hashes = child.edge_hashes[split_blocks:]
        child.edge_media_keys = child.edge_media_keys[split_blocks:]
        child.pages = child.pages[split_blocks:]
        child.kv_bytes = tail_kv_bytes
        child.mark_states = tail_marks
        child.mark_bytes = tail_mark_bytes

        parent.children[mid.edge_hashes[0]] = mid
        mid.children[child.edge_hashes[0]] = child
        self.splits += 1

        if was_leaf and child.pin_count == 0:
            if was_prot:
                child.segment = "protected"
            elif was_prob:
                child.segment = "probation"
            self._enqueue_leaf(child)
        return mid

    # ---- Lockstep TP > 1 broadcast helpers ------------------------------------------------------

    def export_step_plan(
        self,
        page_table: Sequence[int] = (),
        write_pages: Sequence[int] = (),
        mark_slots: Sequence[int] = (),
    ) -> StepPlan:
        """Export and reset the chronological signed op-log for Rank-0 -> worker lockstep broadcast."""
        self._step_id += 1
        plan = StepPlan(
            ops=np.asarray(self._step_ops, dtype=np.int32),
            page_table=np.asarray(page_table, dtype=np.int32),
            write_pages=np.asarray(write_pages, dtype=np.int32),
            mark_slots=np.asarray(mark_slots, dtype=np.int32),
            step_id=self._step_id,
            reset=self._pending_reset,
        )
        self._step_ops.clear()
        self._pending_reset = False
        return plan

    def apply_step_plan(self, plan: StepPlan) -> None:
        """Replay Rank-0's exact chronological page ops on a TP worker rank atomically in O(len(ops))."""
        if plan.step_id > 0 and plan.step_id != self._step_id + 1:
            raise RuntimeError(
                f"TP rank StepPlan out of order: expected step_id={self._step_id + 1}, got {plan.step_id}"
            )
        staged_free = (
            list(range(self.max_pages, 0, -1))
            if (plan.reset and self._pool_mode and self.max_pages > 0)
            else ([] if plan.reset else list(self.free_pages))
        )
        staged_next = 1 if plan.reset else self._next_logical_page
        max_alloc = 0
        for op in plan.ops.tolist():
            op_i = int(op)
            if op_i == 0:
                raise ValueError("TP step plan contains invalid dump-page op 0")
            if op_i < 0:
                staged_free.append(-op_i)
            else:
                if self._pool_mode:
                    if not staged_free or staged_free[-1] != op_i:
                        raise RuntimeError(
                            f"TP rank free_pages desync: expected top={op_i}, got "
                            f"{staged_free[-1] if staged_free else 'empty'}"
                        )
                    staged_free.pop()
                else:
                    if staged_free and staged_free[-1] == op_i:
                        staged_free.pop()
                    elif op_i == staged_next:
                        staged_next += 1
                    else:
                        raise RuntimeError(
                            f"TP rank logical page desync: expected {staged_next} or stack top, got {op_i}"
                        )
                if op_i > max_alloc:
                    max_alloc = op_i
        if max_alloc > 0:
            for buf in self._buffers:
                buf.ensure_page(max_alloc)
        if plan.reset:
            self.clear()
            self._pending_reset = False
        self.free_pages = staged_free
        self._next_logical_page = staged_next
        if plan.step_id > 0:
            self._step_id = plan.step_id

    # ---- SessionCache-compatible surface for zero-friction Engine wiring ------------------------

    def mark(self, n_prefix: int, start: int = 0) -> int | None:
        if n_prefix < self.min_tokens:
            return None
        m = (n_prefix - self.margin) // self.stride * self.stride
        return m if start < m < n_prefix else None

    def marks(self, n_prefix: int, start: int = 0) -> tuple[int, ...]:
        if n_prefix < self.min_tokens:
            return ()
        m = self.mark(n_prefix, start)
        if m is None:
            return ()
        out = [m]
        prev = m - self.stride
        if prev > start:
            out.insert(0, prev)
        return tuple(out)

    def match(self, tokens, media_keys=None, precomputed_hashes=None) -> tuple[Entry | None, int]:
        """SessionCache-compatible match returning `(Entry | None, start_pos)`."""
        handle = self.match_and_pin(
            tokens,
            media_keys=media_keys,
            precomputed_hashes=precomputed_hashes,
            require_mark=True,
        )
        if handle.matched_tokens == 0 or handle.mark_node is None:
            return None, 0
        mnode = handle.mark_node
        self._release_pin_now(handle)
        pos = handle.mark_pos
        kv = self._find_backing_kv(mnode, pos)
        if kv is None:
            if not self._pool_mode:
                return None, 0
            kv = {"pages": list(handle.pages)}
        entry = Entry(list(tokens[:pos]), {pos: handle.mark_state}, kv)
        # Stable logical key so multiple requests hitting the same cached trunk share one resume group & K_pool!
        entry._radix_key = (mnode.node_id, pos)
        # Prune stale Entry IDs before recording active one so compat_entry_ids never leaks or aliases.
        if mnode.compat_entry_ids:
            mnode.compat_entry_ids &= self.pinned
        mnode.compat_entry_ids.add(id(entry))
        return entry, pos

    def insert(self, entry: Entry, parent: Entry | None = None, media_keys=None, precomputed_hashes=None) -> None:
        """SessionCache-compatible insert delegating to the Patricia trie."""
        if not entry.states:
            _free_kv_payload(entry.kv)
            return
        res = self.insert_prefix(
            entry.tokens,
            mark_states=entry.states,
            kv_payload=entry.kv,
            media_keys=media_keys,
            precomputed_hashes=precomputed_hashes,
            promoted=parent is not None,
        )
        if res is None:
            _free_kv_payload(entry.kv)
            return
        if res.compat_entry_ids:
            res.compat_entry_ids &= self.pinned
        res.compat_entry_ids.add(id(entry))

    def clear(self) -> None:
        """Drop every trie node and return all physical pages (1..max_pages) to the free list."""
        stack = list(self.root.children.values())
        while stack:
            n = stack.pop()
            _free_kv_payload(n.kv_payload)
            stack.extend(n.children.values())
        self.root.children.clear()
        self._probation.clear()
        self._protected.clear()
        self._protected_bytes = 0
        self._pending_unpins.clear()
        self.pinned.clear()
        self.used_kv_bytes = 0
        self.used_payload_bytes = 0
        self.used_mark_bytes = 0
        self._step_ops.clear()
        self._pending_reset = True
        self._next_logical_page = 1
        if self._pool_mode and self.max_pages > 0:
            self.free_pages = list(range(self.max_pages, 0, -1))
        else:
            self.free_pages = []

    def _count_nodes(self) -> int:
        total = 0
        stack = list(self.root.children.values())
        while stack:
            n = stack.pop()
            total += 1
            stack.extend(n.children.values())
        return total

    def stats(self) -> dict:
        return {
            "mode": "radix_arena",
            "mark_dtype": self.mark_dtype,
            "page_size": self.page_size,
            "nodes": self._count_nodes(),
            "entries": len(self._probation) + len(self._protected),
            "bytes": self.used,
            "kv_bytes": self.used_kv_bytes + self.used_payload_bytes,
            "mark_bytes": self.used_mark_bytes,
            "free_pages": len(self.free_pages),
            "max_pages": self.max_pages,
            "probation": len(self._probation),
            "protected": len(self._protected),
            "hits": self.hits,
            "misses": self.misses,
            "saved_tokens": self.saved_tokens,
            "evictions": self.evictions,
            "splits": self.splits,
            "collision_rejects": self.collision_rejects,
            "replaced": self.replaced,
            "returning": self.returning,
        }


# SPDX-License-Identifier: Apache-2.0
