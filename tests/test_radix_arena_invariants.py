"""Invariants and regression tests for RadixKVArena (compat mode, splits, bf16 marks, pins, StepPlan, collisions)."""
from __future__ import annotations

import math
import time

import numpy as np
import pytest
import torch

from flide.runtime import radix_arena as radix_arena_mod
from flide.runtime.radix_arena import RadixKVArena, StepPlan, hash_blocks
from flide.runtime.session import Entry


def _toks(base: int, n: int) -> list[int]:
    return list(range(base, base + n))


def _rand_toks(seed: int, n: int) -> list[int]:
    return np.random.default_rng(seed).integers(10, 4000, size=n, dtype=np.int32).tolist()


def test_b1_auto_budget_compat_mode_zero_host_ram_oom():
    t0 = time.perf_counter()
    arena = RadixKVArena(budget_bytes=0, page_size=64)
    arena.budget = 64 * 2**30
    elapsed = time.perf_counter() - t0
    assert elapsed < 0.25, f"auto budget took too long ({elapsed:.3f}s)"
    assert len(arena.free_pages) == 0
    assert arena.max_pages == 0


def test_b2_mid_edge_split_never_returns_pages_dict_or_corrupts_kv():
    arena = RadixKVArena(budget_bytes=1024 * 1024 * 1024, page_size=64)

    def make_kv(length: int):
        return {3: (torch.randn(length, 2, 8), torch.randn(length, 2, 8))}

    def make_state():
        return {"S": {0: torch.randn(4, 8, 8, dtype=torch.float32)}, "conv": {0: [torch.randn(8, 4)]}}

    # Insert p1 (3300 tokens, marks at 2816 and 3072).
    p1 = _toks(1000, 3300)
    arena.insert(Entry(p1, {2816: make_state(), 3072: make_state()}, make_kv(3300)))

    # Insert p2 sharing 2688 tokens, diverging mid-edge with mark at 2560 (lands on split mid node!) and 2816.
    p2 = p1[:2688] + _toks(90000, 412)
    arena.insert(Entry(p2, {2560: make_state(), 2816: make_state()}, make_kv(3100)))

    # Matching a third request sharing 2688 tokens MUST hit 2560 with real layer-3 KV (never {"pages": [...]}!).
    p3 = p1[:2688] + _toks(50000, 400)
    entry, start = arena.match(p3)
    assert start == 2560
    assert entry is not None
    assert 3 in entry.kv and "pages" not in entry.kv
    k3, v3 = entry.kv[3]
    assert k3.shape[0] >= 2560 and v3.shape[0] >= 2560


def test_b2_arena_rows_split_never_degrades_to_pages_dict():
    class _FakeRows:
        def __init__(self, nbytes: int):
            self.rows = [1, 2, 3]
            self.arena_bytes = nbytes
            self.freed = False

        def free(self):
            self.freed = True

    class _FakeStore:
        capacity = 64 * 2**20

    arena = RadixKVArena(budget_bytes=0, page_size=64)
    arena.attach(_FakeStore())
    p1 = _toks(100, 512)
    r1 = _FakeRows(4096)
    arena.insert(Entry(p1, {256: {}, 384: {}}, r1))

    # Duplicate insert must free the duplicate ArenaRows (B5)!
    r_dup = _FakeRows(4096)
    arena.insert(Entry(p1, {256: {}, 384: {}}, r_dup))
    assert r_dup.freed is True

    # Mid-edge split on ArenaRows must either return a real ArenaRows object or miss cleanly (never {"pages": [...]}!).
    p2 = p1[:256] + _toks(8000, 256)
    r2 = _FakeRows(4096)
    arena.insert(Entry(p2, {384: {}}, r2))
    hit, pos = arena.match(p1[:256] + _toks(9999, 256))
    if hit is not None:
        assert hasattr(hit.kv, "rows")


def test_b3_bf16_compression_works_on_real_qwen35_nested_state_dict():
    s0 = torch.randn(4, 16, 16, dtype=torch.float32)
    s1 = torch.randn(4, 16, 16, dtype=torch.float32)
    conv0 = [torch.randn(16, 4, dtype=torch.bfloat16) for _ in range(3)]
    qwen_state = {256: {"S": {0: s0, 1: s1}, "conv": {0: conv0}}}
    kv = {3: (torch.randn(512, 2, 8, dtype=torch.bfloat16), torch.randn(512, 2, 8, dtype=torch.bfloat16))}

    a_fp32 = RadixKVArena(budget_bytes=10**8, page_size=64, mark_dtype="fp32")
    a_bf16 = RadixKVArena(budget_bytes=10**8, page_size=64, mark_dtype="bf16")
    toks = _toks(1, 512)
    a_fp32.insert(Entry(toks, qwen_state, kv))
    a_bf16.insert(Entry(toks, qwen_state, kv))

    # Real Qwen3.5 nested S dicts must be compressed in bf16 (~2x smaller mark bytes, conv untouched).
    s_bytes_fp32 = s0.numel() * 4 + s1.numel() * 4
    s_bytes_bf16 = s0.numel() * 2 + s1.numel() * 2
    assert a_fp32.used_mark_bytes - a_bf16.used_mark_bytes == s_bytes_fp32 - s_bytes_bf16

    # Internal stored S tensors are bf16; match() restores them back to fp32 while leaving conv untouched!
    child = next(iter(a_bf16.root.children.values()))
    assert child.mark_states[256]["S"][0].dtype == torch.bfloat16
    assert child.mark_states[256]["S"][1].dtype == torch.bfloat16
    assert child.mark_states[256]["conv"][0][0].dtype == torch.bfloat16

    hit, pos = a_bf16.match(toks)
    assert pos == 256 and hit is not None
    assert hit.states[256]["S"][0].dtype == torch.float32
    assert hit.states[256]["S"][1].dtype == torch.float32
    assert hit.states[256]["conv"][0][0].dtype == torch.bfloat16


def test_b5_w5_growing_agent_keeps_1x_kv_payload_hbm():
    arena = RadixKVArena(budget_bytes=10**9, page_size=64, mark_dtype="fp32")
    base = _toks(1, 512)
    single_step_max_bytes = 0
    for step in range(1, 9):
        toks = base + _toks(10000, step * 256)
        L = len(toks)
        mark_pos = (L // 256) * 256 - 256 if L >= 512 else 256
        kv = {3: (torch.randn(L, 2, 16, dtype=torch.bfloat16), torch.randn(L, 2, 16, dtype=torch.bfloat16))}
        single_step_max_bytes = 2 * kv[3][0].numel() * 2
        st = {mark_pos: {"S": {0: torch.randn(2, 8, 8)}, "conv": {0: [torch.randn(8, 4)]}}}
        arena.insert(Entry(toks, st, kv), parent=None if step == 1 else object())

    # 8-step growing linear agent must hold ~1x KV payload bytes (not 5.5x-8x!).
    assert arena.used_payload_bytes <= int(1.05 * single_step_max_bytes), (
        f"expected ~1x KV payload ({single_step_max_bytes}), got {arena.used_payload_bytes}"
    )


def test_b8_precomputed_hashes_and_pinned_fresh_trunk():
    arena = RadixKVArena(budget_bytes=2048, page_size=64, page_bytes=256)
    toks = _toks(1, 256)
    pre_h = hash_blocks(toks, page_size=64)
    e = Entry(toks, {128: {"S": torch.zeros(2, 2)}}, None)
    arena.insert(e, precomputed_hashes=pre_h)
    arena.pinned.add(id(e))

    # Fill budget with other entries: pinned fresh trunk `e` MUST NOT be evicted!
    for i in range(20):
        other = Entry(_toks(10000 + i * 300, 256), {128: {"S": torch.zeros(2, 2)}}, None)
        arena.insert(other)

    hit, pos = arena.match(toks, precomputed_hashes=pre_h)
    assert pos == 128 and hit is not None


def test_sf1_step_plan_monotonic_step_id_and_clear_reset():
    r0 = RadixKVArena(budget_bytes=800, page_size=64, page_bytes=100, record_steps=True)
    r1 = RadixKVArena(budget_bytes=800, page_size=64, page_bytes=100)
    r0.insert_prefix(_toks(1, 128))
    sp1 = r0.export_step_plan()
    assert sp1.step_id == 1 and sp1.reset is False
    r1.apply_step_plan(sp1)
    assert r1.free_pages == r0.free_pages

    # Out-of-order step_id must be rejected cleanly.
    with pytest.raises(RuntimeError, match="out of order"):
        r1.apply_step_plan(StepPlan(np.empty(0, np.int32), np.empty(0, np.int32), np.empty(0, np.int32), np.empty(0, np.int32), step_id=5))

    # /flush_cache clear() must propagate reset=True to worker rank in lockstep.
    r0.clear()
    r0.insert_prefix(_toks(500, 64))
    sp2 = r0.export_step_plan()
    assert sp2.step_id == 2 and sp2.reset is True
    r1.apply_step_plan(sp2)
    assert r1.free_pages == r0.free_pages


def test_r2_block0_collision_preserves_live_res_pages_when_reserved_pages_passed():
    """R2(a): Forced block-0 hash collision with pages_reserved=True + reserved_pages NEVER frees live res_pages."""
    arena = RadixKVArena(budget_bytes=8 * 256, page_size=64, page_bytes=256)
    p_existing = _rand_toks(600, 64)
    n_existing = arena.insert_prefix(p_existing)
    assert n_existing is not None
    live_res_pages = list(n_existing.pages)   # [1]
    assert live_res_pages == [1]

    # Reserve 1 new page ([2]) for a second prefix that suffers a forced block-0 128-bit hash collision!
    new_reserved = arena.reserve_pages(1)
    assert new_reserved == [2]
    colliding_hash = n_existing.edge_hashes[0]
    p_other = _rand_toks(601, 128)   # different tokens at block 0, forced to reuse block 0's digest!
    forced_hashes = [colliding_hash, b"\xaa" * 16]

    res = arena.insert_prefix(
        p_other,
        pages=live_res_pages + new_reserved,   # [1, 2]: page 1 is pre-existing live, page 2 is newly reserved!
        precomputed_hashes=forced_hashes,
        pages_reserved=True,
        reserved_pages=new_reserved,
    )
    assert res is None
    assert arena.collision_rejects == 1
    # Page 1 (pre-existing live res_page) MUST NOT be freed; page 2 (newly reserved) MUST be returned!
    assert 1 not in arena.free_pages
    assert 2 in arena.free_pages
    assert len(arena.free_pages) == len(set(arena.free_pages)) == arena.max_pages - 1


def test_attach_layers_rolls_back_a_failed_pool_and_close_clears_kv(monkeypatch):
    real_zeros = torch.zeros
    made = []

    def zeros(*args, **kwargs):
        if made:
            raise RuntimeError("simulated OOM on the V pool")
        made.append(real_zeros(*args, **kwargs))
        return made[-1]

    arena = RadixKVArena(budget_bytes=4 * 16384, page_size=64, device="cpu", dtype=torch.bfloat16)
    monkeypatch.setattr(radix_arena_mod.torch, "zeros", zeros)
    with pytest.raises(RuntimeError, match="simulated OOM"):
        arena.attach_layers({0: ((2, 16), (2, 16))}, device="cpu", dtype=torch.bfloat16)
    assert len(made) == 1
    assert arena.K == {} and arena.V == {}


def test_insert_prefix_rejects_negative_and_oob_pages_and_releases_on_failure(monkeypatch):
    layers = {0: ((2, 8), (2, 8))}
    page_bytes = 64 * 2 * (2 * 8) * 2
    arena = RadixKVArena(
        budget_bytes=4 * page_bytes, page_size=64, layers=layers, device="cpu", dtype=torch.bfloat16
    )
    assert arena.max_pages == 4
    with pytest.raises(ValueError, match="dump page"):
        arena.insert_prefix(_toks(1, 64), pages=[-1])
    with pytest.raises(ValueError, match="max_pages=4"):
        arena.insert_prefix(_toks(1, 64), pages=[5])

    reserved = arena.reserve_pages(2)
    assert reserved == [1, 2]

    def _boom(_payload):
        raise RuntimeError("payload copy failed")

    monkeypatch.setattr(radix_arena_mod, "_own", _boom)
    with pytest.raises(RuntimeError, match="payload copy failed"):
        arena.insert_prefix(_toks(100, 128), pages=reserved, pages_reserved=True)
    assert 1 in arena.free_pages and 2 in arena.free_pages
    assert len(arena.free_pages) == len(set(arena.free_pages)) == 4
    arena.close()
    assert arena.K == {} and arena.V == {}


def test_linear_extension_without_kv_payload_preserves_parent_kv():
    arena = RadixKVArena(budget_bytes=4 * 1024 * 1024, page_size=64)
    p64 = _toks(10, 64)
    p128 = _toks(10, 128)
    kv64 = {0: (torch.ones(64, 2, 8), torch.full((64, 2, 8), 2.0))}
    mark64 = {64: {"h": torch.ones(2, 8)}}
    parent = arena.insert_prefix(p64, kv_payload=kv64, mark_states=mark64)
    assert parent is not None and parent.kv_payload is not None

    # Extending with kv_payload=None must NOT drop parent.kv_payload.
    child = arena.insert_prefix(p128, kv_payload=None)
    assert child is not None
    assert parent.kv_payload is not None
    assert arena._find_backing_kv(parent, 64) is not None

    # Short dict payload (fewer than parent.depth_tokens rows) must also preserve parent.kv_payload.
    p192 = _toks(10, 192)
    child.kv_payload = {0: (torch.zeros(32, 2, 8), torch.zeros(32, 2, 8))}
    arena._drop_superseded_linear_ancestor_payload(parent)
    assert parent.kv_payload is not None
    # Restore clean state check.
    arena.insert_prefix(p192, kv_payload=None)
    assert parent.kv_payload is not None


def _one_mark_entry(i: int) -> Entry:
    return Entry([i] * 256, {256: {"S": torch.ones(16)}}, {0: (torch.zeros(256, 2), torch.zeros(256, 2))})


def test_zero_budget_keeps_nothing():
    """An auto budget with too little room is 0, and a budget of 0 keeps nothing, as for the session cache."""
    arena = RadixKVArena(0, min_tokens=256)
    for i in range(64):
        arena.insert(_one_mark_entry(i))
    assert arena.used == 0
    assert arena.match([63] * 256 + [123] * 64)[1] == 0


def test_split_resumes_from_the_child_within_budget():
    """A shorter prefix ending inside an edge resumes from the child's KV: the split copies nothing past the budget."""
    def entry(n):
        return Entry([1] * n, {s: torch.ones(16) for s in (256, 512)}, {0: (torch.randn(n, 2), torch.randn(n, 2))})

    first = entry(768)
    arena = RadixKVArena(first.bytes)
    arena.insert(first)
    arena.insert(entry(640))
    assert arena.used <= arena.budget
    hit, start = arena.match([1] * 640)
    assert start == 512
    k, v = hit.kv[0]
    assert torch.equal(k[:512], first.kv[0][0][:512]) and torch.equal(v[:512], first.kv[0][1][:512])


def test_step_ops_kept_only_when_recorded():
    """The op log is for tensor parallel lockstep alone: one card keeps none, so it cannot grow with every save."""
    for record in (False, True):
        arena = RadixKVArena(8192, min_tokens=256, record_steps=record)
        for i in range(64):
            arena.insert(_one_mark_entry(i))
        assert arena.used <= arena.budget
        assert bool(arena._step_ops) == record


GDN, FULL = 2, 2   # linear-attention layers (a state S and three window pieces each) and full-attention layers


def _s(mark: int, layer: int) -> float:
    return layer + 1 + mark / 1024   # exact in bfloat16


def _positions(n: int) -> torch.Tensor:
    return torch.arange(n, dtype=torch.float32).to(torch.bfloat16)[:, None, None].expand(n, 2, 16)


def _carved(n: int, mark: int) -> Entry:
    """A prefix of n tokens with a mark, as qwen3_5's session graphs save it (`_sflat_entry`): the mark's states S
    (float32) and convolution windows and the keys and values of the whole prefix as views of one allocation, each
    256-byte aligned. A position's keys hold the position and its values minus it."""
    specs = [((4, 16, 16), torch.float32)] * GDN + [((32, 4), torch.bfloat16)] * 3 * GDN \
        + [((n, 2, 16), torch.bfloat16)] * 2 * FULL
    sizes = [math.prod(shape) * dtype.itemsize for shape, dtype in specs]
    starts = [sum((b + 255) // 256 * 256 for b in sizes[:i]) for i in range(len(sizes))]
    mem = torch.zeros(starts[-1] + sizes[-1], dtype=torch.uint8)
    ts = [mem[a: a + b].view(dtype).view(shape) for (shape, dtype), a, b in zip(specs, starts, sizes)]
    S, conv, kv = ts[:GDN], ts[GDN: 4 * GDN], ts[4 * GDN:]
    for i in range(GDN):
        S[i].fill_(_s(mark, i))
        for j in range(3):
            conv[3 * i + j].fill_(i + j)
    for i in range(FULL):
        kv[2 * i].copy_(_positions(n))
        kv[2 * i + 1].copy_(-_positions(n))
    states = {"S": {i: S[i] for i in range(GDN)}, "conv": {i: conv[3 * i: 3 * i + 3] for i in range(GDN)}}
    return Entry(_toks(7, n), {mark: states}, {i: (kv[2 * i], kv[2 * i + 1]) for i in range(FULL)})


def _tensors(x):
    if isinstance(x, torch.Tensor):
        yield x
    elif isinstance(x, (dict, list, tuple)):
        for v in (x.values() if isinstance(x, dict) else x):
            yield from _tensors(v)


def _held(arena: RadixKVArena) -> tuple[int, int]:
    """Bytes of the allocations the trie's marks and keys and values hold, each counted once, and how many tensors."""
    got, n = {}, 0
    stack = list(arena.root.children.values())
    while stack:
        node = stack.pop()
        for t in _tensors((node.mark_states, node.kv_payload)):
            s = t.untyped_storage()
            got[(s.device, s.data_ptr())] = s.nbytes()
            n += 1
        stack.extend(node.children.values())
    return sum(got.values()), n


def _check_resume(hit, start: int, mark: int, n: int) -> None:
    """A resume from `mark` reads the states saved there and the keys and values of its first n positions."""
    assert start == mark and hit is not None
    st = hit.states[mark]
    assert all(torch.equal(st["S"][i], torch.full((4, 16, 16), _s(mark, i))) for i in range(GDN))
    assert all(torch.equal(st["conv"][i][j], torch.full((32, 4), float(i + j), dtype=torch.bfloat16))
               for i in range(GDN) for j in range(3))
    assert all(torch.equal(hit.kv[i][0][:n], _positions(n)) and torch.equal(hit.kv[i][1][:n], -_positions(n))
               for i in range(FULL))


@pytest.mark.parametrize("mark_dtype", ["fp32", "bf16"])
def test_a_kept_mark_holds_only_what_it_counts(mark_dtype):
    """A session save's states, windows and keys and values are one allocation: the trie keeps marks without their
    keys and values (a growing session drops its earlier prefix's copy; a mark on a cached prefix comes with a copy it
    drops), and in bf16 S apart from its windows, and holds no more memory than it counts (third 12-16 audit)."""
    arena = RadixKVArena(10**9, mark_dtype=mark_dtype)
    arena.insert(_carved(1024, 512))
    arena.insert(_carved(2048, 1536), parent=object())   # the same session grown
    held, n = _held(arena)
    assert held - arena.used < 256 * n, f"holds {held} bytes, counts {arena.used}"
    _check_resume(*arena.match(_toks(7, 1100)), 512, 512)

    arena = RadixKVArena(10**9, mark_dtype=mark_dtype)
    arena.insert(_carved(1024, 512))
    arena.insert(_carved(1024, 768))   # a new mark on the cached prefix
    held, n = _held(arena)
    assert held - arena.used < 256 * n, f"holds {held} bytes, counts {arena.used}"
    _check_resume(*arena.match(_toks(7, 1024) + [3] * 100), 768, 1024)


def test_a_failed_copy_leaves_the_trie_as_it_was(monkeypatch):
    """The trie copies a new prefix's keys and values once it has made room for them: a copy that fails (out of memory)
    leaves it as it was, its reserved pages given back."""
    arena = RadixKVArena(10**9)
    arena.insert(_carved(1024, 512))
    before = (arena.used, arena._count_nodes(), len(arena._probation) + len(arena._protected))
    own = radix_arena_mod._own

    def failing(x):
        if isinstance(x, dict) and x and all(isinstance(v, tuple) for v in x.values()):
            raise RuntimeError("out of memory")
        return own(x)

    monkeypatch.setattr(radix_arena_mod, "_own", failing)
    with pytest.raises(RuntimeError, match="out of memory"):
        arena.insert(_carved(2048, 1536), parent=object())
    assert (arena.used, arena._count_nodes(), len(arena._probation) + len(arena._protected)) == before
    assert len(arena.free_pages) == 16
    monkeypatch.setattr(radix_arena_mod, "_own", own)
    arena.insert(_carved(2048, 1536), parent=object())
    held, n = _held(arena)
    assert arena._count_nodes() == 2 and held - arena.used < 256 * n
    _check_resume(*arena.match(_toks(7, 1100)), 512, 512)

# SPDX-License-Identifier: Apache-2.0
