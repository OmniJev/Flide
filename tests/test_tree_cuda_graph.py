"""Tests for static prefix-tree CUDA-graph staging, VMM binding, HBM budgeting, and fallback contracts."""
from __future__ import annotations

import ast
import inspect
import textwrap
import types

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from flide.backbones.qwen35.decoder import Qwen35
from flide.backbones.qwen35.graphs import (
    TREE_FALLBACK_PAGES,
    TREE_FLAT_LEVELS,
    TREE_LADDER,
    TREE_MAX_LEVELS,
    TREE_MAX_RESUMES,
    TREE_MAX_SLOTS,
    TREE_MAX_SNAPS,
    TREE_SPAN_ROWS,
    TREE_TOTAL_SLOTS,
    RequestGraphs,
    _tree_chunks_cap,
)
from flide.formats.base import Plan, Read
from flide.kernels.gdn_tree import gdn_tree_forward_ref, gdn_tree_level_static
from flide.runtime.engine import Engine
from flide.runtime.radix_arena import RadixKVArena
from flide.runtime.tree_plan import TreeRequest, build_tree_plan


def _toks(seed: int, n: int) -> list[int]:
    return np.random.default_rng(seed).integers(10, 4000, size=n, dtype=np.int32).tolist()


def _make_tiny_graphs_stub(with_media: bool = True) -> tuple[RequestGraphs, object]:
    """Construct a minimal CPU RequestGraphs object without invoking CUDA-only __init__."""
    D_hidden, n_kv, head_dim = 32, 2, 16
    kd, vd, nv = 16, 16, 2
    g = RequestGraphs.__new__(RequestGraphs)
    lin_attn = types.SimpleNamespace(
        key_dim=kd, value_dim=vd, num_k_heads=2, num_v_heads=nv,
        head_k_dim=8, head_v_dim=8,
        A_log=torch.zeros(nv), dt_bias=torch.zeros(nv),
    )
    layer0 = types.SimpleNamespace(linear_attn=lin_attn)
    layer1 = types.SimpleNamespace(self_attn=types.SimpleNamespace(head_dim=head_dim, scaling=head_dim ** -0.5))
    bb = types.SimpleNamespace(
        layers=[layer0, layer1],
        layer_types=["linear_attention", "full_attention"],
        config=types.SimpleNamespace(hidden_size=D_hidden, head_dim=head_dim),
        _w=[{}, {"heads": (4, n_kv)}],
        device=torch.device("cpu"),
        dtype=torch.float32,
        float32_residual=False,
        midloop=None,
    )
    g.bb = bb
    g.lm = types.SimpleNamespace()
    g.device = torch.device("cpu")
    g.dtype = torch.float32
    g.media = with_media
    g.graphs = {}
    g.failed = set()
    g._tree = None
    g._tree_arena = None
    g._tree_ladder = TREE_LADDER
    g._tree_ready = False
    return g, bb


def test_tree_buffers_lazy_zero_alloc_and_vmm_pool_binding():
    g, bb = _make_tiny_graphs_stub(with_media=False)
    # Default path (--experimental-prefix-tree OFF) allocates zero tree buffers.
    assert g._tree is None
    assert g._tree_ready is False
    assert g._tree_ladder == TREE_LADDER

    # Attach RadixKVArena with static paged pools (layer 1 is full_attention: [n_kv=2, head_dim=16]).
    arena = RadixKVArena(
        budget_bytes=2 * 1024 * 1024,
        page_size=64,
        layers={1: ((2, 16), (2, 16))},
        device="cpu",
        dtype=torch.float32,
        use_vmm=False,
    )
    assert 1 in arena.k_pools and 1 in arena.v_pools

    tb = g._tree_buffers(arena=arena)
    assert tb["using_arena_pools"] is True
    # Fixed virtual base pointers bound directly without copying!
    assert tb["k_pools"][1].data_ptr() == arena.k_pools[1].data_ptr()
    assert tb["v_pools"][1].data_ptr() == arena.v_pools[1].data_ptr()
    assert tb["tree_ids"].shape == (TREE_LADDER[-1],)
    assert tb["tree_pos3"].shape == (3 * TREE_LADDER[-1],)
    assert tb["tree_ranges"].shape == (TREE_SPAN_ROWS * TREE_LADDER[-1],)
    assert tb["tree_src"].shape == (3 * TREE_LADDER[-1],)
    assert tb["tree_kv_write_idx"].shape == (TREE_LADDER[-1],)
    assert tb["gdn_cu"].shape == (TREE_TOTAL_SLOTS + 1,)
    assert tb["gdn_h0"].shape == (TREE_TOTAL_SLOTS - TREE_FLAT_LEVELS[0],)
    assert tb["gdn_resume_idx"].shape == (TREE_FLAT_LEVELS[0],)
    assert tb["h_resume"][0].shape == (TREE_MAX_RESUMES + 1, 2, 8, 8)
    assert tb["snap_buf"][0].shape == (TREE_MAX_SNAPS, 2, 8, 8)
    assert tb["h_buf"] is None and tb["gdn_o_buf"] is None   # zero per-layer scratch HBM on GPU!
    assert tb["lvl_cu"].shape == (TREE_MAX_LEVELS, TREE_MAX_SLOTS + 1)
    assert tb["lvl_pos_starts"].shape == (TREE_MAX_LEVELS, TREE_MAX_SLOTS)
    assert tb["lvl_parent_slots"].shape == (TREE_MAX_LEVELS, TREE_MAX_SLOTS)
    assert tb["lvl_write_slots"].shape == (TREE_MAX_LEVELS, TREE_MAX_SLOTS)
    assert tb["lvl_n_slots"].shape == (TREE_MAX_LEVELS,)

    # Rebinding a new arena with different pool pointers invalidates stale tree graphs only.
    g.graphs[("tree", 256)] = object()
    g.graphs[("flat", 256)] = object()
    arena2 = RadixKVArena(
        budget_bytes=2 * 1024 * 1024,
        page_size=64,
        layers={1: ((2, 16), (2, 16))},
        device="cpu",
        dtype=torch.float32,
        use_vmm=False,
    )
    g.attach_tree_arena(arena2)
    assert tb["k_pools"][1].data_ptr() == arena2.k_pools[1].data_ptr()
    assert ("tree", 256) not in g.graphs
    assert ("flat", 256) in g.graphs   # default flat graphs untouched!


def test_tree_graph_body_has_zero_item_cpu_or_vmm_calls():
    """AST-level proof that graph-captured tree methods contain zero .item() / .cpu() / VMM commit calls."""
    forbidden_attrs = {"item", "cpu", "ensure_page", "ensure_pages_committed", "cuMemMap", "cuMemCreate"}

    for fn in (RequestGraphs._tree_body, RequestGraphs._attn_tree_static):
        src = textwrap.dedent(inspect.getsource(fn))
        tree = ast.parse(src)
        found = {
            node.attr
            for node in ast.walk(tree)
            if isinstance(node, ast.Attribute) and node.attr in forbidden_attrs
        }
        assert not found, f"{fn.__name__} contains graph-unsafe calls: {found}"

    # For _gdn_tree_static & gdn_tree_level_static, locate the `is_cuda` branch specifically and scan it plus
    # any pre-branch/post-branch statements that also execute during CUDA graph capture.
    def _mentions_is_cuda(expr: ast.AST) -> bool:
        return any(isinstance(n, ast.Attribute) and n.attr == "is_cuda" for n in ast.walk(expr))

    for fn in (RequestGraphs._gdn_tree_static, gdn_tree_level_static):
        src = textwrap.dedent(inspect.getsource(fn))
        tree = ast.parse(src)
        func_def = tree.body[0]
        cuda_idx = next(
            (idx for idx, s in enumerate(func_def.body) if isinstance(s, ast.If) and _mentions_is_cuda(s.test)),
            None,
        )
        assert cuda_idx is not None, f"{fn.__name__} missing `is_cuda` branch"
        cuda_if = func_def.body[cuda_idx]
        stmts_to_scan = list(func_def.body[:cuda_idx]) + list(cuda_if.body)
        # If the CUDA branch does not return early, statements after the if/else also run during CUDA capture.
        if not (cuda_if.body and isinstance(cuda_if.body[-1], ast.Return)):
            stmts_to_scan.extend(func_def.body[cuda_idx + 1 :])
        for node in ast.walk(ast.Module(body=stmts_to_scan, type_ignores=[])):
            if isinstance(node, ast.Attribute) and node.attr in forbidden_attrs:
                raise AssertionError(f"{fn.__name__} CUDA path contains graph-unsafe .{node.attr}()")


def test_stage_tree_commits_vmm_before_replay_and_protects_cached_pages_with_dump_page_0():
    """Verify ensure_pages_committed runs pre-replay, kv_write_idx=0 protects cached pages, and spans shift cleanly."""
    g, _ = _make_tiny_graphs_stub(with_media=False)
    arena = RadixKVArena(
        budget_bytes=2 * 1024 * 1024,
        page_size=64,
        layers={1: ((2, 16), (2, 16))},
        device="cpu",
        dtype=torch.float32,
        use_vmm=False,
    )
    committed_calls: list[list[int]] = []
    orig_ensure = arena.ensure_pages_committed

    def spy_ensure(pids):
        committed_calls.append(list(pids) if not isinstance(pids, int) else [pids])
        return orig_ensure(pids)

    arena.ensure_pages_committed = spy_ensure

    # Reserve page 1 as a cached prefix page and fill it with distinctive sentinel values!
    cached_pages = arena.reserve_pages(1)
    assert cached_pages == [1]
    cached_k_sentinel = torch.full((64, 2, 16), 7.25)
    cached_v_sentinel = torch.full((64, 2, 16), -3.5)
    arena.k_pools[1][64:128].copy_(cached_k_sentinel)
    arena.v_pools[1][64:128].copy_(cached_v_sentinel)

    # Build a 2-request tree resuming from cached page 1 (64 tokens) with a shared 64-token live trunk (save node!) + leaves.
    cached_toks = _toks(1, 64)
    shared_live = _toks(2, 64)
    reqs = [
        TreeRequest(prefix=cached_toks + shared_live, suffixes=[_toks(3, 12)], start=64, cached_pages=cached_pages),
        TreeRequest(prefix=cached_toks + shared_live, suffixes=[_toks(4, 10)], start=64, cached_pages=cached_pages),
    ]
    plan = build_tree_plan(reqs, page_size=64, max_depth=3)
    T = 256
    fake_entry = types.SimpleNamespace(
        states={64: {"S": {0: torch.zeros(2, 8, 8)}, "conv": {0: [torch.zeros(16, 4), torch.zeros(16, 4), torch.zeros(16, 4)]}}},
        kv={"pages": list(cached_pages)},
    )
    resumes = {0: (fake_entry, 64)}

    stage_info = g._stage_tree_host(plan, T, arena=arena, resumes=resumes, save_nodes=[0])
    assert stage_info is not None
    tb = g._tree

    # 1. ensure_pages_committed MUST have been called BEFORE replay with both cached read page (1) and new write page (2)!
    assert len(committed_calls) == 1
    assert 1 in committed_calls[0]
    new_write_pages = stage_info["save_meta"][0]["live_pages"]
    assert new_write_pages == [2]
    assert 2 in committed_calls[0]

    # 2. kv_write_idx: saved trunk tokens [0..64) write to physical page 2 (rows 128..191),
    #    ALL branch & padding tokens [64..256) write to index 0 (dump page 0)!
    kvw = tb["tree_kv_write_idx"][:T]
    assert kvw[:64].tolist() == list(range(128, 192))
    assert (kvw[64:] == 0).all()

    # 3. Simulate the captured graph's index_copy_ into k_pool/v_pool: cached page 1 MUST remain 100% untouched!
    k_new = torch.arange(T * 2 * 16, dtype=torch.float32).view(T, 2, 16)
    v_new = -k_new
    tb["k_pools"][1].index_copy_(0, kvw, k_new)
    tb["v_pools"][1].index_copy_(0, kvw, v_new)
    assert torch.equal(arena.k_pools[1][64:128], cached_k_sentinel)
    assert torch.equal(arena.v_pools[1][64:128], cached_v_sentinel)
    assert torch.equal(arena.k_pools[1][128:192], k_new[:64])
    assert torch.equal(arena.v_pools[1][128:192], v_new[:64])

    # 4. Verify uncached 3-span plan shifts cleanly into Spans 1..3 leaving paged Span 0 [0, 0)!
    plan_uncached = build_tree_plan(
        [
            TreeRequest(prefix=_toks(10, 64) + _toks(11, 16), suffixes=[_toks(12, 8)]),
            TreeRequest(prefix=_toks(10, 64) + _toks(13, 16), suffixes=[_toks(14, 8)]),
        ],
        page_size=64,
        max_depth=3,
    )
    assert plan_uncached.has_cached_span0 is False
    g._stage_tree_host(plan_uncached, T, arena=arena)
    ranges_view = tb["tree_ranges"][: TREE_SPAN_ROWS * T].view(TREE_SPAN_ROWS, T)
    assert ranges_view.is_contiguous() and ranges_view.stride() == (T, 1)
    assert (ranges_view[0:2, :T] == 0).all()   # paged Span 0 is empty!
    assert torch.equal(ranges_view[2:8, : plan_uncached.packed_tokens], torch.as_tensor(plan_uncached.key_ranges))
    assert (ranges_view[:, plan_uncached.packed_tokens : T] == 0).all()   # padding has empty spans!


def test_run_tree_fallback_conditions_for_oversized_noncausal_and_midloop():
    g, bb = _make_tiny_graphs_stub(with_media=False)
    calls = []
    bb.forward_tree = lambda plan, **kw: (calls.append((plan.packed_tokens, kw)), (torch.zeros(1, 32), {}))[1]

    # 1. T > max(TREE_LADDER) -> _tree_fits_graph returns None and run_tree falls back to eager forward_tree.
    plan_ok = build_tree_plan([TreeRequest(prefix=_toks(1, 64), suffixes=[_toks(2, 8)])], page_size=64)
    assert g._tree_fits_graph(plan_ok) == 256

    plan_big = types.SimpleNamespace(
        packed_tokens=TREE_LADDER[-1] + 1, page_size=64, attention="causal",
        levels=[], num_state_slots=1, page_table=np.empty(0, np.int32),
        branch_read_pos=[[0]], key_ranges=np.zeros((6, 1), np.int32), has_cached_span0=False,
    )
    assert g._tree_fits_graph(plan_big) is None
    g.run_tree(plan_big)
    assert len(calls) == 1

    # 2. Non-causal attention -> returns None.
    plan_nc = types.SimpleNamespace(**{**plan_big.__dict__, "packed_tokens": 128, "attention": "blocks"})
    assert g._tree_fits_graph(plan_nc) is None

    # 3. Midloop active -> returns None.
    bb.midloop = (2, [(0, 1)])
    assert g._tree_fits_graph(plan_ok) is None


def test_b1_tree_src_ranges_pos3_contiguous_views_for_small_rung():
    """B1: At T=256 < T_max, 1D-backed tree_src, tree_ranges, and tree_pos3 views are contiguous with stride (T, 1)."""
    g, _ = _make_tiny_graphs_stub(with_media=False)
    plan = build_tree_plan(
        [
            TreeRequest(prefix=_toks(1, 64) + _toks(2, 16), suffixes=[_toks(3, 8)]),
            TreeRequest(prefix=_toks(1, 64) + _toks(4, 16), suffixes=[_toks(5, 8)]),
        ],
        page_size=64,
        max_depth=3,
    )
    T = 256
    assert T < TREE_LADDER[-1]
    stage_info = g._stage_tree_host(plan, T)
    assert stage_info is not None
    tb = g._tree

    src_view = tb["tree_src"][: 3 * T].view(3, T)
    ranges_view = tb["tree_ranges"][: TREE_SPAN_ROWS * T].view(TREE_SPAN_ROWS, T)
    pos3_view = tb["tree_pos3"][: 3 * T].view(3, 1, T)
    C = _tree_chunks_cap(T)
    chunks_view = tb["gdn_chunks"][: 2 * C].view(C, 2)

    assert src_view.is_contiguous() and src_view.stride() == (T, 1)
    assert ranges_view.is_contiguous() and ranges_view.stride() == (T, 1)
    assert pos3_view.is_contiguous()
    assert chunks_view.is_contiguous() and chunks_view.stride() == (2, 1)

    # Verify conv1d taps 1, 2, 3 are all populated cleanly at token 5 (inside L0 root [0..64)).
    assert src_view[0, 5].item() == 4
    assert src_view[1, 5].item() == 3
    assert src_view[2, 5].item() == 2
    # And across L0 -> L1 boundary (token 64's predecessors are 63, 62, 61!).
    assert src_view[0, 64].item() == 63
    assert src_view[1, 64].item() == 62
    assert src_view[2, 64].item() == 61


def test_b2_tree_buffers_hbm_budget_under_limits_for_qwen35_9b_and_27b():
    """B2: Verify _tree_buffers static GPU HBM stays < 3.5 GiB on Qwen3.5-9B and < 8.0 GiB on Qwen3.5-27B."""
    assert TREE_MAX_RESUMES == 16
    assert TREE_MAX_SNAPS == 16

    def _estimate_tree_buffer_bytes(
        n_gdn: int, n_attn: int, hidden: int, nv: int, hk: int, hv: int, kd: int, vd: int, nkv: int, hd: int,
        using_arena: bool,
    ) -> int:
        T_max = max(TREE_LADDER)
        C_max = _tree_chunks_cap(T_max)
        cd = 2 * kd + vd
        dt_b = 2  # bfloat16
        total = 0
        # Global static staging tensors
        total += T_max * 8                           # tree_ids
        total += T_max * hidden * dt_b               # conservative embedding staging headroom
        total += 3 * T_max * 8                       # tree_pos3
        total += TREE_SPAN_ROWS * T_max * 4          # tree_ranges
        total += 2048 * 4                            # tree_page_table
        total += T_max * 8                           # tree_kv_write_idx
        total += 512 * 8                             # tree_reads
        total += 3 * T_max * 4                       # tree_src
        total += (TREE_TOTAL_SLOTS + 1) * 4          # gdn_cu
        total += 2 * C_max * 4                       # gdn_chunks
        total += (TREE_TOTAL_SLOTS - TREE_FLAT_LEVELS[0]) * 4  # gdn_h0
        total += TREE_FLAT_LEVELS[0] * 4             # gdn_resume_idx
        total += 512 * hidden * dt_b                 # tree_out
        # Compact per-layer GDN resume & snapshot buffers (NO per-layer h_buf or gdn_o_buf on CUDA!)
        total += n_gdn * (TREE_MAX_RESUMES + 1) * nv * hk * hv * 4     # h_resume[i] fp32
        total += n_gdn * (4 * TREE_MAX_RESUMES + 1) * cd * dt_b        # conv_saved[i]
        total += n_gdn * TREE_MAX_SNAPS * nv * hk * hv * 4             # snap_buf[i] fp32
        total += n_gdn * TREE_MAX_SNAPS * 4 * cd * dt_b                # snap_conv_out[i]
        if not using_arena:
            total += n_attn * 2 * (TREE_FALLBACK_PAGES + 1) * 64 * nkv * hd * dt_b
        return total

    # Qwen3.5-9B: 24 GDN (nv=32, hk=128, hv=128, kd=2048, vd=4096) + 8 Attn (nkv=4, hd=256), hidden=4096
    b9_vmm = _estimate_tree_buffer_bytes(24, 8, 4096, 32, 128, 128, 2048, 4096, 4, 256, using_arena=True)
    b9_fb = _estimate_tree_buffer_bytes(24, 8, 4096, 32, 128, 128, 2048, 4096, 4, 256, using_arena=False)
    assert b9_vmm < 2.0 * 2**30, f"9B VMM tree buffers too large: {b9_vmm / 2**30:.2f} GiB"
    assert b9_fb < 3.5 * 2**30, f"9B fallback tree buffers too large: {b9_fb / 2**30:.2f} GiB"

    # Qwen3.5-27B: 48 GDN (nv=48, hk=128, hv=128, kd=2048, vd=6144) + 16 Attn (nkv=4, hd=256), hidden=5120
    b27_vmm = _estimate_tree_buffer_bytes(48, 16, 5120, 48, 128, 128, 2048, 6144, 4, 256, using_arena=True)
    b27_fb = _estimate_tree_buffer_bytes(48, 16, 5120, 48, 128, 128, 2048, 6144, 4, 256, using_arena=False)
    assert b27_vmm < 5.5 * 2**30, f"27B VMM tree buffers too large: {b27_vmm / 2**30:.2f} GiB"
    assert b27_fb < 8.0 * 2**30, f"27B fallback tree buffers too large: {b27_fb / 2**30:.2f} GiB"


def test_b3_fallback_pool_overflow_returns_none_cleanly():
    """B3: Staging > TREE_FALLBACK_PAGES cached pages in compat mode returns None (eager fallback) without raising."""
    g, _ = _make_tiny_graphs_stub(with_media=False)
    # 9 requests x 64 cached pages = 576 > TREE_FALLBACK_PAGES (512)!
    reqs = []
    pg_cursor = 1
    for i in range(9):
        cpages = tuple(range(pg_cursor, pg_cursor + 64))
        pg_cursor += 64
        reqs.append(
            TreeRequest(
                prefix=_toks(100 + i, 64 * 64 + 8),
                suffixes=[_toks(200 + i, 4)],
                start=64 * 64,
                cached_pages=cpages,
            )
        )
    plan = build_tree_plan(reqs, page_size=64, max_depth=3)
    assert int(plan.page_table.max()) == 576 > TREE_FALLBACK_PAGES
    assert g._stage_tree_host(plan, 256, arena=None, resumes=None, save_nodes=()) is None

    # Also test exact boundary: cached max page == 512 + 1 save page (513 > 512) returns None,
    # while cached max page == 511 + 1 save page (512 <= 512) succeeds!
    p_over = build_tree_plan(
        [TreeRequest(prefix=_toks(300, 128), suffixes=[_toks(301, 4)], start=64, cached_pages=(512,))],
        page_size=64,
    )
    assert g._stage_tree_host(p_over, 256, arena=None, resumes=None, save_nodes=[0]) is None

    p_exact = build_tree_plan(
        [TreeRequest(prefix=_toks(302, 128), suffixes=[_toks(303, 4)], start=64, cached_pages=(511,))],
        page_size=64,
    )
    st_ok = g._stage_tree_host(p_exact, 256, arena=None, resumes=None, save_nodes=[0])
    assert st_ok is not None
    assert st_ok["save_meta"][0]["live_pages"] == [512]


def test_b4_multi_save_nodes_tight_budget_zero_double_free_and_zero_leak():
    """B4: 2-level save nodes (nid=0, nid=1) under tight budget where nid=1 fails insert_prefix never double-free or leak."""
    # Layer 1 full_attention: [2, 16] float32 -> K+V per page = 64 * 2 * (2*16) * 4 = 16,384 bytes/page.
    page_b = 64 * 2 * (2 * 16) * 4
    # Budget holds 3 pages (max_pages=3), so reserving 2 pages (nid=0) + 1 page (nid=1) succeeds at stage time,
    # then adding GDN mark bytes pushes nid=1 over budget during insert_prefix!
    arena = RadixKVArena(
        budget_bytes=3 * page_b,
        page_size=64,
        layers={1: ((2, 16), (2, 16))},
        device="cpu",
        dtype=torch.float32,
        use_vmm=False,
    )
    assert arena.max_pages == 3

    g, _ = _make_tiny_graphs_stub(with_media=False)
    l0 = _toks(500, 128)   # 2 pages
    l1 = _toks(501, 64)    # 1 page (total 3 pages)
    reqs = [
        TreeRequest(prefix=l0 + l1, suffixes=[_toks(510, 8)]),
        TreeRequest(prefix=l0 + l1, suffixes=[_toks(511, 8)]),
        TreeRequest(prefix=l0 + _toks(502, 64), suffixes=[_toks(512, 8)]),
    ]
    plan = build_tree_plan(reqs, page_size=64, max_depth=3)
    # Find L0 node (depth 0, 128 tokens) and L1 child node (depth 1, 64 tokens -> end_pos=192).
    nid0 = next(nd.node_id for nd in plan.nodes if not nd.is_leaf and nd.depth == 0)
    nid1 = next(nd.node_id for nd in plan.nodes if not nd.is_leaf and nd.depth == 1 and 0 in nd.request_indices)

    stage_info = g._stage_tree_host(plan, 512, arena=arena, resumes=None, save_nodes=[nid1, nid0])
    assert stage_info is not None
    # Topological ordering put nid0 (2 pages) before nid1 (1 extra page), consuming all 3 free pages.
    assert len(arena.free_pages) == 0
    saved_out = g._extract_tree_saves(stage_info)

    # Inject a large mark on nid1 so nid0 fits in budget (2 pages + tiny mark) while nid1 exceeds budget!
    big_mark = torch.zeros(page_b // 4, dtype=torch.float32)  # 1 full page worth of mark bytes!
    saved_out[nid0]["states"] = {128: {"S": {0: torch.zeros(2, 2, dtype=torch.float32)}, "conv": {}}}
    saved_out[nid1]["states"] = {192: {"S": {0: big_mark}, "conv": {}}}

    # Commit in topological order (exactly as Engine._run_tree does).
    n0 = arena.insert_prefix(l0, pages=saved_out[nid0]["kv"]["pages"], mark_states=saved_out[nid0]["states"], pages_reserved=True)
    assert n0 is not None
    arena._pin_chain_to_root(n0)
    try:
        n1 = arena.insert_prefix(l0 + l1, pages=saved_out[nid1]["kv"]["pages"], mark_states=saved_out[nid1]["states"], pages_reserved=True)
        assert n1 is None   # rejected by budget!
    finally:
        arena._unpin_chain_to_root(n0)

    # Walk EVERY live node in the trie to collect all live physical pages.
    live_pages: list[int] = []
    stack = list(arena.root.children.values())
    while stack:
        cur = stack.pop()
        live_pages.extend(cur.pages)
        stack.extend(cur.children.values())

    assert len(live_pages) == len(set(live_pages)) == 2
    assert len(arena.free_pages) == len(set(arena.free_pages)) == 1
    assert set(arena.free_pages) & set(live_pages) == set()
    assert len(arena.free_pages) + len(live_pages) == arena.max_pages


def test_s3_gdn_tree_static_uses_tensorcore_gdn_flat_and_stages_valid_chunks():
    """S3: CUDA path of _gdn_tree_static calls TensorCore chunked gdn.flat and stages valid monotonic cu/chunks/h0."""
    src = textwrap.dedent(inspect.getsource(RequestGraphs._gdn_tree_static))
    assert "gdn.flat(" in src, "_gdn_tree_static must invoke TensorCore chunked gdn.flat on CUDA!"

    g, _ = _make_tiny_graphs_stub(with_media=False)
    rubric = _toks(80, 128)
    reqs = [
        TreeRequest(prefix=rubric + _toks(81, 64), suffixes=[_toks(82, 10), _toks(83, 12)]),
        TreeRequest(prefix=rubric + _toks(84, 70), suffixes=[_toks(85, 9)]),
    ]
    plan = build_tree_plan(reqs, page_size=64, max_depth=3)
    T = 512
    info = g._stage_tree_host(plan, T, save_nodes=[0])
    assert info is not None
    tb = g._tree

    cu = tb["gdn_cu"].tolist()
    assert cu[0] == 0 and cu[-1] == T
    # Monotonic non-decreasing cu across all 416 slots, and last slot (415) strictly empty!
    assert all(cu[k] <= cu[k + 1] for k in range(len(cu) - 1))
    assert cu[TREE_TOTAL_SLOTS - 1] == cu[TREE_TOTAL_SLOTS] == T

    # L0 root is slot 0 (128 tokens = 2 chunks); L1 docs are slots 32, 33; leaves are slots 160, 161, 162; pad is 163.
    assert cu[1] - cu[0] == 128
    assert cu[33] - cu[32] == 64
    assert cu[34] - cu[33] == 70
    assert tb["gdn_h0"][32 - TREE_FLAT_LEVELS[0]].item() == 0
    assert tb["gdn_h0"][33 - TREE_FLAT_LEVELS[0]].item() == 0
    assert tb["gdn_h0"][160 - TREE_FLAT_LEVELS[0]].item() == 32
    assert tb["gdn_h0"][162 - TREE_FLAT_LEVELS[0]].item() == 33
    assert tb["snap_state_idx"][0].item() == 0   # save node 0 maps to ht[0]!

    C = _tree_chunks_cap(T)
    chunks = tb["gdn_chunks"][: 2 * C].view(C, 2)
    # Trailing padded chunks point to the strictly empty last slot (TREE_TOTAL_SLOTS - 1, 0).
    assert chunks[-1, 0].item() == TREE_TOTAL_SLOTS - 1 and chunks[-1, 1].item() == 0


def test_s4_eager_gdn_tree_layout_handles_fully_cached_root_and_mixed_batch():
    """S4: Fully cached L==0 root (single and mixed L==0 + L>0 batch) avoids IndexError & state corruption."""
    torch.manual_seed(404)
    # Case 1: Single fully-cached prefix (start == len(prefix) == 64 -> L0 root has L == 0).
    p_full = _toks(90, 64)
    req_full = TreeRequest(prefix=p_full, suffixes=[_toks(91, 8), _toks(92, 6)], start=64, cached_pages=(1,))
    tp_single = build_tree_plan([req_full], page_size=64, max_depth=3)
    assert tp_single.nodes[0].stream_hi == tp_single.nodes[0].stream_lo == 0

    fake_e0 = types.SimpleNamespace(states={64: {"S": {0: torch.randn(4, 8, 8)}, "conv": {0: []}}})
    lay_single = Qwen35._gdn_tree_layout(tp_single, [(0, fake_e0, 64)], [], "cpu")
    assert lay_single["use_gdn_tree_fallback"] is True
    assert lay_single["plan"] is tp_single

    # Verify gdn_tree_forward_ref propagates fake_e0's state cleanly to BOTH branches!
    T1 = tp_single.packed_tokens
    q1 = F.normalize(torch.randn(T1, 2, 8), dim=-1)
    k1 = F.normalize(torch.randn(T1, 2, 8), dim=-1)
    v1 = torch.randn(T1, 4, 8)
    g1 = -torch.rand(T1, 4) * 0.1
    b1 = torch.sigmoid(torch.randn(T1, 4))
    o_s, states_s, _ = gdn_tree_forward_ref(q1, k1, v1, g1, b1, tp_single, resume_states={0: fake_e0.states[64]["S"][0]})
    assert torch.equal(states_s[0], fake_e0.states[64]["S"][0])

    # Case 2: Mixed batch -- Req 0 has L==0 resumed root (state S_A), Req 1 has L>0 resumed root (state S_B)!
    p_live = _toks(93, 64) + _toks(94, 16)
    req_live = TreeRequest(prefix=p_live, suffixes=[_toks(95, 10)], start=64, cached_pages=(2,))
    tp_mixed = build_tree_plan([req_full, req_live], page_size=64, max_depth=3)

    S_A = torch.randn(4, 8, 8) * 1.5
    S_B = torch.randn(4, 8, 8) * -1.5
    eA = types.SimpleNamespace(states={64: {"S": {0: S_A}, "conv": {0: []}}})
    eB = types.SimpleNamespace(states={64: {"S": {0: S_B}, "conv": {0: []}}})
    nid_A = next(nd.node_id for nd in tp_mixed.nodes if nd.parent_id == -1 and nd.stream_hi == nd.stream_lo)
    nid_B = next(nd.node_id for nd in tp_mixed.nodes if nd.parent_id == -1 and nd.stream_hi > nd.stream_lo)

    lay_mix = Qwen35._gdn_tree_layout(tp_mixed, [(nid_A, eA, 64), (nid_B, eB, 64)], [], "cpu")
    assert lay_mix["use_gdn_tree_fallback"] is True

    # Static gdn.flat staging must reject mixed (L==0, L>0) batch cleanly -> falls back to eager forward_tree!
    g_stub, _ = _make_tiny_graphs_stub(with_media=False)
    assert g_stub._stage_tree_host(tp_mixed, 256, resumes={nid_A: (eA, 64), nid_B: (eB, 64)}) is None

    # Exact parity check: Req 0's branches get S_A and Req 1's branch gets S_B (ZERO cross-request corruption!).
    Tm = tp_mixed.packed_tokens
    qm = F.normalize(torch.randn(Tm, 2, 8), dim=-1)
    km = F.normalize(torch.randn(Tm, 2, 8), dim=-1)
    vm = torch.randn(Tm, 4, 8)
    gm = -torch.rand(Tm, 4) * 0.1
    bm = torch.sigmoid(torch.randn(Tm, 4))
    o_mix, _, _ = gdn_tree_forward_ref(qm, km, vm, gm, bm, tp_mixed, resume_states={nid_A: S_A, nid_B: S_B})

    # Isolated ground truth for Req 0 branch 0 (starting from S_A) and Req 1 (starting from S_B):
    brA = tp_mixed.nodes[tp_mixed.branch_node_ids[0][0]]
    o_iso_A, _, _ = gdn_tree_forward_ref(
        qm[brA.stream_lo : brA.stream_hi], km[brA.stream_lo : brA.stream_hi],
        vm[brA.stream_lo : brA.stream_hi], gm[brA.stream_lo : brA.stream_hi], bm[brA.stream_lo : brA.stream_hi],
        build_tree_plan([TreeRequest(prefix=p_full, suffixes=[req_full.suffixes[0]], start=64, cached_pages=(1,))], page_size=64),
        resume_states={0: S_A},
    )
    assert torch.allclose(o_mix[brA.stream_lo : brA.stream_hi], o_iso_A, atol=1e-6, rtol=1e-6)

    rootB = tp_mixed.nodes[nid_B]
    brB = tp_mixed.nodes[tp_mixed.branch_node_ids[1][0]]
    idxB = list(range(rootB.stream_lo, rootB.stream_hi)) + list(range(brB.stream_lo, brB.stream_hi))
    o_iso_B, _, _ = gdn_tree_forward_ref(
        qm[idxB], km[idxB], vm[idxB], gm[idxB], bm[idxB],
        build_tree_plan([req_live], page_size=64),
        resume_states={0: S_B},
    )
    assert torch.allclose(o_mix[brB.stream_lo : brB.stream_hi], o_iso_B[-len(req_live.suffixes[0]) :], atol=1e-6, rtol=1e-6)


def test_r2_ancestor_insert_failure_skips_descendant_without_aliasing():
    """R2(b): In Engine._run_tree, when ancestor save fails insert_prefix, descendant is skipped and all pages freed cleanly."""
    page_b = 64 * 2 * (2 * 16) * 4
    arena = RadixKVArena(
        budget_bytes=4 * page_b,
        page_size=64,
        min_tokens=128,
        layers={1: ((2, 16), (2, 16))},
        device="cpu",
        dtype=torch.float32,
        use_vmm=False,
    )
    assert arena.max_pages == 4

    l0 = _toks(700, 128)
    l1 = _toks(701, 64)
    p1 = Plan(prefix=l0 + l1, suffixes=[_toks(710, 8)], reads=(Read(None),))
    p2 = Plan(prefix=l0 + l1, suffixes=[_toks(711, 8)], reads=(Read(None),))
    p3 = Plan(prefix=l0 + _toks(702, 64), suffixes=[_toks(712, 8)], reads=(Read(None),))

    # Reserve 3 pages ([1, 2] for ancestor nid=0, [3] for descendant nid=1) as _stage_tree_host would.
    pgs_l0 = arena.reserve_pages(2)
    pgs_l1 = arena.reserve_pages(1)
    assert pgs_l0 == [1, 2] and pgs_l1 == [3]
    round_reserved = pgs_l0 + pgs_l1

    # Ancestor nid=0 has a huge mark exceeding total budget (fails insert_prefix!), while descendant nid=1 has a tiny mark!
    # Without R2's failed_reserved check, nid=1 would be inserted referencing pages [1, 2] that nid=0 just freed!
    huge_mark = torch.zeros(5 * page_b // 4, dtype=torch.float32)
    tiny_mark = torch.zeros(2, 2, dtype=torch.float32)

    class _FakeGraph:
        def run_tree(self, tp, arena=None, resumes=None, save_nodes=(), **_kwargs):
            nid0 = next(nd.node_id for nd in tp.nodes if not nd.is_leaf and nd.depth == 0)
            nid1 = next(nd.node_id for nd in tp.nodes if not nd.is_leaf and nd.depth == 1)
            saved = {
                nid0: {
                    "pos": 128,
                    "states": {128: {"S": {0: huge_mark}, "conv": {}}},
                    "kv": {"pages": list(pgs_l0)},
                    "_reserved_round_pages": list(round_reserved),
                },
                nid1: {
                    "pos": 192,
                    "states": {192: {"S": {0: tiny_mark}, "conv": {}}},
                    "kv": {"pages": list(pgs_l0) + list(pgs_l1)},
                    "_reserved_round_pages": list(round_reserved),
                },
            }
            n_br = sum(len(r) for r in tp.branch_read_pos)
            return torch.zeros(n_br, 16), saved

    eng = Engine.__new__(Engine)
    eng.experimental_prefix_tree = True
    eng.session_mark_dtype = "fp32"
    eng.sessions = arena
    eng.heads = {}
    eng.backbone = types.SimpleNamespace(
        forward_tree=lambda *a, **k: None,
        request_graphs=lambda: _FakeGraph(),
        session_states=True,
        midloop=None,
        tp=None,
        _link=None,
    )

    # p1 and p2 share l0+l1 while p3 shares l0, so save_owners includes both nid0 and nid1.
    outs = eng._run_tree([p1, p2, p3], skip=set())
    assert set(outs.keys()) == {0, 1, 2}

    # Walk trie: neither nid0 nor nid1 should be live (descendant skipped!), and ALL 4 pages must be cleanly free!
    live_pages: list[int] = []
    stack = list(arena.root.children.values())
    while stack:
        cur = stack.pop()
        live_pages.extend(cur.pages)
        stack.extend(cur.children.values())

    assert live_pages == []
    assert set(arena.free_pages) == {1, 2, 3, 4}
    assert len(arena.free_pages) == len(set(arena.free_pages)) == arena.max_pages


def test_stage_tree_host_rolls_back_reserved_pages_on_ensure_failure():
    g, _ = _make_tiny_graphs_stub(with_media=False)
    arena = RadixKVArena(
        budget_bytes=2 * 1024 * 1024,
        page_size=64,
        layers={1: ((2, 16), (2, 16))},
        device="cpu",
        dtype=torch.float32,
        use_vmm=False,
    )
    free_before = set(arena.free_pages)
    shared = _toks(200, 128)
    plan = build_tree_plan(
        [
            TreeRequest(prefix=shared, suffixes=[_toks(201, 8)]),
            TreeRequest(prefix=shared, suffixes=[_toks(202, 8)]),
        ],
        page_size=64,
        max_depth=3,
    )

    def _boom(_pids):
        raise RuntimeError("VMM commit error")

    arena.ensure_pages_committed = _boom
    with pytest.raises(RuntimeError, match="VMM commit error"):
        g._stage_tree_host(plan, 256, arena=arena, save_nodes=[0])
    assert set(arena.free_pages) == free_before
    assert len(arena.free_pages) == len(set(arena.free_pages))


def test_stage_tree_host_slices_res_pages_to_resume_position():
    g, _ = _make_tiny_graphs_stub(with_media=False)
    arena = RadixKVArena(
        budget_bytes=2 * 1024 * 1024,
        page_size=64,
        layers={1: ((2, 16), (2, 16))},
        device="cpu",
        dtype=torch.float32,
        use_vmm=False,
    )
    cached_pages = arena.reserve_pages(2)
    assert cached_pages == [1, 2]
    # Resume at st=64 (1 page) from an entry carrying 2 pages [1, 2].
    p_cached = _toks(210, 64)
    p_live = _toks(211, 64)
    plan = build_tree_plan(
        [
            TreeRequest(prefix=p_cached + p_live, suffixes=[_toks(212, 8)], start=64, cached_pages=[1]),
            TreeRequest(prefix=p_cached + p_live, suffixes=[_toks(213, 8)], start=64, cached_pages=[1]),
        ],
        page_size=64,
        max_depth=3,
    )
    fake_entry = types.SimpleNamespace(
        states={64: {"S": {0: torch.zeros(2, 8, 8)}, "conv": {0: [torch.zeros(16, 4)] * 3}}},
        kv={"pages": [1, 2]},
    )
    stage_info = g._stage_tree_host(plan, 256, arena=arena, resumes={0: (fake_entry, 64)}, save_nodes=[0])
    assert stage_info is not None
    sm = stage_info["save_meta"][0]
    assert sm["res_pages"] == [1]
    assert len(sm["res_pages"]) + len(sm["live_pages"]) == sm["end_pos"] // 64


def test_run_tree_sibling_save_survives_failed_child_and_releases_on_raise():
    l0 = _toks(300, 128)
    l1a = _toks(301, 64)
    l1b = _toks(302, 64)
    plans = [
        Plan(prefix=l0 + l1a, suffixes=[_toks(310, 8)], reads=(Read(None),)),
        Plan(prefix=l0 + l1a, suffixes=[_toks(311, 8)], reads=(Read(None),)),
        Plan(prefix=l0 + l1b, suffixes=[_toks(312, 8)], reads=(Read(None),)),
        Plan(prefix=l0 + l1b, suffixes=[_toks(313, 8)], reads=(Read(None),)),
    ]

    def _make_engine(arena, reserved):
        class _FakeGraph:
            def run_tree(self, tp, arena=None, resumes=None, save_nodes=(), **_kwargs):
                # nid0 is L0 (128 tok -> [1, 2]), nid1 is L1a (192 tok -> [1, 2, 3]), nid2 is L1b (192 tok -> [1, 2, 4]).
                by_len = sorted(save_nodes, key=lambda n: (tp.nodes[n].depth, n))
                assert len(by_len) == 3
                n0, n1, n2 = by_len
                saved = {
                    n0: {"pos": 128, "states": {128: {"S": {}}}, "kv": {"pages": reserved[:2]}, "_reserved_round_pages": reserved},
                    n1: {"pos": 192, "states": {192: {"S": {}}}, "kv": {"pages": reserved[:2] + [reserved[2]]}, "_reserved_round_pages": reserved},
                    n2: {"pos": 192, "states": {192: {"S": {}}}, "kv": {"pages": reserved[:2] + [reserved[3]]}, "_reserved_round_pages": reserved},
                }
                return torch.zeros(4, 16), saved

        eng = Engine.__new__(Engine)
        eng.experimental_prefix_tree = True
        eng.session_mark_dtype = "fp32"
        eng.sessions = arena
        eng.heads = {}
        eng._plan_tree_round = lambda sub, matches=None, save_marks=None: build_tree_plan(
            [TreeRequest(prefix=p.prefix, suffixes=p.suffixes) for p in sub],
            page_size=64,
            max_depth=4,
        )
        eng.backbone = types.SimpleNamespace(
            forward_tree=lambda *a, **k: None,
            request_graphs=lambda: _FakeGraph(),
            session_states=True,
            midloop=None,
            tp=None,
            _link=None,
        )
        return eng

    # Case A: ancestor nid0 commits [1, 2], child nid1 returns None (releases [3]), sibling nid2 STILL commits [1, 2, 4].
    arena_a = RadixKVArena(budget_bytes=8 * 256, page_size=64, page_bytes=256, min_tokens=64)
    res_a = arena_a.reserve_pages(4)
    assert res_a == [1, 2, 3, 4]
    orig_insert_a = arena_a.insert_prefix
    calls_a = []

    def _fail_second(tokens, *args, **kwargs):
        calls_a.append(list(kwargs.get("pages", ())))
        if len(calls_a) == 2:
            arena_a.release_reserved_pages(kwargs.get("reserved_pages", ()))
            return None
        return orig_insert_a(tokens, *args, **kwargs)

    arena_a.insert_prefix = _fail_second
    eng_a = _make_engine(arena_a, res_a)
    outs_a = eng_a._run_tree(plans, skip=set())
    assert set(outs_a.keys()) == {0, 1, 2, 3}
    assert len(calls_a) == 3
    assert 3 in arena_a.free_pages
    assert {1, 2, 4}.isdisjoint(arena_a.free_pages)

    # Case B: ancestor nid0 commits [1, 2], child nid1 raises RuntimeError -> uncommitted [3, 4] are freed, [1, 2] stay live.
    arena_b = RadixKVArena(budget_bytes=8 * 256, page_size=64, page_bytes=256, min_tokens=64)
    res_b = arena_b.reserve_pages(4)
    orig_insert_b = arena_b.insert_prefix
    calls_b = []

    def _raise_second(tokens, *args, **kwargs):
        calls_b.append(list(kwargs.get("pages", ())))
        if len(calls_b) == 2:
            raise RuntimeError("boom during insert_prefix")
        return orig_insert_b(tokens, *args, **kwargs)

    arena_b.insert_prefix = _raise_second
    eng_b = _make_engine(arena_b, res_b)
    with pytest.raises(RuntimeError, match="boom during insert_prefix"):
        eng_b._run_tree(plans, skip=set())
    assert {3, 4}.issubset(arena_b.free_pages)
    assert {1, 2}.isdisjoint(arena_b.free_pages)
    assert len(arena_b.free_pages) == len(set(arena_b.free_pages))


def test_stage_tree_host_deduplicates_shared_resume_slots_and_coalesces_kv_copies(monkeypatch):
    from flide.backbones.qwen35 import graphs as graphs_mod

    g, _ = _make_tiny_graphs_stub(with_media=False)
    rubric = _toks(400, 192)  # 3 pages (64 tokens each)
    # 3 distinct new documents resuming from the SAME cached rubric with 3 contiguous pages (1, 2, 3).
    reqs = [
        TreeRequest(prefix=rubric + _toks(410 + i, 32), suffixes=[_toks(450 + i, 8)], start=192, cached_pages=[1, 2, 3])
        for i in range(3)
    ]
    plan = build_tree_plan(reqs, page_size=64, max_depth=3)
    k0 = torch.arange(192 * 2 * 16, dtype=torch.float32).view(192, 2, 16)
    v0 = -k0
    s0 = torch.full((2, 8, 8), 3.25)
    c0 = [torch.full((16, 4), 1.5), torch.full((16, 4), 2.5), torch.full((16, 4), 3.5)]
    # Distinct Entry wrappers sharing the same _radix_key (exactly as RadixKVArena.match returns).
    resumes = {
        i: (types.SimpleNamespace(_radix_key=(7, 192), states={192: {"S": {0: s0}, "conv": {0: c0}}}, kv={1: (k0, v0)}), 192)
        for i in range(3)
    }

    copy_counts = []
    orig_gc = graphs_mod._grouped_copy

    def _spy_gc(pairs):
        copy_counts.append(len(pairs))
        return orig_gc(pairs)

    monkeypatch.setattr(graphs_mod, "_grouped_copy", _spy_gc)
    info = g._stage_tree_host(plan, 256, arena=None, resumes=resumes, save_nodes=())
    assert info is not None
    # 1 unique GDN resume slot (2 pairs: S + conv) + 1 coalesced 192-row KV run (2 pairs: K + V) = 4 pairs total!
    assert copy_counts == [4]
    tb = g._tree
    assert tb["gdn_resume_idx"][:3].tolist() == [0, 0, 0]
    assert torch.equal(tb["h_resume"][0][0], s0)
    assert torch.equal(tb["k_pools"][1][64 : 64 + 192], k0)
    assert torch.equal(tb["v_pools"][1][64 : 64 + 192], v0)

    # Non-contiguous pages (5, 2, 3) split into 2 runs: page 5 (64 rows) + pages 2..3 (128 rows).
    reqs_nc = [
        TreeRequest(prefix=rubric + _toks(420 + i, 32), suffixes=[_toks(460 + i, 8)], start=192, cached_pages=[5, 2, 3])
        for i in range(2)
    ]
    plan_nc = build_tree_plan(reqs_nc, page_size=64, max_depth=3)
    copy_counts.clear()
    tb["k_pools"][1].zero_()
    tb["v_pools"][1].zero_()
    info_nc = g._stage_tree_host(plan_nc, 256, arena=None, resumes={0: resumes[0], 1: resumes[1]}, save_nodes=())
    assert info_nc is not None
    assert copy_counts == [6]   # 2 GDN pairs + 2 runs * 2 (K, V) = 6
    assert torch.equal(tb["k_pools"][1][5 * 64 : 6 * 64], k0[:64])
    assert torch.equal(tb["k_pools"][1][2 * 64 : 4 * 64], k0[64:192])
    assert torch.equal(tb["v_pools"][1][5 * 64 : 6 * 64], v0[:64])
    assert torch.equal(tb["v_pools"][1][2 * 64 : 4 * 64], v0[64:192])

    # Boundary: TREE_MAX_RESUMES + 1 (17) roots sharing 1 _radix_key fit and stage cleanly,
    # whereas 17 distinct _radix_key entries are rejected by both _tree_fits_graph and _stage_tree_host.
    n_over = TREE_MAX_RESUMES + 1
    rubric_1p = _toks(500, 64)
    reqs_17 = [
        TreeRequest(prefix=rubric_1p + [100 + i] + _toks(510 + i, 7), suffixes=[_toks(610 + i, 4)], start=64, cached_pages=[1])
        for i in range(n_over)
    ]
    plan_17 = build_tree_plan(reqs_17, page_size=64, max_depth=3)
    root_nids = list(plan_17.levels[0].node_ids)
    assert len(root_nids) == n_over
    k1, v1 = k0[:64], v0[:64]
    resumes_17_shared = {
        nid: (types.SimpleNamespace(_radix_key=(9, 64), states={64: {"S": {0: s0}, "conv": {0: c0}}}, kv={1: (k1, v1)}), 64)
        for nid in root_nids
    }
    rung = g._tree_fits_graph(plan_17, resumes=resumes_17_shared)
    assert rung is not None
    copy_counts.clear()
    assert g._stage_tree_host(plan_17, rung, arena=None, resumes=resumes_17_shared, save_nodes=()) is not None
    assert tb["gdn_resume_idx"][:n_over].tolist() == [0] * n_over
    assert copy_counts == [4]

    resumes_17_distinct = {
        nid: (
            types.SimpleNamespace(_radix_key=(100 + idx, 64), states={64: {"S": {0: s0}, "conv": {0: c0}}}, kv={1: (k1, v1)}),
            64,
        )
        for idx, nid in enumerate(root_nids)
    }
    assert g._tree_fits_graph(plan_17, resumes=resumes_17_distinct) is None
    assert g._stage_tree_host(plan_17, rung, arena=None, resumes=resumes_17_distinct, save_nodes=()) is None


# SPDX-License-Identifier: Apache-2.0
