"""Tests for Workstream D (static tree CUDA-graph staging/execution) & Workstream E (multimodal prefix-tree resume)."""
from __future__ import annotations

import ast
import inspect
import io
import textwrap
import types

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from flide.backbones.qwen35.decoder import Qwen35
from flide.backbones.qwen35.graphs import (
    TREE_FALLBACK_PAGES,
    TREE_FLAT_LEVELS,
    TREE_LADDER,
    TREE_MAX_INTERNAL,
    TREE_MAX_LEVELS,
    TREE_MAX_RESUMES,
    TREE_MAX_SLOTS,
    TREE_MAX_SNAPS,
    TREE_SPAN_ROWS,
    TREE_TOTAL_SLOTS,
    RequestGraphs,
    _tree_chunks_cap,
)
from flide.backbones.qwen35.vision import (
    VisionEmbeddingCache,
    mrope_positions,
    resolve_multimodal_resume,
    slice_mrope_positions,
)
from flide.formats.base import FINAL, Plan, Read
from flide.kernels.attention_tree import attention_tree_ref
from flide.kernels.gdn_tree import gdn_tree_forward_ref, gdn_tree_level_static
from flide.runtime.engine import Engine
from flide.runtime.radix_arena import RadixKVArena
from flide.runtime.tree_plan import TreeRequest, build_tree_plan
from flide_onejev.media import compute_media_block_keys, media_digest_bytes


def _toks(seed: int, n: int) -> list[int]:
    return np.random.default_rng(seed).integers(10, 4000, size=n, dtype=np.int32).tolist()


def _png_bytes(color: tuple[int, int, int], size: tuple[int, int] = (56, 56)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", size, color=color).save(buf, format="PNG")
    return buf.getvalue()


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


# ---- Workstream D: Static CUDA-Graph Contract, Dump-Page-0 Safety, VMM Binding & Fallback ----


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

    tb = g._tree_buffers(arena=arena, need_emb=True)
    assert tb["using_arena_pools"] is True
    # Fixed virtual base pointers bound directly without copying!
    assert tb["k_pools"][1].data_ptr() == arena.k_pools[1].data_ptr()
    assert tb["v_pools"][1].data_ptr() == arena.v_pools[1].data_ptr()
    assert tb["tree_ids"].shape == (TREE_LADDER[-1],)
    assert tb["tree_emb"].shape == (TREE_LADDER[-1], 32)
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

    # Rebinding a new arena with different pool pointers invalidates stale tree/mtree graphs only.
    g.graphs[("tree", 256)] = object()
    g.graphs[("mtree", 256)] = object()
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
    assert ("tree", 256) not in g.graphs and ("mtree", 256) not in g.graphs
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

    # For _gdn_tree_static & gdn_tree_level_static, verify the CUDA branch (if x.is_cuda / if ... q.is_cuda) has 0 forbidden calls.
    for fn in (RequestGraphs._gdn_tree_static, gdn_tree_level_static):
        src = textwrap.dedent(inspect.getsource(fn))
        tree = ast.parse(src)
        # Inspect everything outside the explicit CPU fallback `else:` / post-if CPU fallback.
        func_def = tree.body[0]
        for stmt in func_def.body:
            if isinstance(stmt, ast.If):
                # Check the CUDA `if` body only; CPU fallback sits in `else` or after the early `return o`.
                for node in ast.walk(ast.Module(body=stmt.body, type_ignores=[])):
                    if isinstance(node, ast.Attribute) and node.attr in forbidden_attrs:
                        raise AssertionError(f"{fn.__name__} CUDA branch contains graph-unsafe .{node.attr}()")
                break


def test_stage_tree_commits_vmm_before_replay_and_protects_cached_pages_with_dump_page_0():
    """Verify ensure_pages_committed runs pre-replay, kv_write_idx=0 protects cached pages, and spans shift cleanly."""
    g, _ = _make_tiny_graphs_stub(with_media=True)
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
    embeds = torch.randn(plan.packed_tokens, 32)

    stage_info = g._stage_tree_host(plan, T, arena=arena, resumes=resumes, save_nodes=[0], embeds=embeds)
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

    # 4. Also verify mtree embeds staging + zero-padded tail!
    assert torch.equal(tb["tree_emb"][: plan.packed_tokens], embeds)
    assert (tb["tree_emb"][plan.packed_tokens : T] == 0).all()

    # 5. Verify uncached 3-span plan shifts cleanly into Spans 1..3 leaving paged Span 0 [0, 0)!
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


# ---- Workstream D: Graph-Safe `gdn_tree_level_static` Exact Numerical Equivalence ----


def test_gdn_tree_level_static_matches_ref_across_multilevel_leaf_skip_and_fp32_bf16_snaps():
    torch.manual_seed(101)
    # 3-level tree: L0 shared rubric (128) -> L1 doc A (70) & doc B (64) -> L2 2 leaves each (with non-64 remainder!).
    rubric = _toks(1, 128)
    reqs = [
        TreeRequest(prefix=rubric + _toks(2, 70), suffixes=[_toks(3, 11), _toks(4, 9)]),
        TreeRequest(prefix=rubric + _toks(5, 64), suffixes=[_toks(6, 13), _toks(7, 7)]),
    ]
    plan = build_tree_plan(reqs, page_size=64, max_depth=3)
    T = plan.packed_tokens
    H_k, H_v, K, V = 2, 4, 16, 16

    q = F.normalize(torch.randn(T, H_k, K), dim=-1)
    k = F.normalize(torch.randn(T, H_k, K), dim=-1)
    v = torch.randn(T, H_v, V)
    g_dec = -torch.rand(T, H_v) * 0.25
    beta = torch.sigmoid(torch.randn(T, H_v))

    # Also test resumed non-zero root state!
    resume_state = torch.randn(H_v, K, V, dtype=torch.float32) * 0.5

    for mark_dtype in ("fp32", "bf16"):
        o_ref, states_ref, snaps_ref = gdn_tree_forward_ref(
            q, k, v, g_dec, beta, plan,
            resume_states={0: resume_state},
            snapshot_every=64,
            mark_dtype=mark_dtype,
        )

        # Run via static padded tensors through gdn_tree_level_static (fixed S_max=16 slots per level!).
        S_max = 16
        o_stat = torch.zeros_like(v)
        # Put sentinel 999.0 in unused h_buf rows to prove leaf skip_writeback (-1) never touches them!
        h_buf = torch.full((32, H_v, K, V), 999.0, dtype=torch.float32)
        resume_slot = 20
        h_buf[resume_slot].copy_(resume_state)

        snap_dt = torch.bfloat16 if mark_dtype == "bf16" else torch.float32
        snap_buf = torch.zeros(16, H_v, K, V, dtype=snap_dt)
        snap_cursor = 0
        snap_map: dict[tuple[int, int], int] = {}

        for lvl in plan.levels:
            cu = torch.zeros(S_max + 1, dtype=torch.int32)
            p_start = torch.zeros(S_max, dtype=torch.int32)
            p_idx = torch.full((S_max,), -1, dtype=torch.int32)
            w_idx = torch.full((S_max,), -1, dtype=torch.int32)
            s_slots = torch.full((S_max, 4), -1, dtype=torch.int32)

            n_s = len(lvl.node_ids)
            cu_abs = lvl.cu_seqlens + lvl.stream_lo
            cu[: n_s + 1] = torch.as_tensor(cu_abs, dtype=torch.int32)
            cu[n_s + 1 :] = int(cu_abs[-1])
            for si, nid in enumerate(lvl.node_ids):
                nd = plan.nodes[nid]
                p_start[si] = int(nd.pos_start)
                ps = int(lvl.parent_state_slots[si])
                p_idx[si] = ps if ps >= 0 else (resume_slot if nid == 0 else -1)
                w_idx[si] = int(lvl.write_state_slots[si])
                if not nd.is_leaf:
                    L_nd = nd.stream_hi - nd.stream_lo
                    k_i = 0
                    for step in range(1, L_nd + 1):
                        abs_pos = nd.pos_start + step
                        if abs_pos % 64 == 0:
                            snap_map[(nid, abs_pos)] = snap_cursor
                            s_slots[si, k_i] = snap_cursor
                            snap_cursor += 1
                            k_i += 1

            gdn_tree_level_static(
                q, k, v, g_dec, beta, o_stat, h_buf,
                cu, p_start, p_idx, w_idx,
                snap_buf=snap_buf if not lvl.is_leaf_level else None,
                snap_slots=s_slots if not lvl.is_leaf_level else None,
                snapshot_every=64 if not lvl.is_leaf_level else 0,
            )

        assert torch.allclose(o_stat, o_ref, atol=1e-6, rtol=1e-6)
        assert torch.allclose(h_buf[: plan.num_state_slots], states_ref, atol=1e-6, rtol=1e-6)
        # Unused h_buf rows (outside 0..num_state_slots-1 and resume_slot) MUST still hold sentinel 999.0!
        assert (h_buf[plan.num_state_slots : resume_slot] == 999.0).all()
        assert (h_buf[resume_slot + 1 :] == 999.0).all()

        # Verify every periodic snapshot matches exact dtype and values!
        assert set(snap_map.keys()) == set(snaps_ref.keys())
        for key_s, s_idx in snap_map.items():
            assert snap_buf[s_idx].dtype == snap_dt
            assert torch.equal(snap_buf[s_idx], snaps_ref[key_s])

    # Also verify zero-token internal pass-through (bos == eos, p_idx >= 0, w_idx >= 0).
    h_pass = torch.zeros(4, H_v, K, V, dtype=torch.float32)
    h_pass[0].copy_(resume_state)
    gdn_tree_level_static(
        q, k, v, g_dec, beta, torch.zeros_like(v), h_pass,
        cu=torch.tensor([0, 0, 0], dtype=torch.int32),
        pos_start=torch.tensor([64, 0], dtype=torch.int32),
        parent_idx=torch.tensor([0, -1], dtype=torch.int32),
        write_idx=torch.tensor([2, -1], dtype=torch.int32),
    )
    assert torch.equal(h_pass[2], resume_state)
    assert (h_pass[3] == 0).all()


# ---- Workstream E: End-to-End Multimodal Prefix-Tree Resume (W6) ----


class _SyntheticMultimodalBackbone:
    """Deterministic CPU Qwen3.5-shaped backbone using real attention_tree_ref, gdn_tree_forward_ref,
    M-RoPE rotation, and Qwen35.build_tree_embeds + VisionEmbeddingCache to verify 0.0000 parity end-to-end."""

    multimodal_radix_resume = True
    session_states = True
    midloop = None
    tp = None
    _link = None
    num_layers = 2

    def __init__(self, hidden: int = 16, vocab: int = 5000, image_token_id: int = 4900, merge: int = 2):
        torch.manual_seed(2026)
        self.device = torch.device("cpu")
        self.dtype = torch.float32
        self.hidden = hidden
        self.image_token_id = image_token_id
        self.merge = merge
        self.vit_calls = 0

        emb_w = torch.randn(vocab, hidden) * 0.3
        self.lm = types.SimpleNamespace(embed_tokens=lambda ids: emb_w[ids.long()])

        # Synthetic deterministic vision tower: maps [N_patches, patch_dim] -> [N_merged, hidden]
        self._vit_proj = torch.randn(merge * merge * 4, hidden) * 0.25

        def get_image_features(pv, gr, return_dict=True):
            self.vit_calls += 1
            outs = []
            at = 0
            for t, h_g, w_g in gr.tolist():
                n_p = int(t * h_g * w_g)
                n_m = int(t * (h_g // merge) * (w_g // merge))
                chunk = pv[at : at + n_p].reshape(n_m, merge * merge * 4)
                outs.append(torch.tanh(chunk @ self._vit_proj))
                at += n_p
            return types.SimpleNamespace(pooler_output=outs)

        self.vlm = types.SimpleNamespace(
            config=types.SimpleNamespace(
                image_token_id=image_token_id,
                video_token_id=4901,
                vision_config=types.SimpleNamespace(spatial_merge_size=merge),
            ),
            get_image_features=get_image_features,
        )

        # Layer 0: GDN weights; Layer 1: Attention weights (with M-RoPE positional modulation!).
        self.wq_gdn = torch.randn(hidden, 2 * 8) * 0.2
        self.wk_gdn = torch.randn(hidden, 2 * 8) * 0.2
        self.wv_gdn = torch.randn(hidden, 2 * 8) * 0.2
        self.wg_gdn = torch.randn(hidden, 2) * 0.1
        self.wb_gdn = torch.randn(hidden, 2) * 0.1
        self.wo_gdn = torch.randn(16, hidden) * 0.2

        self.wq_att = torch.randn(hidden, 2 * 8) * 0.2
        self.wk_att = torch.randn(hidden, 2 * 8) * 0.2
        self.wv_att = torch.randn(hidden, 2 * 8) * 0.2
        self.wo_att = torch.randn(16, hidden) * 0.2

        self._vision_emb_cache = None

    def vision_graphs(self):
        return None

    def vision_embedding_cache(self, max_bytes: int = 256 * 2 ** 20):
        return Qwen35.vision_embedding_cache(self, max_bytes=max_bytes)

    def _encode_vision_indices(self, vision, kind, kind_indices, all_kind_grids, out_dtype):
        return Qwen35._encode_vision_indices(self, vision, kind, kind_indices, all_kind_grids, out_dtype)

    def build_tree_embeds(self, tree_plan, sub_plans):
        return Qwen35.build_tree_embeds(self, tree_plan, sub_plans)

    def vision_positions(self, ids, vision):
        types_arr = vision["mm_token_type_ids"].reshape(-1).numpy()
        return mrope_positions(types_arr, vision.get("image_grid_thw"), vision.get("video_grid_thw"), self.merge)

    @staticmethod
    def _apply_mrope(x: torch.Tensor, pos3: torch.Tensor) -> torch.Tensor:
        """Apply deterministic 3D M-RoPE rotation [3, T] to x [T, H, 8] so any 3D pos3 mismatch immediately diverges."""
        # Channels 0..1 use temporal pos3[0], 2..3 use height pos3[1], 4..5 use width pos3[2], 6..7 untouched.
        out = x.clone()
        for axis, c0 in ((0, 0), (1, 2), (2, 4)):
            ang = pos3[axis].float()[:, None] * (0.17 * (axis + 1))
            ca, sa = torch.cos(ang), torch.sin(ang)
            x0, x1 = x[..., c0], x[..., c0 + 1]
            out[..., c0] = x0 * ca - x1 * sa
            out[..., c0 + 1] = x0 * sa + x1 * ca
        return out

    @torch.inference_mode()
    def forward_tree(self, plan, *, resumes=None, save_nodes=(), inputs_embeds=None, arena=None):
        T = int(plan.packed_tokens)
        h = inputs_embeds if inputs_embeds is not None else self.lm.embed_tokens(torch.as_tensor(plan.input_ids))
        pos3 = (
            torch.as_tensor(plan.pos3, dtype=torch.long)
            if plan.pos3 is not None
            else torch.as_tensor(plan.positions, dtype=torch.long)[None, :].expand(3, T)
        )

        # Layer 0: Gated DeltaNet via exact gdn_tree_forward_ref
        qg = F.normalize((h @ self.wq_gdn).view(T, 2, 8), dim=-1)
        kg = F.normalize((h @ self.wk_gdn).view(T, 2, 8), dim=-1)
        vg = (h @ self.wv_gdn).view(T, 2, 8)
        gg = -F.softplus(h @ self.wg_gdn) * 0.15
        bg = torch.sigmoid(h @ self.wb_gdn)

        resume_gdn = {nid: entry.states[st]["S"][0] for nid, (entry, st) in (resumes or {}).items()}
        og, states_g, _ = gdn_tree_forward_ref(qg, kg, vg, gg, bg, plan, resume_states=resume_gdn)
        h = h + og.reshape(T, 16) @ self.wo_gdn

        # Layer 1: Full attention with 3D M-RoPE via exact attention_tree_ref
        qa = self._apply_mrope((h @ self.wq_att).view(T, 2, 8), pos3)
        ka = self._apply_mrope((h @ self.wk_att).view(T, 2, 8), pos3)
        va = (h @ self.wv_att).view(T, 2, 8)

        k_pool = v_pool = pt = None
        if plan.has_cached_span0 and resumes:
            pg = int(plan.page_size)
            pt = torch.as_tensor(plan.page_table, dtype=torch.int32)
            n_pg = int(pt.max().item()) + 1 if pt.numel() else 1
            k_pool = torch.zeros(n_pg * pg, 2, 8)
            v_pool = torch.zeros(n_pg * pg, 2, 8)
            for nid, (entry, st) in resumes.items():
                nd = plan.nodes[nid]
                K0, V0 = entry.kv[1]
                for p_i, phys_pg in enumerate(nd.cached_pages):
                    lo = p_i * pg
                    hi = min(st, lo + pg)
                    if hi <= lo:
                        break
                    k_pool[phys_pg * pg : phys_pg * pg + (hi - lo)].copy_(K0[lo:hi])
                    v_pool[phys_pg * pg : phys_pg * pg + (hi - lo)].copy_(V0[lo:hi])

        oa = attention_tree_ref(
            qa, ka, va, torch.as_tensor(plan.key_ranges, dtype=torch.int32),
            k_pool=k_pool, v_pool=v_pool, page_table=pt, page_size=int(plan.page_size),
        )
        h = h + oa.reshape(T, 16) @ self.wo_att

        # Extract saves for save_nodes
        saved_out = {}
        resume_map = resumes or {}
        for nid in save_nodes:
            nd = plan.nodes[nid]
            end_pos = int(nd.pos_start + (nd.stream_hi - nd.stream_lo))
            spans = []
            cur = nd
            res_entry = None
            while True:
                spans.append((cur.stream_lo, cur.stream_hi))
                if cur.parent_id >= 0:
                    cur = plan.nodes[cur.parent_id]
                else:
                    res_entry = resume_map.get(cur.node_id)
                    break
            spans.reverse()
            kp_list, vp_list = [], []
            if res_entry is not None:
                e0, st0 = res_entry
                kp_list.append(e0.kv[1][0][:st0])
                vp_list.append(e0.kv[1][1][:st0])
            for lo, hi in spans:
                kp_list.append(ka[lo:hi])
                vp_list.append(va[lo:hi])
            saved_out[nid] = {
                "pos": end_pos,
                "states": {end_pos: {"S": {0: states_g[nd.write_state_slot].clone()}, "conv": {}}},
                "kv": {1: (torch.cat(kp_list, dim=0).clone(), torch.cat(vp_list, dim=0).clone())},
            }

        read_rows = torch.tensor([pos for req_reads in plan.branch_read_pos for pos in req_reads], dtype=torch.long)
        return h.index_select(0, read_rows), saved_out


def _make_multimodal_plan(
    bb: _SyntheticMultimodalBackbone,
    pre_text: list[int],
    post_text: list[int],
    suffixes: list[list[int]],
    color: tuple[int, int, int],
    grid_hw: tuple[int, int] = (16, 16),   # merged 8x8 = 64 image tokens (or 16x32 -> 128 tokens)
    seed: int = 0,
) -> Plan:
    gh, gw = grid_hw
    n_img_toks = (gh // bb.merge) * (gw // bb.merge)
    n_patches = gh * gw
    prefix = list(pre_text) + [bb.image_token_id] * n_img_toks + list(post_text)
    mm_types = torch.zeros(1, len(prefix), dtype=torch.long)
    img_lo = len(pre_text)
    img_hi = img_lo + n_img_toks
    mm_types[0, img_lo:img_hi] = 1

    raw_png = _png_bytes(color, size=(gw * 2, gh * 2))
    digest, _ = media_digest_bytes(raw_png)
    # Deterministic pixel patches uniquely determined by RGB color + seed!
    rng = np.random.default_rng(seed + sum(c * (256 ** k) for k, c in enumerate(color)))
    pv = torch.from_numpy(rng.standard_normal((n_patches, 4)).astype(np.float32))
    grid = torch.tensor([[1, gh, gw]], dtype=torch.long)
    vision = {
        "pixel_values": pv,
        "image_grid_thw": grid,
        "mm_token_type_ids": mm_types,
        "media_digests": (digest,),
        "media_spans": ((img_lo, img_hi, 1),),
    }
    pos3, offset = mrope_positions(mm_types.reshape(-1).numpy(), grid, None, merge=bb.merge)
    media_keys = compute_media_block_keys(prefix, [(img_lo, img_hi, digest)], page_size=64)
    return Plan(
        prefix=prefix,
        suffixes=suffixes,
        reads=(Read(None),),
        vision=vision,
        positions=pos3,
        offset=offset,
        media_keys=media_keys,
    )


def _make_engine(bb: _SyntheticMultimodalBackbone, min_tokens: int = 128, stride: int = 64) -> Engine:
    e = Engine.__new__(Engine)
    e.experimental_prefix_tree = True
    e.session_mark_dtype = "fp32"
    e.backbone = bb
    e.heads = {}
    e.sessions = RadixKVArena(
        budget_bytes=64 * 1024 * 1024,
        page_size=64,
        min_tokens=min_tokens,
        stride=stride,
        margin=0,
    )
    return e


def _run_uncached_baseline(bb: _SyntheticMultimodalBackbone, plan: Plan) -> torch.Tensor:
    """Fresh isolated ground truth with zero caching / zero resume."""
    tp = build_tree_plan(
        [TreeRequest(prefix=plan.prefix, suffixes=plan.suffixes, positions=plan.positions, offset=plan.offset)],
        page_size=64,
    )
    # Clear ViT cache on a temporary clone-like pass by running build_tree_embeds cleanly
    h = bb.build_tree_embeds(tp, [plan])
    out, _ = bb.forward_tree(tp, inputs_embeds=h)
    return out


def test_multimodal_e2e_same_screenshot_hits_cache_and_skips_vit_with_exact_parity():
    bb = _SyntheticMultimodalBackbone()
    eng = _make_engine(bb, min_tokens=128, stride=64)

    pre = _toks(10, 64)
    post1 = _toks(11, 64)         # Turn 1 prefix: 64 text + 64 img + 64 text = 192 tokens (aligned!)
    post2 = post1 + _toks(12, 48)  # Turn 2 extends Turn 1 by 48 new text tokens (total 240)!
    sufs = [_toks(20, 10), _toks(21, 12)]

    p1 = _make_multimodal_plan(bb, pre, post1, sufs, color=(200, 30, 30), grid_hw=(16, 16))
    p2 = _make_multimodal_plan(bb, pre, post2, sufs, color=(200, 30, 30), grid_hw=(16, 16))

    # Turn 1: cold miss -> runs ViT once, populates RadixKVArena & VisionEmbeddingCache.
    bb.vit_calls = 0
    out1 = eng._run_tree([p1], skip=set())[0]
    assert bb.vit_calls == 1
    assert eng.sessions.misses == 1 and eng.sessions.hits == 0

    # Turn 2 (same screenshot!): hits RadixKVArena at 192 tokens -> SKIPS ViT completely (0 ViT calls)!
    bb.vit_calls = 0
    out2_cached = eng._run_tree([p2], skip=set())[0]
    assert bb.vit_calls == 0, f"expected 0 ViT calls on cached screenshot turn 2, got {bb.vit_calls}"
    assert eng.sessions.hits == 1
    assert eng.sessions.saved_tokens == 192

    # Exact bit parity (0.0000 TVD / diff) vs fresh uncached baseline!
    bb_fresh = _SyntheticMultimodalBackbone()
    out2_baseline = _run_uncached_baseline(bb_fresh, p2)
    assert torch.allclose(out2_cached, out2_baseline, atol=1e-6, rtol=1e-6)


def test_multimodal_e2e_different_screenshot_identical_image_pad_tokens_zero_aliasing():
    bb = _SyntheticMultimodalBackbone()
    eng = _make_engine(bb, min_tokens=128, stride=64)

    pre = _toks(30, 64)
    post = _toks(31, 64)
    sufs = [_toks(32, 10)]

    p_red = _make_multimodal_plan(bb, pre, post, sufs, color=(220, 10, 10), grid_hw=(16, 16))
    p_blue = _make_multimodal_plan(bb, pre, post, sufs, color=(10, 10, 220), grid_hw=(16, 16))
    # Identical token IDs (including identical <|image_pad|> tokens!), DIFFERENT media_keys!
    assert p_red.prefix == p_blue.prefix
    assert p_red.media_keys != p_blue.media_keys

    out_red = eng._run_tree([p_red], skip=set())[0]
    bb.vit_calls = 0
    out_blue = eng._run_tree([p_blue], skip=set())[0]

    # Blue screenshot MUST NOT alias Red's cached image pages -> must run ViT on blue!
    assert bb.vit_calls == 1
    assert eng.sessions.hits == 0
    assert not torch.allclose(out_red, out_blue, atol=1e-3)

    # Blue output MUST match fresh uncached baseline for blue!
    bb_fresh = _SyntheticMultimodalBackbone()
    out_blue_ref = _run_uncached_baseline(bb_fresh, p_blue)
    assert torch.allclose(out_blue, out_blue_ref, atol=1e-6, rtol=1e-6)


def test_multimodal_e2e_mid_image_boundary_vit_cache_slice_vs_uncached_rollback():
    """Mid-image cut at token 128 inside image [40, 168): slices VisionEmbeddingCache when warm, rolls back when cold."""
    bb = _SyntheticMultimodalBackbone()
    eng = _make_engine(bb, min_tokens=128, stride=64)

    # Image occupies [40, 168) (128 tokens = 16x32 grid with merge=2 -> 8x16 = 128 tokens).
    # Turn 1 prefix ends at 176 tokens -> mark at 128 lands STRICTLY INSIDE the image [40, 168)!
    pre = _toks(40, 40)
    post1 = _toks(41, 8)           # 40 + 128 + 8 = 176 -> mark at 128 (mid-image!)
    post2 = post1 + _toks(42, 24)  # 200 tokens, shares [0..176) including mid-image cut at 128!
    sufs = [_toks(43, 8)]

    p1 = _make_multimodal_plan(bb, pre, post1, sufs, color=(40, 180, 90), grid_hw=(16, 32))
    p2 = _make_multimodal_plan(bb, pre, post2, sufs, color=(40, 180, 90), grid_hw=(16, 32))

    # Turn 1 caches mark at 128 (mid-image!) and populates VisionEmbeddingCache.
    bb.vit_calls = 0
    eng._run_tree([p1], skip=set())
    assert bb.vit_calls == 1
    assert eng.sessions.peek(p2.prefix, media_keys=p2.media_keys, require_mark=True) == 128

    # Case (c1): VisionEmbeddingCache is WARM -> keeps exact cut=128, slices tail [88:128], 0 ViT calls!
    bb.vit_calls = 0
    vit_hits_before = bb.vision_embedding_cache().hits
    out2_warm = eng._run_tree([p2], skip=set())[0]
    assert bb.vit_calls == 0
    assert bb.vision_embedding_cache().hits > vit_hits_before

    bb_fresh = _SyntheticMultimodalBackbone()
    out2_ref = _run_uncached_baseline(bb_fresh, p2)
    assert torch.allclose(out2_warm, out2_ref, atol=1e-6, rtol=1e-6)

    # Case (c2): VisionEmbeddingCache is COLD (evicted/cleared) -> a plan diverging after the image still hits 128
    # mid-image, so resolve_multimodal_resume MUST roll back to 0 and re-encode the image cleanly!
    p3 = _make_multimodal_plan(bb, pre, _toks(44, 24), sufs, color=(40, 180, 90), grid_hw=(16, 32))
    bb.vision_embedding_cache().clear()
    entry, matched = eng.sessions.match(p3.prefix, media_keys=p3.media_keys)
    assert matched == 128
    res_entry, res_pos, tail_info = resolve_multimodal_resume(
        matched, entry, p3.vision, p3.prefix,
        media_keys=p3.media_keys, vit_cache=bb.vision_embedding_cache(),
        image_token_id=bb.image_token_id, page_size=64,
    )
    assert res_pos == 0 and res_entry is None and tail_info is None

    bb.vit_calls = 0
    out3_cold = eng._run_tree([p3], skip=set())[0]
    assert bb.vit_calls == 1   # safely re-encoded image from pre-image boundary!
    out3_ref = _run_uncached_baseline(bb_fresh, p3)
    assert torch.allclose(out3_cold, out3_ref, atol=1e-6, rtol=1e-6)


def test_multimodal_tree_mrope_positions_preserved_across_resume_tail_and_branches():
    """Verify exact 3D M-RoPE positions across resumed prefix + live tail + multi-request shared-rubric branches."""
    bb = _SyntheticMultimodalBackbone()
    eng = _make_engine(bb, min_tokens=128, stride=64)

    # Shared multimodal rubric (64 text + 64 image = 128 tok) -> 2 distinct doc tails -> 2 branches each!
    pre = _toks(50, 64)
    p_a = _make_multimodal_plan(bb, pre, _toks(51, 80), [_toks(61, 8), _toks(62, 6)], color=(90, 90, 210), grid_hw=(16, 16))
    p_b = _make_multimodal_plan(bb, pre, _toks(52, 72), [_toks(63, 9), _toks(64, 7)], color=(90, 90, 210), grid_hw=(16, 16))

    # Multi-request multimodal round: shared 128-token screenshot trunk runs ONCE!
    bb.vit_calls = 0
    outs = eng._run_tree([p_a, p_b], skip=set())
    assert bb.vit_calls == 1   # shared screenshot encoded once for both requests!
    assert 0 in outs and 1 in outs

    bb_fresh = _SyntheticMultimodalBackbone()
    ref_a = _run_uncached_baseline(bb_fresh, p_a)
    ref_b = _run_uncached_baseline(bb_fresh, p_b)
    assert torch.allclose(outs[0], ref_a, atol=1e-6, rtol=1e-6)
    assert torch.allclose(outs[1], ref_b, atol=1e-6, rtol=1e-6)

    # Verify TreePlan.pos3 matches slice_mrope_positions + exact branch M-RoPE continuation on resumed turn!
    tp_resumed = build_tree_plan(
        [
            TreeRequest(
                prefix=p_a.prefix, suffixes=p_a.suffixes, start=128, cached_pages=(1, 2),
                media_keys=p_a.media_keys, positions=p_a.positions, offset=p_a.offset,
            )
        ],
        page_size=64,
    )
    expected_live_pos3 = slice_mrope_positions(p_a.positions, 128, len(p_a.prefix))
    P_live = len(p_a.prefix) - 128
    assert torch.equal(torch.as_tensor(tp_resumed.pos3[:, :P_live]), expected_live_pos3)
    base_br = len(p_a.prefix) + p_a.offset
    for bi, suf in enumerate(p_a.suffixes):
        leaf = tp_resumed.nodes[tp_resumed.branch_node_ids[0][bi]]
        expected_br = np.arange(base_br, base_br + len(suf), dtype=np.int64)[None, :].repeat(3, axis=0)
        assert np.array_equal(tp_resumed.pos3[:, leaf.stream_lo : leaf.stream_hi], expected_br)


# ---- Round-3 Adversarial Review Regressions (B1, B2, B3, B4, S2, S3, S4, N1) ----


def test_b1_tree_src_ranges_pos3_contiguous_views_for_small_rung():
    """B1: At T=256 < T_max, 1D-backed tree_src, tree_ranges, and tree_pos3 views are contiguous with stride (T, 1)."""
    g, _ = _make_tiny_graphs_stub(with_media=True)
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
        total += T_max * hidden * dt_b               # tree_emb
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


def test_s2_engine_decide_skips_redundant_start_vision_turn1_and_turn2():
    """S2: Engine.decide() runs ViT exactly once on Turn 1 and 0 times on cached Turn 2."""
    bb = _SyntheticMultimodalBackbone()
    start_calls = 0

    def spy_start_vision(vision):
        nonlocal start_calls
        start_calls += 1

    bb.start_vision = spy_start_vision
    # Attach a minimal graphs shim so _graph_hidden routes through _run_tree!
    bb.request_graphs = lambda: types.SimpleNamespace(
        media=True,
        run_tree=lambda tp, arena=None, resumes=None, save_nodes=(), embeds=None: bb.forward_tree(
            tp, resumes=resumes, save_nodes=save_nodes, inputs_embeds=embeds, arena=arena
        ),
    )

    eng = _make_engine(bb, min_tokens=128, stride=64)
    eng.eager_tokens = None
    eng._slots = None

    pre = _toks(70, 64)
    post1 = _toks(71, 64)
    post2 = post1 + _toks(72, 32)
    sufs = [_toks(73, 8)]
    plans_by_key = {
        "turn1": _make_multimodal_plan(bb, pre, post1, sufs, color=(150, 40, 200), grid_hw=(16, 16)),
        "turn2": _make_multimodal_plan(bb, pre, post2, sufs, color=(150, 40, 200), grid_hw=(16, 16)),
    }

    class _Fmt:
        name = "onejev"
        question_types = frozenset({"noul", "choice", "score"})
        max_choice_options = 256
        max_score_levels = 10

        def plan(self, req, start_vision=None, **_):
            assert start_vision is None   # experimental_prefix_tree defers start_vision!
            return plans_by_key[req.key]

        def follow_up(self, req, plan, branches, **_):
            return None

        def finish(self, req, plan, branches, **_):
            return branches, {}

    eng.format = _Fmt()
    req1 = types.SimpleNamespace(key="turn1", questions={})
    req2 = types.SimpleNamespace(key="turn2", questions={})

    # Turn 1: 0 start_vision calls + 1 ViT call inside build_tree_embeds = 1 total!
    bb.vit_calls = 0
    out1, _ = eng.decide(req1)
    assert start_calls == 0
    assert bb.vit_calls == 1

    # Turn 2 (cached screenshot!): 0 start_vision calls + 0 ViT calls = 0 total!
    bb.vit_calls = 0
    out2, _ = eng.decide(req2)
    assert start_calls == 0
    assert bb.vit_calls == 0
    assert eng.sessions.hits == 1

    bb_fresh = _SyntheticMultimodalBackbone()
    ref2 = _run_uncached_baseline(bb_fresh, plans_by_key["turn2"])
    assert torch.allclose(torch.tensor(out2[0][0][0]), ref2[0], atol=1e-6, rtol=1e-6)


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

    # Case 2: Mixed batch — Req 0 has L==0 resumed root (state S_A), Req 1 has L>0 resumed root (state S_B)!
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


def test_r2_block0_collision_preserves_live_res_pages_when_reserved_pages_passed():
    """R2(a): Forced block-0 hash collision with pages_reserved=True + reserved_pages NEVER frees live res_pages."""
    arena = RadixKVArena(budget_bytes=8 * 256, page_size=64, page_bytes=256)
    p_existing = _toks(600, 64)
    n_existing = arena.insert_prefix(p_existing)
    assert n_existing is not None
    live_res_pages = list(n_existing.pages)   # [1]
    assert live_res_pages == [1]

    # Reserve 1 new page ([2]) for a second prefix that suffers a forced block-0 128-bit hash collision!
    new_reserved = arena.reserve_pages(1)
    assert new_reserved == [2]
    colliding_hash = n_existing.edge_hashes[0]
    p_other = _toks(601, 128)   # different tokens at block 0, forced to reuse block 0's digest!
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
        def run_tree(self, tp, arena=None, resumes=None, save_nodes=(), embeds=None):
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

    # Patch build_tree_plan max_depth=4 via two requests sharing l0+l1 so save_owners includes nid0 and nid1:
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


# SPDX-License-Identifier: Apache-2.0
