"""End-to-end tests for multimodal prefix-tree resume, VisionEmbeddingCache, M-RoPE slicing, and start_vision skip."""
from __future__ import annotations

import io
import types

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from PIL import Image

from flide.backbones.qwen35.decoder import Qwen35
from flide.backbones.qwen35.graphs import TREE_LADDER, RequestGraphs
from flide.backbones.qwen35.vision import (
    mrope_positions,
    resolve_multimodal_resume,
    slice_mrope_positions,
)
from flide.formats.base import Plan, Read
from flide.kernels.attention_tree import attention_tree_ref
from flide.kernels.gdn_tree import gdn_tree_forward_ref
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

    def resolve_media_resume(self, matched_pos, entry, vision, prefix_ids, media_keys, page_size):
        return Qwen35.resolve_media_resume(self, matched_pos, entry, vision, prefix_ids, media_keys, page_size)

    def _encode_vision_indices(self, vision, kind, kind_indices, all_kind_grids, out_dtype):
        return Qwen35._encode_vision_indices(self, vision, kind, kind_indices, all_kind_grids, out_dtype)

    def build_tree_embeds(self, tree_plan, sub_plans):
        return Qwen35.build_tree_embeds(self, tree_plan, sub_plans)

    def flush_caches(self):
        return Qwen35.flush_caches(self)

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


def test_mtree_buffers_invalidation_and_embeds_staging():
    D_hidden, n_kv, head_dim = 32, 2, 16
    g = RequestGraphs.__new__(RequestGraphs)
    lin_attn = types.SimpleNamespace(
        key_dim=16, value_dim=16, num_k_heads=2, num_v_heads=2,
        head_k_dim=8, head_v_dim=8,
        A_log=torch.zeros(2), dt_bias=torch.zeros(2),
    )
    g.bb = types.SimpleNamespace(
        layers=[
            types.SimpleNamespace(linear_attn=lin_attn),
            types.SimpleNamespace(self_attn=types.SimpleNamespace(head_dim=head_dim, scaling=head_dim ** -0.5)),
        ],
        layer_types=["linear_attention", "full_attention"],
        config=types.SimpleNamespace(hidden_size=D_hidden, head_dim=head_dim),
        _w=[{}, {"heads": (4, n_kv)}],
        device=torch.device("cpu"),
        dtype=torch.float32,
        float32_residual=False,
        midloop=None,
    )
    g.lm = types.SimpleNamespace()
    g.device = torch.device("cpu")
    g.dtype = torch.float32
    g.media = False
    g.graphs = {}
    g.failed = set()
    g._tree = None
    g._tree_arena = None
    g._tree_ladder = TREE_LADDER
    g._tree_ready = False

    arena1 = RadixKVArena(
        budget_bytes=2 * 1024 * 1024, page_size=64, layers={1: ((2, 16), (2, 16))},
        device="cpu", dtype=torch.float32,
    )
    tb = g._tree_buffers(arena=arena1, need_emb=True)
    assert tb["tree_emb"].shape == (TREE_LADDER[-1], D_hidden)

    # Rebinding arena invalidates both ("tree", T) and ("mtree", T) graphs, preserving ("flat", T).
    g.graphs[("tree", 256)] = object()
    g.graphs[("mtree", 256)] = object()
    g.graphs[("flat", 256)] = object()
    arena2 = RadixKVArena(
        budget_bytes=2 * 1024 * 1024, page_size=64, layers={1: ((2, 16), (2, 16))},
        device="cpu", dtype=torch.float32,
    )
    g.attach_tree_arena(arena2)
    assert ("tree", 256) not in g.graphs and ("mtree", 256) not in g.graphs
    assert ("flat", 256) in g.graphs

    # Staging with embeds copies [:T_real] and zeroes [T_real:T].
    shared = _toks(80, 64)
    plan = build_tree_plan(
        [
            TreeRequest(prefix=shared, suffixes=[_toks(81, 8)]),
            TreeRequest(prefix=shared, suffixes=[_toks(82, 8)]),
        ],
        page_size=64,
        max_depth=3,
    )
    T = 256
    tb["tree_emb"][:T].fill_(99.0)
    embeds = torch.randn(plan.packed_tokens, D_hidden)
    info = g._stage_tree_host(plan, T, arena=arena2, embeds=embeds)
    assert info is not None
    assert torch.equal(tb["tree_emb"][: plan.packed_tokens], embeds)
    assert (tb["tree_emb"][plan.packed_tokens : T] == 0).all()


def test_build_tree_embeds_raises_on_missing_vision_grid():
    bb = _SyntheticMultimodalBackbone()
    # 2 image spans in mm_token_type_ids but only 1 row in image_grid_thw -> second span has gr=None.
    prefix = [10] * 16 + [bb.image_token_id] * 4 + [20] * 16 + [bb.image_token_id] * 4 + [30] * 24
    mm_types = [0] * 16 + [1] * 4 + [0] * 16 + [1] * 4 + [0] * 24
    vision = {
        "mm_token_type_ids": torch.tensor([mm_types]),
        "image_grid_thw": torch.tensor([[1, 4, 4]], dtype=torch.long),
    }
    p = Plan(prefix=prefix, suffixes=[[99, 100]], reads=(Read(None),), vision=vision)
    tp = build_tree_plan([TreeRequest(prefix=p.prefix, suffixes=p.suffixes)], page_size=64, max_depth=3)
    with pytest.raises(ValueError, match="missing vision grid_thw"):
        bb.build_tree_embeds(tp, [p])


def test_flush_caches_drops_the_vision_embeddings():
    """/flush_cache (Engine.flush_caches) empties the vision embeddings as well: the same picture is encoded again."""
    bb = _SyntheticMultimodalBackbone()
    eng = _make_engine(bb, min_tokens=128, stride=64)
    eng.streams = None
    p = _make_multimodal_plan(bb, _toks(10, 64), _toks(11, 64), [_toks(20, 10)], color=(200, 30, 30))
    eng._run_tree([p], skip=set())
    eng.flush_caches()
    assert eng.sessions.used == 0
    bb.vit_calls = 0
    eng._run_tree([p], skip=set())
    assert bb.vit_calls == 1


def test_tree_round_outside_its_graphs_reports_packed():
    """A shared round its graphs cannot hold (130 reads a request) runs forward_tree eagerly, and says so."""
    bb = _SyntheticMultimodalBackbone()
    eager = []
    forward_tree = bb.forward_tree
    bb.forward_tree = lambda plan, **kw: (eager.append(plan.packed_tokens), forward_tree(plan, **kw))[1]
    eng = _make_engine(bb)
    eng._slots = None
    g = RequestGraphs.__new__(RequestGraphs)
    g.device, g.bb, g._tree_ladder, g.graphs = bb.device, bb, TREE_LADDER, {}

    class TreeOnly:   # the tree's graphs alone: these requests run nothing else
        run_tree = g.run_tree
        tree_way = property(lambda self: g.tree_way)

    bb.request_graphs = lambda: TreeOnly()
    plans = [Plan(_toks(1, 256) + _toks(i + 3, 12), [[7 + i]] * 130, (Read(None),)) for i in range(2)]
    _, paths = eng.forward(plans, "batch")
    assert len(eager) == 1 and not g.graphs
    assert paths == ["packed", "packed"]

# SPDX-License-Identifier: Apache-2.0
