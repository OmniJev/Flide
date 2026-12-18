"""Multimodal RadixKVArena: compressed-byte hashing, distinct screenshots, mid-image tail slicing, M-RoPE slicing."""
from __future__ import annotations

import array
import base64
import io
import types

import pytest
import torch
from PIL import Image

from flide import settings
from flide.backbones.qwen35.vision import (
    VisionEmbeddingCache,
    mrope_positions,
    safe_multimodal_resume_cut,
    slice_mrope_positions,
)
from flide.api.schema import ChoiceQuestion, SystemOneRequest
from flide.runtime.radix_arena import RadixKVArena
from flide_onejev.format import OneJev
from flide_onejev.media import MediaError, compute_media_block_keys, lazy_image_size, media_digest_bytes
from flide_onejev.prompt import DEFAULT_STYLE


def _png_bytes(color: tuple[int, int, int], size: tuple[int, int] = (56, 56)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", size, color=color).save(buf, format="PNG")
    return buf.getvalue()


def test_media_digest_lazy_size_and_fallbacks():
    red_png = _png_bytes((220, 20, 20), (84, 56))
    blue_png = _png_bytes((20, 20, 220), (84, 56))

    assert lazy_image_size(red_png) == (84, 56)

    b64_red = "data:image/png;base64," + base64.b64encode(red_png).decode()
    b64_blue = "data:image/png;base64," + base64.b64encode(blue_png).decode()
    d_red, sz_red = media_digest_bytes({"type": "image", "data": b64_red})
    d_blue, sz_blue = media_digest_bytes({"type": "image", "data": b64_blue})
    assert sz_red == (84, 56) and sz_blue == (84, 56)
    assert d_red != d_blue

    # PIL.Image fallback produces distinct deterministic digests without re-encoding to PNG.
    im1 = Image.new("RGB", (28, 28), color=(10, 20, 30))
    im2 = Image.new("RGB", (28, 28), color=(10, 20, 31))
    dp1, sp1 = media_digest_bytes(im1)
    dp2, sp2 = media_digest_bytes(im2)
    assert sp1 == (28, 28) and sp2 == (28, 28) and dp1 != dp2

    # URL fallback rejects remote URLs by default (matching open_image) and hashes canonical URL when allow_urls=True.
    try:
        media_digest_bytes({"type": "image", "url": "https://example.com/screen1.png"})
    except MediaError:
        pass
    else:
        raise AssertionError("expected MediaError when allow_urls defaults to False")
    du1, su1 = media_digest_bytes({"type": "image", "url": "https://example.com/screen1.png"}, allow_urls=True)
    du2, su2 = media_digest_bytes({"type": "image", "url": "https://example.com/screen2.png"}, allow_urls=True)
    assert su1 is None and su2 is None and du1 != du2


def test_distinct_screenshots_never_collide_on_identical_image_pad_tokens():
    arena = RadixKVArena(budget_bytes=8 * 1024 * 1024, page_size=64, page_bytes=256)
    # Identical token stream: 64 text preamble + 128 <|image_pad|> tokens (id=151655) + 64 text tail.
    IMG_PAD = 151655
    tokens = list(range(100, 164)) + [IMG_PAD] * 128 + list(range(300, 364))

    d_red, _ = media_digest_bytes(_png_bytes((220, 10, 10)))
    d_blue, _ = media_digest_bytes(_png_bytes((10, 10, 220)))

    mk_red = compute_media_block_keys(tokens, [(64, 192, d_red)], page_size=64)
    mk_blue = compute_media_block_keys(tokens, [(64, 192, d_blue)], page_size=64)

    arena.insert_prefix(tokens, media_keys=mk_red)

    # Same screenshot matches full 256 tokens; different screenshot stops strictly before image at 64 tokens!
    h_same = arena.match_and_pin(tokens + [999], media_keys=mk_red)
    assert h_same.matched_tokens == 256
    arena.unpin_on_event(h_same)

    h_diff = arena.match_and_pin(tokens + [999], media_keys=mk_blue)
    assert h_diff.matched_tokens == 64
    arena.unpin_on_event(h_diff)


def test_mid_image_boundary_vit_tail_slicing_and_mrope_slicing():
    # Suppose an image occupies tokens [40, 168) (128 tokens) and radix cut lands at token 128 (inside the image!).
    spans = [(40, 168)]
    cut_with_vit, tail_info = safe_multimodal_resume_cut(128, spans, has_vit_cache=True)
    assert cut_with_vit == 128
    assert tail_info == (0, 88)   # image 0, slice tail rows [88:128] (40 rows)

    # Without ViT cache, safely rolls back to page-aligned pre-image boundary (token 0).
    cut_no_vit, tail_none = safe_multimodal_resume_cut(128, spans, has_vit_cache=False)
    assert cut_no_vit == 0
    assert tail_none is None

    # Multi-image rollback cascade: [10, 80) + [85, 200) at cut=128 must roll past BOTH images to 0 (never 64!).
    cut_multi, _ = safe_multimodal_resume_cut(128, [(10, 80), (85, 200)], has_vit_cache=False)
    assert cut_multi == 0

    # Verify VisionEmbeddingCache stores cloned tensors (immune to static CUDA graph overwrite).
    vit_cache = VisionEmbeddingCache(max_bytes=4 * 1024 * 1024)
    digest, _ = media_digest_bytes(_png_bytes((50, 150, 200)))
    emb = torch.randn(128, 32)
    expected_tail = emb[88:].clone()
    vit_cache.put(digest, (1, 16, 16), emb)
    emb.zero_()   # mutate caller buffer after put()
    tail = vit_cache.get_slice(digest, (1, 16, 16), 88)
    assert tail is not None and tail.shape == (40, 32)
    assert torch.equal(tail, expected_tail)

    # Missing file raises MediaError (HTTP 422), not raw OSError (HTTP 500).
    try:
        media_digest_bytes("/nonexistent/path/to/image.png")
    except MediaError:
        pass
    else:
        raise AssertionError("expected MediaError for nonexistent local path")

    # Verify M-RoPE positions slicing matches full mrope_positions()[:, start:end] identically.
    types = [0] * 40 + [1] * 16 + [0] * 40   # 4x4 merged grid = 16 vision tokens
    grid = torch.tensor([[1, 8, 8]], dtype=torch.long)
    pos3, offset = mrope_positions(types, grid, None, merge=2)
    assert pos3.shape == (3, 96)
    sliced = slice_mrope_positions(pos3, 48, 96)
    assert sliced.shape == (3, 48)
    assert torch.equal(sliced, pos3[:, 48:96])


def test_media_digest_bytes_negative_guards(monkeypatch, tmp_path):
    monkeypatch.setattr(settings, "max_media_bytes", 16)

    # Oversize raw bytes and multi-byte memoryview (len=8 <= 16, nbytes=32 > 16).
    with pytest.raises(MediaError, match="larger than"):
        media_digest_bytes(b"x" * 17)
    mv = memoryview(array.array("I", [1] * 8))
    assert len(mv) == 8 and mv.nbytes == 32
    with pytest.raises(MediaError, match="larger than"):
        media_digest_bytes(mv)

    # Oversize local file (st_size > max_media_bytes).
    big_file = tmp_path / "big.png"
    big_file.write_bytes(b"z" * 32)
    with pytest.raises(MediaError, match="larger than"):
        media_digest_bytes(str(big_file))

    # Path traversal outside root.
    monkeypatch.setattr(settings, "max_media_bytes", 1024 * 1024)
    root = tmp_path / "allowed"
    root.mkdir()
    outside = tmp_path / "secret.png"
    outside.write_bytes(_png_bytes((1, 2, 3), (8, 8)))
    with pytest.raises(MediaError, match="outside the media root"):
        media_digest_bytes("../secret.png", root=root)

    # Invalid video fps values (-1, NaN, inf, non-numeric) raise MediaError; 0 defaults to 1.0 (matching media.py:151).
    frame = _png_bytes((10, 20, 30), (8, 8))
    for bad_fps in (-1.0, float("nan"), float("inf"), "not-a-number"):
        with pytest.raises(MediaError, match="video fps"):
            media_digest_bytes({"type": "video", "frames": [frame], "fps": bad_fps})
    d0, _ = media_digest_bytes({"type": "video", "frames": [frame], "fps": 0})
    d1, _ = media_digest_bytes({"type": "video", "frames": [frame], "fps": 1.0})
    assert d0 == d1


def test_onejev_plan_gates_attach_media_keys_and_skips_remote_urls(monkeypatch):
    monkeypatch.setattr(settings, "experimental_prefix_tree", False)
    png_uri = "data:image/png;base64," + base64.b64encode(_png_bytes((90, 120, 150), (16, 16))).decode()
    prefix_ids = [10] * 16 + [151655] * 4 + [20] * 44
    mm_types = [0] * 16 + [1] * 4 + [0] * 44

    def _make_fmt(enabled: bool):
        fmt = OneJev.__new__(OneJev)
        fmt.has_vision = True
        fmt.vision_ids = frozenset({151655})
        fmt.tokenizer = types.SimpleNamespace(convert_ids_to_tokens=lambda _ids: ["<|image_pad|>"])
        fmt.max_branch_tokens = 4096
        fmt.max_request_tokens = 4096
        fmt.max_slots = 32
        fmt.style = DEFAULT_STYLE
        fmt.attention = "causal"
        fmt.media_root = None
        fmt.allow_local_paths = True
        fmt.allow_media_urls = True
        fmt._prefix_and_suffix_media = lambda state, rendered, items, sv: (
            list(prefix_ids), [[99, 100]], "prompt", {"mm_token_type_ids": torch.tensor([mm_types])}
        )
        if enabled:
            fmt._prefix_tree_media_keys = True
        return fmt

    q = ChoiceQuestion(type="choice", instructions="pick", criteria={"a": "A", "b": "B"})
    req_data = SystemOneRequest(state="<image:1>", questions={"q1": q}, media=[{"type": "image", "data": png_uri}])

    # Default path OFF: _attach_media_keys is skipped, vision is not mutated, media_keys is None.
    fmt_off = _make_fmt(enabled=False)
    called = False
    orig_attach = fmt_off._attach_media_keys

    def _spy(*a, **kw):
        nonlocal called
        called = True
        return orig_attach(*a, **kw)

    fmt_off._attach_media_keys = _spy
    plan_off = fmt_off.plan(req_data)
    assert called is False
    assert plan_off.media_keys is None
    assert "media_digests" not in plan_off.vision and "media_spans" not in plan_off.vision

    # Prefix-tree ON (and preserved across for_thread()): inline media gets content digests, remote URLs are skipped.
    fmt_on = _make_fmt(enabled=True)
    twin = fmt_on.for_thread()
    assert getattr(twin, "_prefix_tree_media_keys", False) is True
    plan_on = twin.plan(req_data)
    assert plan_on.media_keys is not None and 0 in plan_on.media_keys
    assert "media_digests" in plan_on.vision and "media_spans" in plan_on.vision

    req_url = SystemOneRequest(
        state="<image:1>",
        questions={"q1": q},
        media=[{"type": "image", "url": "https://example.com/mutable.png"}],
    )
    plan_url = twin.plan(req_url)
    assert plan_url.media_keys is None
    assert "media_digests" not in plan_url.vision and "media_spans" not in plan_url.vision


# SPDX-License-Identifier: Apache-2.0
