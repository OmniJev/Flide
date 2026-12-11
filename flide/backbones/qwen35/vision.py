"""The Qwen3.5 vision tower for one request at a time, from CUDA graphs.

At batch size one the tower is bound by kernel launches (a 280-patch screenshot runs
almost all of its eager time in launches). Everything that depends only on the image grids (interpolated position
embeddings, rotary cos / sin, the attention segments) is computed once per set of grids with transformers'
own helpers; the patch embedding, the blocks and the merger are captured as one graph per set of grids and
replayed. An agent works at a fixed screen size, so one capture serves a whole episode; the least recently
used graphs are dropped beyond `max_graphs`.

The blocks read the checkpoint's own weights through fused steps (kernels/vision.py): the patch embedding as one
matrix product, LayerNorm together with the residual add before it, the queries' and keys' rotary embedding in one
kernel, attention from flide's kernel (every token of an image or video frame sees the others, no copies to
heads-first layouts); about 10 kernels a block where transformers runs about 25. The merger is the checkpoint's
module.
"""
from __future__ import annotations

from collections import OrderedDict
import hashlib
import threading
from typing import Sequence

import numpy as np
import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel
from transformers.models.qwen3_5 import modeling_qwen3_5 as M

from ...kernels import attention as attn_kernel
from ...kernels import vision as vk
from ..parallel import capture_mode, capturing


def patchify(img: torch.Tensor, patch: int, merge: int, temporal: int) -> torch.Tensor:
    """[3, H, W] -> [H * W / patch^2, 3 * temporal * patch^2]: the image processor's patch layout (Qwen2VL `patchify`,
    the same reshape, permute and temporal repeat), on whatever device the image is."""
    C, H, W = img.shape
    gh, gw = H // patch, W // patch
    x = img.reshape(1, C, gh // merge, merge, patch, gw // merge, merge, patch).permute(0, 2, 5, 3, 6, 1, 4, 7)
    return x.unsqueeze(6).expand(-1, -1, -1, -1, -1, -1, temporal, -1, -1).reshape(gh * gw, C * temporal * patch * patch)


def mrope_positions(types, image_grid, video_grid, merge: int):
    """M-RoPE positions [3, P] of a prefix and the offset of the token after it (position P + offset), as the
    checkpoint's `get_rope_index` gives them for one sequence, from its token types (0 text, 1 image, 2 video): runs
    of text count on from the current position; each run of vision tokens takes the next grid (videos one frame
    each) at (frame, row, column) of the merged grid plus the current position, which then moves on by the merged
    grid's longer side. Vectorized: transformers walks the tokens in Python (about 0.8 ms a screenshot request)."""
    types = np.asarray(types)
    n = len(types)
    frames = []
    if video_grid is not None:
        frames = [(1, int(h), int(w)) for t, h, w in video_grid.tolist() for _ in range(int(t))]
    grids = {1: iter(image_grid.tolist() if image_grid is not None else []), 2: iter(frames)}
    cuts = np.flatnonzero(np.diff(types)) + 1
    starts, ends = np.concatenate([[0], cuts]), np.concatenate([cuts, [n]])
    pos = np.empty((3, n), np.int64)
    cur = 0
    for a, e in zip(starts.tolist(), ends.tolist()):
        kind = int(types[a])
        if kind == 0:
            pos[:, a:e] = np.arange(cur, cur + e - a)
            cur += e - a
            continue
        t, h, w = next(grids[kind])
        gh, gw = h // merge, w // merge
        if e - a != t * gh * gw:
            raise ValueError(f"{e - a} vision tokens for a grid of {t * gh * gw}")
        tt, hh, ww = np.meshgrid(np.arange(t), np.arange(gh), np.arange(gw), indexing="ij")
        pos[:, a:e] = np.stack([tt.ravel(), hh.ravel(), ww.ravel()]) + cur
        cur += max(h, w) // merge
    return torch.from_numpy(pos), int(pos.max()) + 1 - n if n else 0


def resized(img: torch.Tensor, size) -> torch.Tensor:
    """[3, h, w] uint8 at `size` (height, width), as the image processor resizes it (torch's antialiased bicubic for
    uint8): on the GPU by kernels/vision.resize_u8, bit for bit the same pixels, else torch's own CPU kernel."""
    if size is None or tuple(size) == tuple(img.shape[-2:]):
        return img
    if img.is_cuda:
        return vk.resize_u8(img, *size)
    return F.interpolate(img[None], size=tuple(size), mode="bicubic", align_corners=False, antialias=True)[0]


def pixels(v: dict, pix: str, device) -> torch.Tensor:
    """A request's pixel patches on `device`, float32 as the image processor gives them. They may come normalized
    (`pix`), as the processor's patches before rescaling and normalization (`pix`_u8: uint8, a quarter of the bytes),
    or for images as uint8 [3, H, W] each before the processor's patch reshuffle (`pixel_images_u8`, half the bytes of
    the patches, which repeat every pixel `temporal` times), resized here first when `pixel_resize` gives the sizes
    (then they come as decoded), reshuffled here; uint8 inputs are normalized as the processor does it (float32,
    subtract the per-column mean, divide by the standard deviation, `pixel_scale`), so the values are the same bits."""
    imgs = v.get("pixel_images_u8") if pix == "pixel_values" else None
    if imgs is not None:
        sizes = v.get("pixel_resize") or [None] * len(imgs)
        up = (lambda x: x.pin_memory().to(device, non_blocking=True)) if torch.device(device).type == "cuda" else \
            (lambda x: x.to(device))   # through pinned memory the host does not wait for the copy
        u8 = torch.cat([patchify(resized(up(x), s), *v["pixel_patch"]) for x, s in zip(imgs, sizes)])
    else:
        u8 = v.get(pix + "_u8")
        if u8 is None:
            return v[pix].to(device)
        u8 = u8.to(device, non_blocking=True)
    mean, std = (t.to(device, non_blocking=True) for t in v["pixel_scale"])
    return (u8.float() - mean) / std


def _segment_attention(q, k, v, segs, scale: float) -> torch.Tensor:
    """[n, H, D] each; every token sees the tokens of its own segment. PyTorch's attention, cuDNN first."""
    order = [SDPBackend.CUDNN_ATTENTION, SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH]
    heads = lambda x: x.transpose(0, 1)[None]
    with sdpa_kernel(order, set_priority=True):
        if len(segs) == 1:
            return F.scaled_dot_product_attention(heads(q), heads(k), heads(v), scale=scale)[0].transpose(0, 1)
        o = torch.empty_like(q)
        for a, e in segs:
            o[a:e] = F.scaled_dot_product_attention(heads(q[a:e]), heads(k[a:e]), heads(v[a:e]),
                                                    scale=scale)[0].transpose(0, 1)
        return o


class VisionGraphs:
    def __init__(self, vlm, max_graphs: int = 8, residual32: bool = False, tf32: bool = False):
        """`residual32`: the residual stream in float32 between the blocks, each norm's output rounded once for the
        16-bit products that read it (the merger's norm too). `tf32`: a float32 tower's products on TF32 tensor cores
        (captured so; the rest of the process keeps its own setting)."""
        self.residual32 = residual32
        self.tf32 = tf32
        self.visual = vlm.visual
        self.config = self.visual.config
        self.max_graphs = max_graphs
        self.pool = torch.cuda.graph_pool_handle()
        self.graphs: OrderedDict = OrderedDict()

    def _grid_constants(self, grid: torch.Tensor):
        v = self.visual
        idx, w = M.get_vision_interpolation_indices_and_weights(
            grid, num_grid_per_side=v.num_grid_per_side, mode=v.interpolation_mode,
            align_corners=v.interpolation_align_corners, spatial_merge_size=self.config.spatial_merge_size, kwargs={})
        pos_ids = M.get_vision_position_ids(grid, v.spatial_merge_size, kwargs={})
        pos = (v.pos_embed(idx) * w[:, :, None]).sum(1)
        dummy = torch.zeros(1, device=pos.device, dtype=v.patch_embed.proj.weight.dtype)
        rotary = v.rotary_emb if hasattr(v, "rotary_emb") else v.rotary_pos_emb   # renamed in transformers 5.26
        cos, sin = rotary(dummy, pos_ids)
        # attention metadata: every token of a segment (an image, a video frame) sees the others
        seg = (grid[:, 1] * grid[:, 2]).repeat_interleave(grid[:, 0]).to(pos.device)
        n = int(seg.sum())
        job = torch.repeat_interleave(torch.arange(seg.shape[0], device=pos.device), seg)
        ends = torch.cumsum(seg, 0)
        lo = (ends - seg)[job]
        hi = ends[job]
        meta = (job.int(), torch.full((n,), -1, dtype=torch.int32, device=pos.device),
                torch.zeros(n, dtype=torch.int32, device=pos.device))
        cfg = attn_kernel.config(pos.device, dummy.dtype, v.blocks[0].attn.head_dim)
        zero = torch.zeros_like(lo)
        R = attn_kernel.block_ranges(lo, hi, zero, zero, cfg["BLOCK_M"], cfg["BLOCK_N"], exact=True)
        # in 16 bits each segment is a plain full attention, which PyTorch's fused kernels (cuDNN, flash) run at about
        # twice our kernel's rate on an H200 and at any head size (the 9B's 72); float32 keeps our kernel
        segs = None
        if dummy.dtype in (torch.bfloat16, torch.float16):
            e = torch.cumsum(seg, 0).tolist()
            segs = list(zip([0] + e[:-1], e))
        return pos, cos.float().contiguous(), sin.float().contiguous(), meta, R, cfg, segs

    def _body(self, pixels, consts):
        pos, cos, sin, meta, R, cfg, segs = consts
        v = self.visual
        pe = v.patch_embed.proj
        n = pixels.shape[0]
        x = F.linear(pixels.reshape(n, -1).to(pe.weight.dtype), pe.weight.reshape(pe.weight.shape[0], -1), pe.bias)
        blocks = v.blocks
        dt = x.dtype
        od = dt if self.residual32 else None   # the norms' output: the products' 16 bits under a float32 stream
        if self.residual32:
            x = x.float()
        h, x = vk.layer_norm(x, blocks[0].norm1.weight, blocks[0].norm1.bias, blocks[0].norm1.eps,
                             residual=pos.to(x.dtype), out_dtype=od)
        for bi, blk in enumerate(blocks):
            a = blk.attn
            qkv = F.linear(x, a.qkv.weight, a.qkv.bias).view(n, 3, a.num_heads, -1)
            q, k = vk.rope(qkv, cos, sin)
            if segs is None:
                o = attn_kernel.attention(q, k, qkv[:, 2], k, qkv[:, 2], meta, meta, meta, R, a.scaling, 0, cfg)
            else:
                o = _segment_attention(q, k, qkv[:, 2], segs, a.scaling)
            d = F.linear(o.view(n, -1), a.proj.weight, a.proj.bias)
            h, x = vk.layer_norm(h, blk.norm2.weight, blk.norm2.bias, blk.norm2.eps, residual=d, out_dtype=od)
            mlp = blk.mlp
            # cuBLAS's bias-and-GELU epilogue approximates tanh too coarsely here (float32 features 4x further from a
            # float64 truth than transformers'), so the GELU stays a kernel of its own
            y = F.gelu(F.linear(x, mlp.linear_fc1.weight, mlp.linear_fc1.bias), approximate="tanh")
            d = F.linear(y, mlp.linear_fc2.weight, mlp.linear_fc2.bias)
            if bi + 1 < len(blocks):
                nxt = blocks[bi + 1].norm1
                h, x = vk.layer_norm(h, nxt.weight, nxt.bias, nxt.eps, residual=d, out_dtype=od)
            else:
                h = h + d
        if not self.residual32:
            return v.merger(h)
        m = v.merger   # its norm on the float32 stream, rounded once for fc1
        x = h.view(-1, m.hidden_size) if m.use_postshuffle_norm else h
        x = vk.layer_norm(x.contiguous(), m.norm.weight, m.norm.bias, m.norm.eps, out_dtype=dt).view(-1, m.hidden_size)
        return m.linear_fc2(m.act_fn(m.linear_fc1(x)))

    @torch.inference_mode()
    def __call__(self, pixels: torch.Tensor, grid: torch.Tensor) -> torch.Tensor:
        """Merged vision features [tokens, hidden] for the images (or video) of one request (grids best on the host:
        the graph is looked up by them without waiting for the device)."""
        key = (tuple(map(tuple, grid.tolist())), tuple(pixels.shape), pixels.dtype)
        entry = self.graphs.get(key)
        if entry is None:
            keep = torch.backends.cuda.matmul.allow_tf32
            torch.backends.cuda.matmul.allow_tf32 = self.tf32 or keep   # the graph keeps the products it captured
            try:
                consts = self._grid_constants(grid.to(pixels.device))
                buf = torch.empty_like(pixels)
                buf.copy_(pixels)
                for _ in range(2):
                    self._body(buf, consts)
                torch.cuda.synchronize()
                g = torch.cuda.CUDAGraph()
                with capturing(g, self.pool, capture_mode()):
                    out = self._body(buf, consts)
                torch.cuda.synchronize()
            finally:
                torch.backends.cuda.matmul.allow_tf32 = keep
            entry = self.graphs[key] = (g, buf, out, consts)
            while len(self.graphs) > self.max_graphs:
                self.graphs.popitem(last=False)
        else:
            self.graphs.move_to_end(key)
        g, buf, out, *_ = entry
        buf.copy_(pixels)
        g.replay()
        return out.clone()


class VisionEmbeddingCache:
    """Bounded LRU cache of merged vision tower embeddings keyed by `(media_digest, grid_thw)`.

    Supports:
      1. Skipping the vision tower completely on cached screenshots (both causal and bidirectional backbones).
      2. Exact mid-image tail slicing (`get_slice(key, offset, count)`) when a RadixKVArena page cut falls inside an
         image span, avoiding re-running ViT or corrupting patch alignment.
    """

    def __init__(self, max_bytes: int = 256 * 2 ** 20):
        self.max_bytes = max(0, int(max_bytes))
        self.used_bytes = 0
        self._lock = threading.Lock()
        self._entries: OrderedDict[tuple[bytes, tuple], torch.Tensor] = OrderedDict()
        self.hits = 0
        self.misses = 0

    @staticmethod
    def _nbytes(t: torch.Tensor) -> int:
        return int(t.numel() * t.element_size())

    def contains(self, media_digest: bytes, grid_thw: tuple) -> bool:
        """Read-only membership check without mutating LRU order or hit/miss telemetry."""
        key = (bytes(media_digest), tuple(grid_thw))
        with self._lock:
            return key in self._entries

    def get(self, media_digest: bytes, grid_thw: tuple) -> torch.Tensor | None:
        key = (bytes(media_digest), tuple(grid_thw))
        with self._lock:
            val = self._entries.get(key)
            if val is None:
                self.misses += 1
                return None
            self._entries.move_to_end(key)
            self.hits += 1
            return val

    def get_slice(
        self,
        media_digest: bytes,
        grid_thw: tuple,
        start_row: int,
        end_row: int | None = None,
    ) -> torch.Tensor | None:
        """Return rows `[start_row : end_row]` of a cached vision embedding for mid-image resume tail slicing."""
        emb = self.get(media_digest, grid_thw)
        if emb is None:
            return None
        stop = emb.shape[0] if end_row is None else int(end_row)
        if start_row < 0 or stop > emb.shape[0] or start_row > stop:
            raise ValueError(f"mid-image slice [{start_row}, {stop}) outside embedding of {emb.shape[0]} rows")
        return emb[start_row:stop]

    def put(self, media_digest: bytes, grid_thw: tuple, embedding: torch.Tensor) -> None:
        if self.max_bytes <= 0:
            return
        nb = self._nbytes(embedding)
        if nb > self.max_bytes:
            return
        key = (bytes(media_digest), tuple(grid_thw))
        # Clone so static CUDA-graph output buffers cannot overwrite cached embeddings on the next replay.
        stored = embedding.detach().clone()
        with self._lock:
            old = self._entries.pop(key, None)
            if old is not None:
                self.used_bytes -= self._nbytes(old)
            while self.used_bytes + nb > self.max_bytes and self._entries:
                _, victim = self._entries.popitem(last=False)
                self.used_bytes -= self._nbytes(victim)
            self._entries[key] = stored
            self.used_bytes += nb

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()
            self.used_bytes = 0


def slice_mrope_positions(pos3: torch.Tensor, start: int, end: int | None = None) -> torch.Tensor:
    """Slice `[3, P]` M-RoPE positions for a multimodal prefix resuming at token `start` through `end`."""
    if pos3.ndim != 2 or pos3.shape[0] != 3:
        raise ValueError(f"expected [3, P] M-RoPE positions, got shape {tuple(pos3.shape)}")
    stop = pos3.shape[1] if end is None else int(end)
    if start < 0 or stop > pos3.shape[1] or start > stop:
        raise ValueError(f"M-RoPE slice [{start}, {stop}) outside prefix length {pos3.shape[1]}")
    return pos3[:, start:stop].contiguous()


def safe_multimodal_resume_cut(
    matched_tokens: int,
    media_spans: Sequence[tuple[int, int]],
    has_vit_cache: bool,
    page_size: int = 64,
) -> tuple[int, tuple[int, int] | None]:
    """Resolve a radix match position when it lands inside a `(img_lo, img_hi)` span.

    - With ViT embedding cache: keeps the exact `matched_tokens` cut and returns `(img_index, tail_row_offset)` so
      only the uncached image tail rows `[tail_row_offset:]` are sliced from the cached ViT output.
    - Without ViT cache: iterates rollback until `cut` falls strictly outside ALL image spans (preventing multi-image
      cascades where rolling back past image 1 lands inside image 0).
    """
    cut = int(matched_tokens)
    while True:
        hit = None
        for idx, (lo, hi) in enumerate(media_spans):
            if lo < cut < hi:
                hit = (idx, lo, hi)
                break
        if hit is None:
            return cut, None
        idx, lo, _ = hit
        if has_vit_cache:
            return cut, (idx, cut - lo)
        cut = (lo // page_size) * page_size


def extract_media_spans(
    vision: dict | None,
    prefix_ids: Sequence[int] | None = None,
    *,
    image_token_id: int | None = None,
    video_token_id: int | None = None,
) -> list[tuple[int, int, int]]:
    """Extract ordered `(lo, hi, kind)` token spans for images (`kind=1`) and videos (`kind=2`) in a prefix."""
    if not vision:
        return []
    explicit = vision.get("media_spans")
    if explicit is not None:
        out: list[tuple[int, int, int]] = []
        for item in explicit:
            if len(item) == 3:
                out.append((int(item[0]), int(item[1]), int(item[2])))
            else:
                out.append((int(item[0]), int(item[1]), 1))
        return out

    types = vision.get("mm_token_type_ids")
    if types is not None:
        arr = types.detach().cpu().reshape(-1).numpy() if hasattr(types, "detach") else np.asarray(types).reshape(-1)
    elif prefix_ids is not None and (image_token_id is not None or video_token_id is not None):
        ids_arr = np.asarray(prefix_ids)
        arr = np.zeros(len(ids_arr), dtype=np.int64)
        if image_token_id is not None:
            arr[ids_arr == int(image_token_id)] = 1
        if video_token_id is not None:
            arr[ids_arr == int(video_token_id)] = 2
    else:
        return []

    n = len(arr)
    if n == 0:
        return []
    cuts = np.flatnonzero(np.diff(arr)) + 1
    starts = np.concatenate(([0], cuts))
    ends = np.concatenate((cuts, [n]))
    spans: list[tuple[int, int, int]] = []
    for a, e in zip(starts.tolist(), ends.tolist()):
        kind = int(arr[a])
        if kind in (1, 2):
            spans.append((int(a), int(e), kind))
    return spans


def media_span_grids(
    spans: Sequence[tuple[int, int, int]],
    vision: dict | None,
) -> list[tuple[int, int, int] | None]:
    """Match each `(lo, hi, kind)` span to its `(t, h, w)` grid tuple from `vision`, or None if unavailable."""
    if not vision or not spans:
        return [None] * len(spans)
    img_raw = vision.get("image_grid_thw")
    vid_raw = vision.get("video_grid_thw")
    img_grids = (
        [tuple(int(x) for x in row) for row in (img_raw.tolist() if hasattr(img_raw, "tolist") else img_raw)]
        if img_raw is not None
        else []
    )
    vid_grids_raw = (
        [tuple(int(x) for x in row) for row in (vid_raw.tolist() if hasattr(vid_raw, "tolist") else vid_raw)]
        if vid_raw is not None
        else []
    )
    n_vid_spans = sum(1 for _, _, k in spans if k == 2)
    if vid_grids_raw and n_vid_spans == sum(t for t, _, _ in vid_grids_raw):
        vid_grids = [(1, h, w) for t, h, w in vid_grids_raw for _ in range(t)]
    else:
        vid_grids = vid_grids_raw

    img_i = vid_i = 0
    out: list[tuple[int, int, int] | None] = []
    for _, _, kind in spans:
        if kind == 1 and img_i < len(img_grids):
            out.append(img_grids[img_i])
            img_i += 1
        elif kind == 2 and vid_i < len(vid_grids):
            out.append(vid_grids[vid_i])
            vid_i += 1
        else:
            out.append(None)
    return out


def media_span_digests(
    spans: Sequence[tuple[int, int, int]],
    vision: dict | None,
    media_keys=None,
    page_size: int = 64,
) -> list[bytes | None]:
    """Return one content digest per `(lo, hi, kind)` span from `vision['media_digests']` or overlapping `media_keys`."""
    if not spans:
        return []
    explicit = vision.get("media_digests") if vision else None
    if explicit is not None and len(explicit) == len(spans):
        return [bytes(d) if d is not None else None for d in explicit]
    if media_keys is None:
        return [None] * len(spans)

    is_dict = isinstance(media_keys, dict)
    out: list[bytes | None] = []
    for lo, hi, kind in spans:
        if hi <= lo:
            out.append(None)
            continue
        b_lo = max(0, lo // page_size)
        b_hi = max(b_lo, (hi - 1) // page_size)
        h = hashlib.blake2b(digest_size=16)
        h.update(f"span:{kind}:{lo}:{hi}|".encode())
        found = False
        for b in range(b_lo, b_hi + 1):
            salt = media_keys.get(b, b"") if is_dict else (media_keys[b] if b < len(media_keys) else b"")
            if salt:
                found = True
                h.update(f"{b}:".encode())
                h.update(bytes(salt))
        out.append(h.digest() if found else None)
    return out


def resolve_multimodal_resume(
    matched_pos: int,
    entry,
    vision: dict | None,
    prefix_ids: Sequence[int],
    *,
    media_keys=None,
    vit_cache: VisionEmbeddingCache | None = None,
    image_token_id: int | None = None,
    video_token_id: int | None = None,
    page_size: int = 64,
) -> tuple[object, int, tuple[int, int] | None]:
    """Validate a RadixKVArena match for a multimodal plan against its media spans and VisionEmbeddingCache.

    - If `matched_pos` lands cleanly outside all media spans, returns `(entry, matched_pos, None)`.
    - If `matched_pos` lands mid-image AND that image's embedding is resident in `vit_cache`, keeps the exact
      `matched_pos` and returns `(entry, matched_pos, (span_idx, tail_row_offset))` for exact tail slicing.
    - If `matched_pos` lands mid-image and is NOT in `vit_cache`, rolls back to the deepest valid `entry.states` mark
      strictly before all overlapping image spans (or `(None, 0, None)` if none exists).
    """
    if entry is None or matched_pos <= 0 or not vision:
        return entry, int(matched_pos), None

    spans = extract_media_spans(
        vision, prefix_ids, image_token_id=image_token_id, video_token_id=video_token_id
    )
    if not spans:
        return entry, int(matched_pos), None

    span_ranges = [(lo, hi) for lo, hi, _ in spans]
    hit_idx = None
    for idx, (lo, hi) in enumerate(span_ranges):
        if lo < matched_pos < hi:
            hit_idx = idx
            break
    if hit_idx is None:
        return entry, int(matched_pos), None

    digests = media_span_digests(spans, vision, media_keys=media_keys, page_size=page_size)
    grids = media_span_grids(spans, vision)
    has_cached = (
        vit_cache is not None
        and digests[hit_idx] is not None
        and grids[hit_idx] is not None
        and vit_cache.contains(digests[hit_idx], grids[hit_idx])
    )
    cut, tail_info = safe_multimodal_resume_cut(
        matched_pos, span_ranges, has_vit_cache=has_cached, page_size=page_size
    )
    if cut == matched_pos:
        return entry, cut, tail_info

    # Rolled back past image span(s): locate the deepest available mark <= cut that is also strictly outside all spans.
    states = getattr(entry, "states", None) or {}
    candidate_marks = sorted((m for m in states if 0 < m <= cut and m % page_size == 0), reverse=True)
    for m in candidate_marks:
        safe_m, _ = safe_multimodal_resume_cut(m, span_ranges, has_vit_cache=False, page_size=page_size)
        if safe_m == m:
            return entry, m, None
    return None, 0, None

# SPDX-License-Identifier: Apache-2.0
