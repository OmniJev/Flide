"""Images and videos in a System One request, by the OneJev convention.

A request may carry `media`, a list of items the state refers to by placeholders `<image:N>` / `<video:N>` (1-based,
each item once, in order of appearance). This is the convention of the OneJev training rows, and
the rendering below matches the training prompts byte for byte, so a
request is seen exactly as training rows were:

    {"type": "image", "path" | "url" | "data": ...}
    {"type": "video", "frames": [ref, ...], "fps": 2.0}

A reference is base64 data (a `data:` URI or the bare string under "data"), a local path (relative to the engine's
media root, when it has one), an http(s) URL (when the engine allows them, `--allow-media-urls`: the server then fetches
any address it can reach), or, from Python, a PIL image. Each is at most `settings.max_media_bytes`. Video frames are
pre-extracted stills; `fps` sets the timestamps the model sees (default 1.0, as in training).
"""
from __future__ import annotations

import hashlib
import io
import math
import re
import struct
import threading
import urllib.request
from collections import OrderedDict
from pathlib import Path
from typing import Any, Sequence

from PIL import Image

from flide import settings
from flide.formats.base import media_bytes

PLACEHOLDER = re.compile(r"<(image|video):(\d+)>")
VIDEOS_KWARGS = {"do_sample_frames": False, "cap_pixels_per_frame": True}


class MediaError(ValueError):
    pass


def content_parts(text: str, media: Sequence[dict]) -> list[dict]:
    """Split a user-turn text at the media placeholders into chat content parts."""
    parts, pos, seen = [], 0, []
    for m in PLACEHOLDER.finditer(text):
        if m.start() > pos:
            parts.append({"type": "text", "text": text[pos:m.start()]})
        kind, n = m.group(1), int(m.group(2))
        if n < 1 or n > len(media) or media[n - 1]["type"] != kind:
            raise MediaError(f"placeholder {m.group(0)} does not match media {n} of {len(media)}")
        parts.append({"type": kind})
        seen.append(n)
        pos = m.end()
    if pos < len(text):
        parts.append({"type": "text", "text": text[pos:]})
    if seen != list(range(1, len(media) + 1)):
        raise MediaError(f"media must be referenced once each, in order, by <image:N> / <video:N>; saw {seen} for "
                         f"{len(media)} items")
    return parts


def render_prompt(processor, template_kwargs: dict, messages: list[dict], media: Sequence[dict]) -> str:
    """Chat-rendered prompt with one vision block per media item (pads are expanded later by the processor). Without
    media the text is exactly the text-only prompt."""
    user = messages[-1]["content"]
    msgs = messages[:-1] + [{"role": "user", "content": content_parts(user, media) if media else user}]
    return processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, **template_kwargs)


def check_items(media: Any) -> list[dict]:
    if media is None:
        return []
    if not isinstance(media, list):
        raise MediaError("media must be a list of {type: image | video, ...} items")
    out = []
    for i, m in enumerate(media):
        if not isinstance(m, dict) or m.get("type") not in ("image", "video"):
            raise MediaError(f"media[{i}] must be an object with type image or video")
        if m["type"] == "image" and not any(k in m for k in ("path", "url", "data", "image")):
            raise MediaError(f"media[{i}] (image) needs one of path, url or data")
        if m["type"] == "video" and not (isinstance(m.get("frames"), list) and m["frames"]):
            raise MediaError(f"media[{i}] (video) needs a non-empty frames list")
        out.append(m)
    return out


def decode(raw: bytes):
    try:
        with Image.open(io.BytesIO(raw)) as im:
            return im.convert("RGB")
    except Exception as exc:   # not an image PIL reads, or one past its pixel limit: the request's fault (a 422)
        raise MediaError(f"not a readable image ({type(exc).__name__})") from None


def digest(raw: bytes) -> bytes:
    """The 128-bit blake2b digest of a picture's bytes, as sent: the prefix tree's key for it (`media_digest_bytes`)."""
    return hashlib.blake2b(raw, digest_size=16).digest()


class Pictures:
    """Pictures as the image processor reads them (`OneJev._rgb_image`: uint8 pixels, the size it resizes them to, the
    grid), by the digest of the bytes they came as, so a burst of requests on one picture decodes it once. The least
    recently used go first past `max_bytes` of pixels; one planner thread's lookup never sees another's half-made entry.
    Read only: the backbone copies the pixels to the device (`vision.pixels`)."""

    def __init__(self, max_bytes: int = 64 * 2 ** 20):
        self.max_bytes = max_bytes
        self._lock = threading.Lock()
        self._items: OrderedDict[bytes, tuple] = OrderedDict()
        self._bytes = 0

    def get(self, key: bytes):
        with self._lock:
            got = self._items.get(key)
            if got is not None:
                self._items.move_to_end(key)
            return got

    def put(self, key: bytes, value: tuple) -> None:
        size = value[0].numel() * value[0].element_size()
        if size > self.max_bytes:
            return
        with self._lock:
            old = self._items.pop(key, None)
            if old is not None:
                self._bytes -= old[0].numel() * old[0].element_size()
            self._items[key] = value
            self._bytes += size
            while self._bytes > self.max_bytes:
                _, gone = self._items.popitem(last=False)
                self._bytes -= gone[0].numel() * gone[0].element_size()

    def clear(self) -> None:
        with self._lock:
            self._items.clear()
            self._bytes = 0


def open_image(ref: Any, root: str | Path | None = None, allow_paths: bool = True, timeout: float = 20.0,
               allow_urls: bool = False):
    """One RGB PIL image from base64 data, a path, a URL or a PIL image (or a dict holding one of those)."""
    if isinstance(ref, dict):
        if "data" in ref:
            return decode(media_bytes(str(ref["data"])))
        for key in ("image", "url", "path"):
            if key in ref:
                return open_image(ref[key], root, allow_paths, timeout, allow_urls)
        raise MediaError("image reference needs one of path, url or data")
    if hasattr(ref, "convert"):
        return ref.convert("RGB")
    if not isinstance(ref, str):
        raise MediaError(f"unsupported image reference of type {type(ref).__name__}")
    cap = settings.max_media_bytes
    if ref.startswith("data:"):
        return decode(media_bytes(ref))
    if ref.startswith(("http://", "https://")):
        if not allow_urls:
            raise MediaError("media URLs are not fetched by this server; send base64 data")
        req = urllib.request.Request(ref, headers={"User-Agent": "flide"})
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                raw = r.read(cap + 1)
        except OSError as exc:   # unreachable, refused, timed out, an HTTP error status
            raise MediaError(f"could not fetch {ref!r}: {exc}") from None
        if len(raw) > cap:
            raise MediaError(f"{ref!r} is larger than {cap / 2 ** 20:g} MiB")
        return decode(raw)
    if not allow_paths:
        raise MediaError("local paths are not accepted by this server; send base64 data")
    p = Path(ref)
    if root is not None:
        base = Path(root).resolve()
        p = (p if p.is_absolute() else base / p).resolve()
        if base not in p.parents:
            raise MediaError(f"path {ref!r} is outside the media root")
    try:
        if p.stat().st_size > cap:
            raise MediaError(f"{ref!r} is larger than {cap / 2 ** 20:g} MiB")
        raw = p.read_bytes()
    except OSError as exc:
        raise MediaError(f"could not read {ref!r}: {exc.strerror or exc}") from None
    return decode(raw)


def load(media: Sequence[dict], root: str | Path | None = None, allow_paths: bool = True, allow_urls: bool = False):
    """(images, videos, video metadata) in media order, the way training built them."""
    from transformers.video_utils import VideoMetadata

    images, videos, metas = [], [], []
    for m in media:
        if m["type"] == "image":
            images.append(open_image(m, root, allow_paths, allow_urls=allow_urls))
        else:
            frames = [open_image(f, root, allow_paths, allow_urls=allow_urls) for f in m["frames"]]
            n = len(frames)
            try:
                fps = float(m.get("fps") or 1.0)
            except (TypeError, ValueError):
                fps = math.nan
            if not (math.isfinite(fps) and fps > 0):
                raise MediaError(f"video fps {m.get('fps')!r} is not a positive number")
            videos.append(frames)
            metas.append(VideoMetadata(total_num_frames=n, fps=fps, frames_indices=list(range(n)), duration=n / fps))
    return images, videos, metas


def processor_kwargs(images, videos, metas) -> dict:
    kw: dict[str, Any] = {}
    if images:
        kw["images"] = images
    if videos:
        kw["videos"] = videos
        kw["video_metadata"] = metas
        kw["videos_kwargs"] = dict(VIDEOS_KWARGS)
    return kw


# ---- [experimental] Fast media-byte hashing & lazy header dimensions for RadixKVArena -----------


def lazy_image_size(raw: bytes) -> tuple[int, int] | None:
    """Read (width, height) from PNG/JPEG/WEBP headers in < 0.05 ms without decoding pixel data.

    Returns None when the format is unrecognized so callers fall back cleanly to PIL.Image.open().size.
    """
    n = len(raw)
    if n >= 24 and raw[:8] == b"\x89PNG\r\n\x1a\n" and raw[12:16] == b"IHDR":
        w, h = struct.unpack(">II", raw[16:24])
        return int(w), int(h)
    if n >= 4 and raw[:2] == b"\xff\xd8":
        i = 2
        while i + 4 < n:
            if raw[i] != 0xFF:
                break
            while i < n and raw[i] == 0xFF:
                i += 1
            if i >= n:
                break
            marker = raw[i]
            i += 1
            if marker in (0xD8, 0xD9):
                continue
            if i + 2 > n:
                break
            seg_len = struct.unpack(">H", raw[i : i + 2])[0]
            if marker in (0xC0, 0xC1, 0xC2) and i + 7 <= n:
                h, w = struct.unpack(">HH", raw[i + 3 : i + 7])
                return int(w), int(h)
            if seg_len < 2:
                break
            i += seg_len
    if n >= 30 and raw[:4] == b"RIFF" and raw[8:12] == b"WEBP":
        chunk = raw[12:16]
        if chunk == b"VP8X" and n >= 30:
            w = 1 + int.from_bytes(raw[24:27], "little")
            h = 1 + int.from_bytes(raw[27:30], "little")
            return w, h
        if chunk == b"VP8 " and n >= 30 and raw[23:26] == b"\x9d\x01\x2a":
            w, h = struct.unpack("<HH", raw[26:30])
            return int(w & 0x3FFF), int(h & 0x3FFF)
    return None


def media_digest_bytes(
    ref: Any,
    root: str | Path | None = None,
    allow_paths: bool = True,
    allow_urls: bool = False,
) -> tuple[bytes, tuple[int, int] | None]:
    """Compute a 128-bit blake2b digest over raw compressed media bytes (~0.1 ms) plus lazy (W, H) if available.

    Enforces `settings.max_media_bytes` and converts `OSError` to `MediaError` (HTTP 422) mirroring `open_image()`.
    Note: when `allow_urls=True`, `http(s)` references hash only the URL string (`b"url:" + url`), not fetched bytes;
    cache-key callers that cannot tolerate mutable URLs should keep `allow_urls=False`.
    """
    cap = settings.max_media_bytes

    if isinstance(ref, dict):
        if ref.get("type") == "video" and isinstance(ref.get("frames"), list):
            try:
                fps = float(ref.get("fps") or 1.0)
            except (TypeError, ValueError):
                fps = math.nan
            if not (math.isfinite(fps) and fps > 0):
                raise MediaError(f"video fps {ref.get('fps')!r} is not a positive number")
            h = hashlib.blake2b(digest_size=16)
            h.update(f"video:fps={fps:g}:".encode())
            first_sz = None
            for frame in ref["frames"]:
                fd, fsz = media_digest_bytes(frame, root=root, allow_paths=allow_paths, allow_urls=allow_urls)
                h.update(fd)
                if first_sz is None:
                    first_sz = fsz
            return h.digest(), first_sz
        if "data" in ref:
            raw = media_bytes(str(ref["data"]))
            return digest(raw), lazy_image_size(raw)
        for key in ("image", "url", "path"):
            if key in ref:
                return media_digest_bytes(ref[key], root=root, allow_paths=allow_paths, allow_urls=allow_urls)
        raise MediaError("image reference needs one of path, url or data")

    if hasattr(ref, "tobytes") and hasattr(ref, "size") and hasattr(ref, "mode"):
        h = hashlib.blake2b(digest_size=16)
        w, ht = ref.size
        h.update(f"pil:{ref.mode}:{w}x{ht}:".encode())
        h.update(ref.tobytes())
        return h.digest(), (int(w), int(ht))

    if isinstance(ref, (bytes, bytearray, memoryview)):
        nbytes = ref.nbytes if isinstance(ref, memoryview) else len(ref)
        if nbytes > cap:
            raise MediaError(f"media payload is larger than {cap / 2 ** 20:g} MiB")
        raw = bytes(ref)
        return digest(raw), lazy_image_size(raw)

    if isinstance(ref, str):
        if ref.startswith("data:"):
            raw = media_bytes(ref)
            return digest(raw), lazy_image_size(raw)
        if ref.startswith(("http://", "https://")):
            if not allow_urls:
                raise MediaError("media URLs are not fetched by this server; send base64 data")
            h = hashlib.blake2b(b"url:" + ref.encode("utf-8"), digest_size=16)
            return h.digest(), None
        if not allow_paths:
            raise MediaError("local paths are not accepted by this server; send base64 data")
        p = Path(ref)
        if root is not None:
            base = Path(root).resolve()
            p = (p if p.is_absolute() else base / p).resolve()
            if base not in p.parents:
                raise MediaError(f"path {ref!r} is outside the media root")
        try:
            if p.stat().st_size > cap:
                raise MediaError(f"{ref!r} is larger than {cap / 2 ** 20:g} MiB")
            raw = p.read_bytes()
        except OSError as exc:
            raise MediaError(f"could not read {ref!r}: {exc.strerror or exc}") from None
        return digest(raw), lazy_image_size(raw)

    raise MediaError(f"cannot hash media reference of type {type(ref).__name__}")


def compute_media_block_keys(
    tokens: Sequence[int],
    media_spans: Sequence[tuple[int, int, bytes]],
    page_size: int = 64,
) -> dict[int, bytes]:
    """Map every `page_size`-token block overlapping any `(start_tok, end_tok, digest)` span to a deterministic salt.

    Ensures two requests carrying identical `<|image_pad|>` token IDs for different screenshots never share a radix edge.
    """
    per_block: dict[int, list[bytes]] = {}
    n_blocks = len(tokens) // page_size
    for lo, hi, digest in media_spans:
        if hi <= lo:
            continue
        b_lo = max(0, lo // page_size)
        b_hi = min(n_blocks - 1, (hi - 1) // page_size)
        for b in range(b_lo, b_hi + 1):
            ov_lo = max(lo, b * page_size) - b * page_size
            ov_hi = min(hi, (b + 1) * page_size) - b * page_size
            per_block.setdefault(b, []).append(f"{ov_lo}:{ov_hi}:".encode() + bytes(digest))

    out: dict[int, bytes] = {}
    for b, parts in per_block.items():
        if len(parts) == 1:
            out[b] = parts[0]
        else:
            h = hashlib.blake2b(digest_size=16)
            for p in parts:
                h.update(p)
            out[b] = h.digest()
    return out

# SPDX-License-Identifier: Apache-2.0
