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

import math
import re
import urllib.request
from pathlib import Path
from typing import Any, Sequence

from flide import settings
from flide.formats.base import media_bytes
from flide.formats.pictures import MediaError, digest, open_rgb

PLACEHOLDER = re.compile(r"<(image|video):(\d+)>")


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
    out = []
    for i, m in enumerate(media or []):
        if not isinstance(m, dict) or m.get("type") not in ("image", "video"):
            raise MediaError(f"media[{i}] must be an object with type image or video")
        if m["type"] == "image" and not any(k in m for k in ("path", "url", "data", "image")):
            raise MediaError(f"media[{i}] (image) needs one of path, url or data")
        if m["type"] == "video" and not (isinstance(m.get("frames"), list) and m["frames"]):
            raise MediaError(f"media[{i}] (video) needs a non-empty frames list")
        out.append(m)
    return out


def read_image(ref: Any, root: str | Path | None = None, allow_paths: bool = True, timeout: float = 20.0,
               allow_urls: bool = False):
    """One picture from base64 data, a path, a URL or a PIL image (or a dict holding one of those): the bytes it was
    sent as, stored as or fetched as, or, for a PIL image, the image in RGB."""
    if isinstance(ref, dict):
        if "data" in ref:
            return media_bytes(str(ref["data"]))
        for key in ("image", "url", "path"):
            if key in ref:
                return read_image(ref[key], root, allow_paths, timeout, allow_urls)
        raise MediaError("image reference needs one of path, url or data")
    if hasattr(ref, "convert"):
        return ref.convert("RGB")
    if not isinstance(ref, str):
        raise MediaError(f"unsupported image reference of type {type(ref).__name__}")
    cap = settings.max_media_bytes
    if ref.startswith("data:"):
        return media_bytes(ref)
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
        return raw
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
        return p.read_bytes()
    except OSError as exc:
        raise MediaError(f"could not read {ref!r}: {exc.strerror or exc}") from None


def open_image(ref: Any, root: str | Path | None = None, allow_paths: bool = True, timeout: float = 20.0,
               allow_urls: bool = False, digests: list | None = None):
    """One RGB PIL image from what `read_image` takes; `digests`, when given, gets the digest of the bytes it came as
    (None for a PIL image, which came as none)."""
    got = read_image(ref, root, allow_paths, timeout, allow_urls)
    if digests is not None:
        digests.append(digest(got) if isinstance(got, bytes) else None)
    return open_rgb(got) if isinstance(got, bytes) else got


def load(media: Sequence[dict], root: str | Path | None = None, allow_paths: bool = True, allow_urls: bool = False,
         digests: list | None = None):
    """(images, videos, video metadata) in media order, the way training built them. `digests`, when given, gets one
    entry per item for the session cache to know it by: a picture's digest, a clip's digest of its frames' digests, or
    None when the item did not come as bytes."""
    from transformers.video_utils import VideoMetadata

    images, videos, metas = [], [], []
    keys = [] if digests is None else digests
    for m in media:
        if m["type"] == "image":
            images.append(open_image(m, root, allow_paths, allow_urls=allow_urls, digests=keys))
        else:
            of_frames: list = []
            frames = [open_image(f, root, allow_paths, allow_urls=allow_urls, digests=of_frames) for f in m["frames"]]
            n = len(frames)
            try:
                fps = float(m.get("fps") or 1.0)
            except (TypeError, ValueError):
                fps = math.nan
            if not (math.isfinite(fps) and fps > 0):
                raise MediaError(f"video fps {m.get('fps')!r} is not a positive number")
            videos.append(frames)
            metas.append(VideoMetadata(total_num_frames=n, fps=fps, frames_indices=list(range(n)), duration=n / fps))
            keys.append(digest(b"".join(of_frames)) if all(of_frames) else None)
    return images, videos, metas


def processor_kwargs(processor, images, videos, metas) -> dict:
    """The media arguments of a processor call, as training made them: frames are taken as they are given, and Qwen's
    processors cap the pixels of each (an option Gemma's refuses)."""
    kw: dict[str, Any] = {}
    if images:
        kw["images"] = images
    if videos:
        kw["videos"] = videos
        kw["video_metadata"] = metas
        kw["videos_kwargs"] = {"do_sample_frames": False}
        if type(processor).__name__.startswith("Qwen"):
            if not hasattr(processor.video_processor, "cap_pixels_per_frame"):
                raise ImportError("clips need a newer transformers, whose video processor caps the pixels of each frame: "
                                  "pip install -U transformers")
            kw["videos_kwargs"]["cap_pixels_per_frame"] = True
    return kw

# SPDX-License-Identifier: Apache-2.0
