"""Pictures in a request, for every family that reads them: the checkpoint's processor, a picture's bytes into an RGB
image, the image placeholders repeated once per merged patch, the numbers the session cache tells two pictures apart
by, and Qwen's images resized on the device.

A prompt's image placeholders are the same tokens for every picture, so the token ids alone do not say which picture a
state was computed from: `media_spans` adds that, from a digest of each picture's bytes.
"""
from __future__ import annotations

import contextlib
import copy
import hashlib
import io
import logging
import sys
import threading
from collections import OrderedDict

import numpy as np
import torch
import transformers
from PIL import Image

from .tokens import twin

log = logging.getLogger("flide.pictures")
_read: dict = {}   # model_dir -> its processor, as read
_reading = threading.Lock()


class MediaError(ValueError):
    pass


def load_processor(model_dir: str):
    """The checkpoint's processor, from its local files, its tokenizer given the processor's chat template when it has
    none of its own. It is read once a process (1 to 3 seconds); every caller gets one of its own around it, whose
    settings it may change and whose tokenizer (tokens.twin) no other thread encodes with."""
    with _reading:
        if model_dir not in _read:
            _read[model_dir] = _from_files(model_dir)
        whole = _read[model_dir]
    if getattr(whole, "tokenizer", None) is None:   # a text model's "processor" is its tokenizer
        return twin(whole)
    own = copy.copy(whole)
    own.tokenizer = twin(whole.tokenizer)
    for part in ("image_processor", "video_processor", "feature_extractor"):
        if getattr(whole, part, None) is not None:
            setattr(own, part, copy.copy(getattr(whole, part)))
    return own


def _from_files(model_dir: str):
    try:
        processor = transformers.AutoProcessor.from_pretrained(model_dir, local_files_only=True)
    except ImportError as e:
        if "orchvision" not in str(e):
            raise
        cuda = torch.version.cuda
        where = f" --index-url https://download.pytorch.org/whl/cu{cuda.replace('.', '')}" if cuda else ""
        raise ImportError(f"images and video need torchvision built for torch {torch.__version__}: "
                          f"pip install torchvision{where}") from e
    tokenizer = getattr(processor, "tokenizer", None)
    if tokenizer is not None and tokenizer.chat_template is None:
        tokenizer.chat_template = processor.chat_template
    return processor


# A family that reads pictures names one of these two as its `processor`. Format has none of its own: its `prepare` reads
# the processor ahead for the classes that have one.


@property
def checkpoint_processor(self):
    """The checkpoint's processor, read when first asked for (each thread its own: Format.for_thread)."""
    p = getattr(self, "_processor", None)
    if p is None:
        p = self._processor = load_processor(self.model_dir)
    return p


@property
def family_processor(self):
    """`checkpoint_processor` with the family's own tokenizer in it."""
    p = getattr(self, "_processor", None)
    if p is None:
        p = load_processor(self.model_dir)
        p.tokenizer = self.tokenizer
        self._processor = p
    return p


def digest(raw: bytes) -> bytes:
    """The 128-bit blake2b digest of a picture's bytes, as they were sent."""
    return hashlib.blake2b(raw, digest_size=16).digest()


@contextlib.contextmanager
def _opened(raw: bytes):
    """A picture's bytes as PIL opens them. What it does not read, or will not past its pixel limit, is the request's
    fault (a 422)."""
    try:
        with Image.open(io.BytesIO(raw)) as im:
            yield im
    except Exception as exc:
        raise MediaError(f"not a readable image ({type(exc).__name__})") from None


def open_rgb(raw: bytes):
    """The RGB PIL image of a picture's bytes."""
    with _opened(raw) as im:
        return im.convert("RGB")


def fit_pixels(w: int, h: int, max_pixels: int) -> tuple[int, int]:
    """(w, h) scaled down to at most `max_pixels` (0: any size), aspect kept: the sides floored, then the longer one
    shortened."""
    if not max_pixels or w * h <= max_pixels:
        return w, h
    s = (max_pixels / (w * h)) ** 0.5
    w2, h2 = max(1, int(w * s)), max(1, int(h * s))
    while w2 * h2 > max_pixels:
        if w2 >= h2:
            w2 -= 1
        else:
            h2 -= 1
    return w2, h2


def capped(raw: bytes, max_pixels: int) -> bytes:
    """A picture's bytes as they are, or, past `max_pixels`, downscaled to them and saved again (PNG stays PNG, any
    other format becomes JPEG)."""
    with _opened(raw) as im:
        size = fit_pixels(im.width, im.height, max_pixels)
        if size == im.size:
            return raw
        fmt = "PNG" if im.format == "PNG" else "JPEG"
        out = im.convert("RGBA" if fmt == "PNG" and ("A" in im.mode or "transparency" in im.info) else "RGB").resize(
            size, Image.LANCZOS)
    buf = io.BytesIO()
    out.save(buf, format=fmt, **({"quality": 95} if fmt == "JPEG" else {}))
    return buf.getvalue()


def expand(ids: list[int], pad: int, counts: list[int]) -> list[int]:
    """`ids` with each image placeholder `pad` repeated once per merged patch of its picture (`counts`, in order). A
    text that spells the placeholder, or lacks one, is refused."""
    out: list[int] = []
    k = 0
    for t in ids:
        if t == pad:
            if k == len(counts):
                raise ValueError(f"more image placeholders than the {len(counts)} images")
            out.extend([pad] * counts[k])
            k += 1
        else:
            out.append(t)
    if k != len(counts):
        raise ValueError(f"{k} image placeholders for {len(counts)} images")
    return out


def media_spans(types: np.ndarray, digests: list[bytes],
                runs: list[int] | None = None) -> list[tuple[int, int, int]] | None:
    """Where the pictures and clips of a prefix are and what tells them apart: (start, end, key) for each, in order, from
    its first placeholder token through its last (a clip has text between its frames), the key 128 bits of its content
    and kind.

    `types` has one entry per prefix token (0 text, 1 image, 2 video), `digests` one per picture or clip in order, and
    item i takes `runs[i]` runs of placeholder tokens (1 each when None; a clip's frames can be several). None when the
    runs do not add up to what `types` holds, so that no key is ever a wrong one."""
    types = np.asarray(types)
    cuts = (np.flatnonzero(np.diff(types)) + 1).tolist()
    found = [(a, b, int(types[a])) for a, b in zip([0, *cuts], [*cuts, len(types)]) if a < b and types[a]]
    runs = [1] * len(digests) if runs is None else runs
    if len(runs) != len(digests) or sum(runs) != len(found) or min(runs, default=1) < 1:
        return None
    out = []
    for d, n in zip(digests, runs):
        own, found = found[:n], found[n:]
        if len({kind for _, _, kind in own}) != 1:
            return None
        key = hashlib.blake2b(d + bytes([own[0][2]]), digest_size=16).digest()
        out.append((own[0][0], own[-1][1], int.from_bytes(key, "little")))
    return out


class Pictures:
    """Pictures as `QwenPictures` reads them (uint8 pixels, the size they are resized to, the grid), by the digest of
    the bytes they came as, so a burst of requests on one picture decodes it once. The least recently used go first
    past `max_bytes` of pixels; one planner thread's lookup never sees another's half-made entry. Read only: the
    backbone copies the pixels to the device."""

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


class _DeferredResize:
    """Stands in for the image processor's resize and patch reshuffle: the images it would resize as they are, with the
    size its own `smart_resize` gives them (in `sizes`) and the grid of that size; the device resizes them bit for bit
    (kernels/vision.resize_u8) and reshuffles the patches (backbones/qwen35/vision.pixels)."""

    def __init__(self, ip):
        self.smart_resize = sys.modules[type(ip).resize.__module__].smart_resize
        self.sizes: list = []

    def resize(self, images, size, resample, factor, **_):
        h, w = images.shape[-2:]
        self.sizes.append(self.smart_resize(h, w, factor=factor, min_pixels=size.shortest_edge,
                                            max_pixels=size.longest_edge))
        return images

    def patchify(self, images, patch_size, merge_size, temporal_patch_size):
        h, w = self.sizes[-1]
        return images, h // patch_size, w // patch_size


class QwenPictures:
    """The vision inputs of Qwen's image processor with the resize, the patch reshuffle and the normalization left to
    the device: per picture the uint8 pixels and the size to resize them to. An RGB image is read without running the
    processor (about 1 ms less each), after the first one has shown that both give the same; the pixels of a picture
    sent as bytes are kept in `cache`. One instance per thread; the cache is shared."""

    def __init__(self, processor, cache: Pictures):
        self.ip = ip = processor.image_processor
        self.cache = cache
        self.same: bool | None = None   # does reading an RGB image here give what the processor gives
        self._raw = copy.copy(ip)
        self._deferred = _DeferredResize(ip)
        self._raw.resize, self._raw.patchify = self._deferred.resize, self._deferred.patchify
        # per patch column, the mean and standard deviation the processor normalizes with after folding its rescale
        # factor in (its own arithmetic: float32 tensors times 1 / factor), so uint8 patches give its values bit for bit
        per = ip.temporal_patch_size * ip.patch_size ** 2
        self._scale = tuple((torch.tensor(v) * (1.0 / ip.rescale_factor)).repeat_interleave(per)
                            for v in (ip.image_mean, ip.image_std))

    @staticmethod
    def takes(processor) -> bool:
        """Whether this is a Qwen image processor whose transformers resizes and reshuffles the patches in methods of
        its own (the two stood in for); 5.12 and before go through the processor whole."""
        ip = processor.image_processor
        return (type(ip).__name__.startswith("Qwen2VL") and hasattr(type(ip), "patchify")
                and hasattr(sys.modules[type(ip).resize.__module__], "smart_resize"))

    def __call__(self, sources) -> tuple[dict, list]:
        """(the vision inputs, each picture's digest or None) for pictures given in order as their bytes or as RGB
        images. When the processor does not give uint8, the inputs are its own `pixel_values`."""
        seen, digests, kept = [], [], []
        for source in sources:
            key = digest(source) if isinstance(source, bytes) else None
            seen.append(source)
            digests.append(key)
            if kept is not None:
                got = self._pixels(source, key)
                kept = None if got is None else [*kept, got]
        if kept is None:
            out = self.ip(images=[open_rgb(s) if isinstance(s, bytes) else s for s in seen], return_tensors="pt")
            return {k: out[k] for k in ("pixel_values", "image_grid_thw")}, digests
        ip = self.ip
        return {"image_grid_thw": torch.cat([g for _, _, g in kept]), "pixel_images_u8": [x for x, _, _ in kept],
                "pixel_resize": [s for _, s, _ in kept], "pixel_scale": self._scale,
                "pixel_patch": (ip.patch_size, ip.merge_size, ip.temporal_patch_size)}, digests

    def _pixels(self, source, key: bytes | None) -> tuple | None:
        """(uint8 [3, h, w] as the processor would resize it, the size it resizes to, the grid) of one picture, or None
        when the processor does not give uint8."""
        if self.same and key is not None:
            got = self.cache.get(key)
            if got is not None:
                return got
        im = open_rgb(source) if isinstance(source, bytes) else source
        got = self._read(im) if self.same is not False else None
        if self.same is None or got is None:
            self._deferred.sizes.clear()
            out = self._raw(im, do_rescale=False, do_normalize=False, return_tensors="pt")
            x = out["pixel_values"]
            if x.dtype != torch.uint8 or x.dim() != 3:
                return None
            theirs = (x, self._deferred.sizes[-1], out["image_grid_thw"])
            if got is not None:   # the first image both ways: the processor-free path must give the same
                self.same = (torch.equal(got[0], theirs[0]) and tuple(got[1]) == tuple(theirs[1])
                             and torch.equal(got[2], theirs[2]))
                if not self.same:
                    log.warning("RGB images without the image processor disagree with it; using the processor")
            got = theirs
        if self.same and key is not None:
            self.cache.put(key, got)
        return got

    def _read(self, im) -> tuple | None:
        """What the image processor (resize deferred) gives for an RGB image, without running it: the pixels as uint8
        [3, h, w] (channels last in memory, the image's own layout), the size its smart_resize gives and the grid of
        that size; None for other modes."""
        if getattr(im, "mode", None) != "RGB":
            return None
        raw = self._raw
        edge = lambda k: raw.size[k] if isinstance(raw.size, dict) else getattr(raw.size, k)
        w, h = im.size
        H, W = self._deferred.smart_resize(h, w, factor=raw.patch_size * raw.merge_size,
                                           min_pixels=edge("shortest_edge"), max_pixels=edge("longest_edge"))
        x = torch.from_numpy(np.array(im)).permute(2, 0, 1)
        return x, (H, W), torch.tensor([[1, H // raw.patch_size, W // raw.patch_size]])

# SPDX-License-Identifier: Apache-2.0
