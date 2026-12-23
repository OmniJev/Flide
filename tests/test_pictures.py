"""formats/pictures.py on the CPU: where pictures lie and the keys the session cache tells them apart by, the placeholders
repeated per patch, and the pictures' bytes.

    python tests/test_pictures.py
"""
from __future__ import annotations

import io
from types import SimpleNamespace

import numpy as np
from flide_intern_decision import InternDecision
from PIL import Image

from flide.formats.pictures import MediaError, capped, digest, expand, fit_pixels, media_spans, open_rgb
from flide.formats.schema import SystemOneRequest

A, B = digest(b"one picture"), digest(b"another")


def types(n: int, *spans: tuple[int, int, int]) -> np.ndarray:
    out = np.zeros(n, dtype=np.int64)
    for lo, hi, kind in spans:
        out[lo:hi] = kind
    return out


def test_same_picture_same_key():
    one = media_spans(types(200, (10, 150, 1)), [A])
    assert one == media_spans(types(200, (10, 150, 1)), [A])
    assert [r[:2] for r in one] == [(10, 150)] and 0 <= one[0][2] < 2 ** 128
    assert media_spans(types(50), []) == []


def test_what_changes_a_key():
    start, end, key = media_spans(types(128, (10, 50, 1)), [A])[0]
    assert media_spans(types(128, (10, 50, 1)), [B])[0][2] != key         # another picture
    assert media_spans(types(128, (10, 50, 2)), [A])[0][2] != key         # a clip of the same bytes
    assert media_spans(types(128, (74, 114, 1)), [A]) == [(74, 114, key)]   # the same picture elsewhere


def test_two_pictures():
    spans = types(64, (2, 20, 1), (24, 40, 1))
    both, swapped = media_spans(spans, [A, B]), media_spans(spans, [B, A])
    assert [r[:2] for r in both] == [(2, 20), (24, 40)]
    assert [r[2] for r in both] == [r[2] for r in swapped][::-1]


def test_a_clip_is_one_span():
    clip = types(192, (0, 30, 2), (40, 70, 2), (100, 130, 1))
    got = media_spans(clip, [A, B], [2, 1])
    assert [r[:2] for r in got] == [(0, 70), (100, 130)]                   # through its last frame, text between them
    assert got != media_spans(clip, [B, A], [2, 1])
    # a picture ends where a clip starts, with no text between
    assert [r[:2] for r in media_spans(types(20, (0, 10, 1), (10, 20, 2)), [A, B])] == [(0, 10), (10, 20)]


def test_counts_that_do_not_add_up():
    spans = types(128, (0, 30, 1), (40, 70, 1))
    assert media_spans(spans, [A]) is None
    assert media_spans(spans, [A, B, A]) is None
    assert media_spans(spans, [A], [3]) is None
    assert media_spans(spans, [A, B], [2]) is None
    assert media_spans(spans, [A, B], [2, 0]) is None
    assert media_spans(types(20, (0, 10, 1), (10, 20, 2)), [A], [2]) is None   # one item of two kinds


def test_expand():
    assert expand([1, 9, 2, 9], 9, [2, 3]) == [1, 9, 9, 2, 9, 9, 9]
    for ids, counts in (([9, 9], [1]), ([9], [1, 1])):
        try:
            expand(ids, 9, counts)
        except ValueError:
            continue
        raise AssertionError("placeholders and pictures that do not match were taken")


def test_bytes():
    buf = io.BytesIO()
    Image.new("RGBA", (40, 20), (1, 2, 3, 4)).save(buf, format="PNG")
    raw = buf.getvalue()
    assert open_rgb(raw).mode == "RGB"
    assert capped(raw, 0) is raw and capped(raw, 800) is raw
    w, h = fit_pixels(40, 20, 200)
    assert w * h <= 200 and Image.open(io.BytesIO(capped(raw, 200))).size == (w, h)
    for bad, read in ((b"not a picture", open_rgb), (b"", open_rgb), (b"not a picture", lambda x: capped(x, 200)),
                      (raw[:60], lambda x: capped(x, 200))):   # its size reads, its pixels do not
        try:
            read(bad)
        except MediaError as e:
            assert "not a readable image" in str(e)
        else:
            raise AssertionError("unreadable bytes were taken")


def test_a_text_that_spells_a_placeholder():
    """Beside a picture Intern Decision refuses it: its processor looks for one more picture, and ends in a StopIteration."""
    family = object.__new__(InternDecision)
    family._processor = SimpleNamespace(image_token="<|image_pad|>", video_token="<|video_pad|>")
    for state, asked in (("a <|image_pad|>", "So?"), ({"a": ["<|video_pad|>"]}, "So?"), ("a", "Is <|image_pad|> so?")):
        q = {"type": "noul", "instructions": asked}
        try:
            family.plan(SystemOneRequest(state=state, questions={"q": q}, images=["x"]))
        except ValueError as e:
            assert "placeholder token" in str(e)
        else:
            raise AssertionError("a placeholder in the text was taken")


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
    print("OK")

# SPDX-License-Identifier: Apache-2.0
