"""The session cache on prefixes that hold pictures: the placeholder tokens of any two pictures are the same, so a
prefix is known by its tokens and by its pictures' keys (Plan.media_keys), on the CPU."""
import os
import subprocess
import sys

from types import SimpleNamespace

import torch

from flide import settings
from flide.backbones.qwen35.decoder import Qwen35
from flide.backbones.qwen35.vision import after
from flide.formats.base import Plan, Read
from flide.formats.pictures import digest, media_spans
from flide.runtime import session
from flide.runtime.session import SessionCache, chain, clear_of
from flide.states import Entry

PAD = 7
TEXT = list(range(100, 356))                    # 4 blocks of text, then a picture of 5 blocks, then text
PREFIX = TEXT + [PAD] * 320 + list(range(500, 700))
KEYS = [(256, 576, 11)]                         # the picture: where its placeholders lie, and its key
OTHER = [(256, 576, 12)]


def entry(tokens, pos, media=None, blocks=None):
    return Entry(tokens, {p: {"S": torch.zeros(4)} for p in pos}, {0: (torch.zeros(4), torch.zeros(4))}, media, blocks)


def test_same_tokens_another_picture():
    cache = SessionCache(1 << 20, min_tokens=64)
    cache.insert(entry(PREFIX[:576], (192, 576), KEYS))
    assert cache.peek(PREFIX, KEYS) == 576
    assert cache.peek(PREFIX, OTHER) == 192     # what lies before the picture is shared, the picture is not
    assert cache.peek(PREFIX) == 192            # keys missing: nothing past the picture's start either
    assert cache.peek(PREFIX, [(256, 570, 11)]) == 192   # the same picture at another size
    got, pos = cache.match(PREFIX, KEYS)
    assert pos == 576 and got.media == KEYS


def test_media_past_the_position_does_not_matter():
    cache = SessionCache(1 << 20, min_tokens=64)
    cache.insert(entry(PREFIX[:576], (576,), KEYS))
    more = PREFIX + [PAD] * 128
    assert cache.peek(more, KEYS + [(len(PREFIX), len(more), 5)]) == 576   # an agent's next step brings another picture


def test_a_picture_that_begins_past_the_position_is_not_in_its_key():
    """A state saved at the last whole block before a picture: the picture begins in the next block, and any request with
    the same text finds the state, whatever comes after it."""
    text = list(range(100, 400))   # 4 blocks and 44 tokens of the next
    ask = lambda key: (text + [PAD] * 320 + [1, 2, 3], [(300, 620, key)])   # noqa: E731
    cache = SessionCache(1 << 20, min_tokens=64)
    first, media = ask(11)
    cache.insert(entry(first, (256, 300, 620), media))
    assert [cache.peek(*ask(11)), cache.peek(*ask(12))] == [620, 300]
    assert cache.peek(text + list(range(700, 900))) == 300
    assert cache.peek(text[:280] + list(range(700, 900))) == 256
    assert cache.peek(text[:290] + [PAD] * 320, [(290, 610, 11)]) == 256   # a picture that begins before 300


def test_equal_hashes_are_checked(monkeypatch):
    """Two pictures under one hash: the keys themselves tell them apart, as the tokens do for text."""
    monkeypatch.setattr(session, "_blocks", lambda tokens, media=None: [0] * (len(tokens) // 64 + 1))
    cache = SessionCache(1 << 20, min_tokens=64)
    cache.insert(entry(PREFIX[:576], (576,), KEYS))
    assert cache.peek(PREFIX, KEYS) == 576
    assert cache.peek(PREFIX, OTHER) == 0
    assert cache.peek([1] + PREFIX[1:], KEYS) == 0


def test_next_step_replaces_its_parent():
    cache = SessionCache(1 << 20, min_tokens=64)
    cache.insert(entry(PREFIX[:576], (576,), KEYS))
    parent, _ = cache.match(PREFIX, KEYS)
    grown = PREFIX + list(range(900, 1100))
    cache.insert(entry(grown[:768], (768,), KEYS), parent=parent)
    assert len(cache.entries) == 1 and cache.replaced == 1
    parent, _ = cache.match(grown, KEYS)
    cache.insert(entry(grown[:768], (768,), OTHER), parent=parent)   # another picture: not the same session
    assert len(cache.entries) == 2


def test_chain_is_made_once():
    plan = Plan(PREFIX, [[1, 2]], (Read(None),), media_keys=KEYS)
    blocks = chain(plan)
    assert len(blocks) == len(PREFIX) // 64 + 1 and chain(plan) is blocks and plan.chain is blocks
    assert blocks == session._blocks(PREFIX, KEYS)
    assert blocks[:5] == session._blocks(PREFIX)[:5] and blocks[5] != session._blocks(PREFIX)[5]
    cache = SessionCache(1 << 20, min_tokens=64)
    cache.insert(entry(PREFIX[:576], (576,), KEYS, blocks))
    assert cache.match(PREFIX, KEYS, blocks)[1] == 576


def test_chain_is_the_same_in_every_process():
    """A front end hashes a prefix, the GPU process looks it up."""
    code = ("from flide.runtime.session import _blocks;"
            f"print(_blocks({PREFIX}, {KEYS})[-1])")
    got = {subprocess.run([sys.executable, "-c", code], env={**os.environ, "PYTHONHASHSEED": seed}, check=True,
                          capture_output=True, text=True).stdout.strip() for seed in ("0", "1", "random")}
    assert got == {str(session._blocks(PREFIX, KEYS)[-1])}


def test_no_save_point_inside_a_picture(monkeypatch):
    cache = SessionCache(1 << 20, min_tokens=64)
    assert cache.marks(1000) == (512, 768)
    assert cache.marks(1000, media=[(300, 700, 1)]) == (700, 768)            # 512 falls in it: its end
    assert cache.marks(1000, media=[(300, 990, 1)]) == (256, 990)            # both fall in it: after it and before it
    assert cache.marks(1000, media=[(300, 1000, 1)]) == (256,)               # nothing after it: the block before it
    assert cache.marks(1000, media=[(100, 500, 1), (520, 1000, 2)]) == (500, 512)   # between two pictures
    assert cache.marks(1000, media=[(0, 1000, 1)]) == ()
    monkeypatch.setattr(settings, "batch_invariant", True)                   # whole blocks only
    assert cache.marks(1000, media=[(300, 700, 1)]) == (256, 768)
    assert cache.marks(1000, media=[(300, 990, 1)]) == (256,)
    assert clear_of([(70, 300, 1), (310, 600, 2)], 400, 1000) == 64          # back over both: no block between them


VLM = SimpleNamespace(config=SimpleNamespace(vision_config=SimpleNamespace(spatial_merge_size=2)))


def test_no_save_point_between_the_frames_of_a_clip():
    """A clip's frames have text between them, and its features come from the tower as one: a prefix is cut before or
    after all of it."""
    types = [0] * 100 + ([2] * 200 + [0] * 8) * 8 + [0] * 300
    tokens = [PAD if t else 100 + i for i, t in enumerate(types)]
    spans = media_spans(types, [digest(b"clip")], [8])
    assert [s[:2] for s in spans] == [(100, 1756)]
    cache = SessionCache(1 << 20, min_tokens=64)
    marks = cache.marks(len(types), media=spans)
    assert marks == (1756, 1792)
    cache.insert(entry(tokens[:1792], marks, spans))
    v = {"mm_token_type_ids": torch.tensor(types)[None], "video_grid_thw": torch.tensor([[8, 20, 40]]),
         "pixel_values_videos": torch.zeros(6400, 3)}
    assert cache.peek(tokens, spans) == 1792 and all(after(v, m, VLM) is None for m in marks)


def test_pictures_and_clips_past_a_cut():
    """The tower gets what lies past it, and no empty set of the kind that lies before it."""
    types = [0] * 10 + [1] * 50 + [0] * 5 + [1] * 30 + [0] * 10 + [2] * 40 + [0] * 5
    v = {"mm_token_type_ids": torch.tensor(types)[None], "image_grid_thw": torch.tensor([[1, 10, 20], [1, 10, 12]]),
         "pixel_values": torch.arange(320), "pixel_images_u8": ["a", "b"], "pixel_resize": [1, 2],
         "video_grid_thw": torch.tensor([[2, 8, 10]]), "pixel_values_videos": torch.arange(160)}
    assert after(v, 0, VLM) is v and after(v, 5, VLM)["pixel_images_u8"] == ["a", "b"]
    one = after(v, 60, VLM)
    assert one["pixel_images_u8"] == ["b"] and one["pixel_values"].tolist() == list(range(200, 320))
    assert one["image_grid_thw"].tolist() == [[1, 10, 12]] and len(one["pixel_values_videos"]) == 160
    clip = after(v, 95, VLM)
    assert not Qwen35._carries(clip, "pixel_values") and Qwen35._carries(clip, "pixel_values_videos")
    assert clip["image_grid_thw"] is None and len(clip["video_grid_thw"]) == 1
    assert after(v, 145, VLM) is None and v["pixel_images_u8"] == ["a", "b"]

# SPDX-License-Identifier: Apache-2.0
