"""`flide run` rows without a GPU: a row's request inputs reach the family as the server would pass them, the
planning workers build the family from the folder it runs from, a worker that cannot load it stops the run (a pool whose
initializer raises would start workers forever), and planned rows that hold tensors come back from the workers whole,
however many of them are held.

    python tests/test_offline_request.py
"""
import base64
import io
import resource
import sys
import tempfile
import threading
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
from PIL import Image

from flide import formats
from flide.formats.base import Format
from flide.runtime import offline
from flide.runtime.offline import _request


@formats.register("clip_rows")
class ClipRows(Format):
    """Plans a row as a clip's features, filled with the row's number."""

    def __init__(self, model_dir, **options):
        pass

    def plan(self, request, **options):
        return {"clip": torch.full((128, 64), float(request.state))}


@formats.register("laid_out")
class LaidOut(Format):
    """A family that runs from a folder it lays out: the file it reads as it starts is only there."""

    @classmethod
    def run_dir(cls, model_dir):
        return str(Path(model_dir) / "laid_out")

    def __init__(self, model_dir, **options):
        self.word = (Path(model_dir) / "word.txt").read_text()

    def plan(self, request, **options):
        return f"{self.word} {request.state}"


def _data_url() -> str:
    buf = io.BytesIO()
    Image.new("RGB", (32, 48), (200, 30, 30)).save(buf, format="JPEG")
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


QUESTIONS = {"red": {"type": "noul", "instructions": "The image is red"}}


def test_images_reach_the_request():
    url = _data_url()
    req = _request({"id": "a1", "state": "one photo", "images": [url], "questions": QUESTIONS})
    assert getattr(req, "images", None) == [url], "images were dropped from the row"


def test_other_inputs_reach_the_request():
    media = [{"type": "image", "path": "p.jpg"}]
    req = _request({"state": "s", "media": media, "videos": [["f0.jpg"]], "video": "v.mp4",
                    "assets": {"a": 1}, "questions": QUESTIONS})
    assert req.media == media
    assert req.videos == [["f0.jpg"]] and req.video == "v.mp4" and req.assets == {"a": 1}
    req = _request({"audio": ["a.wav", "b.wav"], "audio_roles": ["input", "reference"], "questions": QUESTIONS})
    assert req.audio == ["a.wav", "b.wav"] and req.audio_roles == ["input", "reference"]
    kwargs = {"decision_attention_layout": "state_sees_own_question"}   # a read's settings (Nemotron Decision's layout)
    assert _request({"state": "s", "read_kwargs": kwargs, "questions": QUESTIONS}).read_kwargs == kwargs


def test_a_false_reaches_the_request_and_a_null_does_not():
    req = _request({"state": "s", "streaming": False, "pad_final_chunk": 0, "images": None, "questions": QUESTIONS})
    assert req.streaming is False and req.pad_final_chunk == 0 and not hasattr(req, "images")


def test_bookkeeping_keys_stay_out():
    req = _request({"id": "a1", "label": True, "state": "s", "questions": QUESTIONS})
    assert not hasattr(req, "id") and not hasattr(req, "label") and not hasattr(req, "images")


def test_worker_that_cannot_load_stops_the_run():
    offline._init_worker("no_such_family", "json", "/nowhere", {}, {})
    try:
        offline._plan_row({"state": "s", "questions": QUESTIONS})
    except RuntimeError as exc:
        assert "could not load the family" in str(exc)
    else:
        raise AssertionError("a worker without its family planned a row")
    finally:
        offline._worker = None


def test_workers_build_the_family_from_the_folder_it_lays_out():
    """In this process and in processes of their own, planned as the rows are read or all at once."""
    rows = [{"state": str(i), "questions": QUESTIONS} for i in range(3)]
    with tempfile.TemporaryDirectory() as d:
        run_dir = Path(LaidOut.run_dir(d))
        run_dir.mkdir()
        (run_dir / "word.txt").write_text("row")
        for workers in (1, 2):
            plans, _ = offline.plan_all(rows, "laid_out", d, workers, {}, {}, lambda m: None)
            assert plans == [plan for _, (_, plan, _) in _streamed(rows, "laid_out", d, workers)] == ["row 0", "row 1", "row 2"]
    offline._worker = None


def _held(plan, n):
    """All n rows planned by two workers and held at once, under an open-file limit well below n."""
    rows = [{"state": str(i), "questions": QUESTIONS} for i in range(n)]
    soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    resource.setrlimit(resource.RLIMIT_NOFILE, (256, hard))
    got = []
    try:
        t = threading.Thread(target=lambda: got.extend(plan(rows)), daemon=True)
        t.start()
        t.join(300)
    finally:
        resource.setrlimit(resource.RLIMIT_NOFILE, (soft, hard))
    assert len(got) == n, f"the workers stopped after {len(got)} of {n} rows"
    return got


def _streamed(rows, name="clip_rows", model_dir="/nowhere", workers=2):
    it, pool = offline.plan_iter(rows, name, model_dir, workers, {}, {})
    try:
        return list(it)
    finally:
        if pool is not None:
            pool.close()
            pool.join()


def test_planned_tensors_past_the_open_file_limit():
    for i, (row, (status, plan, _)) in enumerate(_held(_streamed, 600)):
        assert status == "ok" and row["state"] == str(i) and torch.equal(plan["clip"], torch.full((128, 64), float(i)))
    every = lambda rows: offline.plan_all(rows, "clip_rows", "/nowhere", 2, {}, {}, lambda m: None)[0]
    for i, plan in enumerate(_held(every, 600)):
        assert torch.equal(plan["clip"], torch.full((128, 64), float(i)))


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)

# SPDX-License-Identifier: Apache-2.0
