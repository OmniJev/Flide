"""A folder of links in the cache (settings.linked): whole or not there, for threads and processes that ask at once too, once
made not made again, and named by what it holds, so that a checkpoint whose download was broken gets another once it is
whole."""
import hashlib
import json
import multiprocessing as mp
import os
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import pytest

from flide import settings


@pytest.fixture
def home(tmp_path, monkeypatch):
    """The cache's folder; the files to link are beside it."""
    monkeypatch.setenv("FLIDE_CACHE", str(tmp_path / "cache"))
    (tmp_path / "a").write_text("a")
    (tmp_path / "b").write_text("b")
    return tmp_path / "cache"


def own(folder):
    (folder / "own.txt").write_text("own")


def ask(home, key, also=own):
    """The folder of three files under `key`, read as soon as it is given: it is where it should be, and whole."""
    out = settings.linked("kind", key, files={"a.json": home.parent / "a", "lora/b": home.parent / "b", "c": "c"}, also=also)
    held = sorted(str(p.relative_to(out)) for p in out.rglob("*"))
    assert out.parent == home / "kind" / key and held == ["a.json", "c", "lora", "lora/b", "own.txt"]
    assert "".join((out / f).read_text() for f in ("a.json", "lora/b", "c", "own.txt")) == "abcown"
    assert (out / "a.json").is_symlink() and not (out / "c").is_symlink()
    return out


def test_threads_at_once_get_one_whole_folder(home):
    """Each reads it the moment it has it: no other thread takes it away again. None leaves a folder of its own behind."""
    start, keys = threading.Barrier(12), [f"key{k}" for k in range(40)]

    def one(key):
        start.wait(60)
        return ask(home, key)

    with ThreadPoolExecutor(12) as threads:
        for key in keys:
            out, = set(threads.map(one, [key] * 12))
            assert os.listdir(home / "kind" / key) == [out.name]


def _process(start, home, keys):
    for key in keys:
        start.wait(60)
        ask(home, key)


def test_processes_at_once_get_one_whole_folder(home):
    keys = [f"key{k}" for k in range(40)]
    spawn = mp.get_context("spawn")
    start = spawn.Barrier(2)
    processes = [spawn.Process(target=_process, args=(start, home, keys)) for _ in range(2)]
    for p in processes:
        p.start()
    for p in processes:
        p.join(120)
    assert [p.exitcode for p in processes] == [0, 0]
    assert [len(os.listdir(home / "kind" / key)) for key in keys] == [1] * 40


def test_nobody_sees_it_half_made(home):
    def also(folder):
        assert os.listdir(home / "kind" / "key") == [folder.name] and folder.name.endswith(".tmp")
        own(folder)

    ask(home, "key", also)


def test_an_error_leaves_nothing_behind(home):
    def also(folder):
        own(folder)
        raise RuntimeError("no room")

    with pytest.raises(RuntimeError, match="no room"):
        ask(home, "key", also)
    assert os.listdir(home / "kind" / "key") == []
    name = ask(home, "key").name
    (home / "kind" / "taken").mkdir()
    (home / "kind" / "taken" / name).write_text("")   # what cannot be replaced is an error too
    with pytest.raises(OSError):
        ask(home, "taken")
    assert os.listdir(home / "kind" / "taken") == [name]


def test_the_same_files_are_the_same_folder_and_others_another(home):
    a, b = home.parent / "a", home.parent / "b"
    out = settings.linked("kind", files={"x": a, "y": "1"}, also=own)
    assert settings.linked("kind", files={"y": "1", "x": a}, also=lambda folder: pytest.fail("made again")) == out
    others = [settings.linked("kind", files=files) for files in ({"x": a}, {"x": a, "y": "2"}, {"x": b, "y": "1"},
                                                                 {"x": a, "y": "1", "z": b}, {"x": a, "z": "1"})]
    assert len({out, *others}) == 6 and sorted(os.listdir(others[3])) == ["x", "y", "z"]


def _adapter(model):
    """The tensor q of a LoRA adapter, without its copy v (formats/checkpoint.without_copies)."""
    import torch   # here: the processes above import this file, and need none of it
    from safetensors.torch import load_file, save_file

    from flide import lora
    from flide.formats.checkpoint import without_copies

    peft = model / "lora"
    if not peft.exists():
        peft.mkdir()
        (peft / lora.CONFIG).write_text("{}")
        save_file({"q": torch.ones(2), "v": torch.ones(2)}, str(peft / lora.WEIGHTS))
    out = Path(without_copies(model, peft, {"v"}))
    held = lambda folder: set(load_file(str(folder / lora.WEIGHTS)))   # noqa: E731
    assert held(out / "lora") == {"q"} and held(peft) == {"q", "v"}
    return out


def _view(model):
    """The checkpoint as the base of an adapter in another folder (lora.view)."""
    from flide import lora

    src = model.parent / "an adapter"
    src.mkdir(exist_ok=True)
    (src / lora.CONFIG).write_text(json.dumps({"base_model_name_or_path": str(model)}))
    (src / lora.WEIGHTS).write_text("")
    return Path(lora.view(str(src), str))


def _vela3(model):
    from flide_vela3 import Vela3

    src = model.parent / "vela3"
    src.mkdir(exist_ok=True)
    (src / "vela3_config.json").write_text(json.dumps({"base": {"repo_id": str(model), "revision": "abc"}}))
    return Path(Vela3.run_dir(str(src)))


def _decision2(model):
    from flide_decision2 import BACKBONE, Decision2

    package = model.parent / "package"
    package.mkdir(exist_ok=True)
    if not (package / BACKBONE).exists():
        (package / BACKBONE).symlink_to(model)
    return Path(Decision2.run_dir(str(package)))


def _audio(model):
    from flide_qwen_audio_jev.trunk import text_view

    out = Path(text_view(str(model), {"variant": "tiny", "text_config": {"hidden_size": 8}}))
    assert json.loads((out / "config.json").read_text()) == {"hidden_size": 8, "architectures": ["Qwen3_5TextModel"]}
    return out


@pytest.mark.parametrize("runs_from", [_adapter, _view, _vela3, _decision2, _audio])
def test_a_download_that_broke_off_is_not_kept(home, runs_from):
    """The folder a checkpoint runs from, laid out while a weight file was missing and again when it is there: the second
    has it. (0.2.5 kept the first for good.)"""
    model = home.parent / "models--org--name"
    model.mkdir()
    for name in ("config.json", "one.safetensors"):
        (model / name).write_text("{}")
    weights = lambda folder: sorted(p.name for p in folder.glob("*.safetensors"))   # noqa: E731
    first = runs_from(model)
    assert weights(first) == ["one.safetensors"] and runs_from(model) == first
    (model / "two.safetensors").write_text("{}")
    assert weights(runs_from(model)) == ["one.safetensors", "two.safetensors"]


def test_fetched_models_are_found_where_they_are(home):
    from flide_jdi import DIRS, JDI

    model = home.parent / "model"
    (model / "ocr_inference").mkdir(parents=True)
    (model / "ocr_inference" / "ocr_sources.json").write_text("{}")
    ocr = home / "ocr" / hashlib.sha256(b"{}").hexdigest()[:16]
    for d in DIRS.values():
        (ocr / d).mkdir(parents=True)
        (ocr / d / "inference.pdiparams").write_text("")
    assert JDI._models(SimpleNamespace(ocr_root=None, model_dir=str(model))) == str(ocr)   # nothing is fetched

# SPDX-License-Identifier: Apache-2.0
