"""What each planner thread gets of its own: a tokenizer around the same vocabulary (formats/tokens.twin) and a picture
processor around the one read of the process (formats/pictures.load_processor)."""
import json
import threading
import time
import types
from concurrent.futures import ThreadPoolExecutor

import pytest
import tokenizers
from tokenizers import AddedToken, models, normalizers, pre_tokenizers, processors
from transformers import PreTrainedTokenizerFast

from flide.formats import pictures
from flide.formats.base import Format
from flide.formats.tokens import twin

TEXTS = ["hello world", "<s>hello</s> held <pad>low", "wor ld  hello\nworld", "", "héllo", "<sep>hello<img>world"]


def tokenizer(**saved):
    letters = {c: i for i, c in enumerate("dehlorw▁\nc")}
    merges = [("l", "l"), ("h", "e"), ("he", "ll")]
    for a, b in merges:
        letters.setdefault(a + b, len(letters))
    t = tokenizers.Tokenizer(models.BPE(vocab={**letters, "<unk>": len(letters)}, merges=merges, unk_token="<unk>"))
    t.normalizer = normalizers.NFC()
    t.pre_tokenizer = pre_tokenizers.Metaspace()
    t.add_special_tokens(["<s>", "</s>", "<pad>"])
    t.add_tokens([AddedToken("<sep>", lstrip=True, special=False), AddedToken("<img>", normalized=False)])
    t.post_processor = processors.TemplateProcessing(single="<s> $A </s>", special_tokens=[
        ("<s>", t.token_to_id("<s>")), ("</s>", t.token_to_id("</s>"))])
    if saved.get("truncation"):
        t.enable_truncation(**saved["truncation"])
    if saved.get("padding"):
        t.enable_padding(**saved["padding"])
    return PreTrainedTokenizerFast(tokenizer_object=t, bos_token="<s>", eos_token="</s>", pad_token="<pad>")


@pytest.mark.parametrize("saved", [{}, {"truncation": {"max_length": 7, "stride": 1, "direction": "left"}},
                                   {"padding": {"length": 12, "pad_id": 3, "pad_token": "<pad>", "direction": "left"}}])
def test_a_twin_encodes_the_same(saved):
    a = tokenizer(**saved)
    b = twin(a)
    assert b is not a and b.backend_tokenizer is not a.backend_tokenizer
    assert json.loads(b.backend_tokenizer.to_str()) == json.loads(a.backend_tokenizer.to_str())
    for t in TEXTS:
        for special in (True, False):
            assert (b.backend_tokenizer.encode(t, add_special_tokens=special).ids
                    == a.backend_tokenizer.encode(t, add_special_tokens=special).ids)
            assert b(t, add_special_tokens=special).input_ids == a(t, add_special_tokens=special).input_ids
    assert (b.bos_token_id, b.pad_token_id, len(b), b.chat_template) == (a.bos_token_id, a.pad_token_id, len(a), a.chat_template)


def test_what_is_set_on_a_twin_stays_there():
    a = tokenizer()
    b = twin(a)
    whole = a("hello world hello").input_ids
    b.backend_tokenizer.enable_truncation(max_length=4)
    b.backend_tokenizer.encode_special_tokens = True
    b.chat_template = "x"
    assert len(b.backend_tokenizer.encode("hello world hello").ids) == 4
    assert a("hello world hello").input_ids == whole and a.backend_tokenizer.truncation is None
    assert not a.backend_tokenizer.encode_special_tokens and a.chat_template != "x"


def test_threads_encode_at_once_each_with_its_own_settings():
    a = tokenizer()
    want = {n: a("hello world " * 200, truncation=True, max_length=n).input_ids for n in range(8, 16)}

    def run(n, t):
        return all(t("hello world " * 200, truncation=True, max_length=n).input_ids == want[n]
                   and len(t("hello world " * 200).input_ids) > 1000 for _ in range(60))
    with ThreadPoolExecutor(8) as ex:
        assert all(ex.map(run, want, [twin(a) for _ in want]))


def test_a_tokenizer_written_in_python_is_copied_whole():
    a = types.SimpleNamespace(vocab={"a": 1})
    b = twin(a)
    assert b.vocab == a.vocab and b.vocab is not a.vocab


@pytest.fixture
def reads(monkeypatch):
    """The folders read, each a processor of its own that takes a while."""
    seen = []

    def read(model_dir):
        seen.append(model_dir)
        time.sleep(0.05)
        return types.SimpleNamespace(tokenizer=tokenizer(), chat_template="t", image_token_id=5,
                                     image_processor=types.SimpleNamespace(size={"shortest_edge": 1}, patch_size=16))
    monkeypatch.setattr(pictures, "_from_files", read)
    monkeypatch.setattr(pictures, "_read", {})
    return seen


def test_a_processor_is_read_once_and_each_thread_has_its_own(reads):
    start = threading.Barrier(4)

    def load(_):
        start.wait()
        return pictures.load_processor("/m")
    with ThreadPoolExecutor(4) as ex:
        got = list(ex.map(load, range(4)))
    assert reads == ["/m"]
    assert len({id(p.tokenizer.backend_tokenizer) for p in got}) == len({id(p.image_processor) for p in got}) == 4
    got[0].image_processor.size = {"shortest_edge": 9}
    got[0].tokenizer = None
    again = pictures.load_processor("/m")
    assert again.image_processor.size == got[1].image_processor.size == {"shortest_edge": 1} and again.tokenizer is not None
    pictures.load_processor("/n")
    assert reads == ["/m", "/n"]


def test_a_failed_read_is_tried_again(reads, monkeypatch):
    whole, calls = pictures._from_files, []

    def fails_once(model_dir):
        calls.append(model_dir)
        if len(calls) == 1:
            raise OSError("no processor files yet")
        return whole(model_dir)
    monkeypatch.setattr(pictures, "_from_files", fails_once)
    with pytest.raises(OSError):
        pictures.load_processor("/m")
    assert pictures.load_processor("/m").image_token_id == 5


class Family(Format):
    def __init__(self, model_dir):
        self.model_dir, self.tokenizer = str(model_dir), tokenizer()

    @property
    def processor(self):
        if getattr(self, "_processor", None) is None:
            self._processor = pictures.load_processor(self.model_dir)
        return self._processor


def test_a_family_on_another_thread(reads, tmp_path):
    f = Family(tmp_path)
    first = f.processor
    g = f.for_thread()
    assert g.tokenizer is not f.tokenizer and g.tokenizer("hello").input_ids == f.tokenizer("hello").input_ids
    assert g.processor is not first and g.processor.tokenizer is not first.tokenizer and f.processor is first
    assert len(reads) == 1


def test_a_server_reads_it_ahead_only_where_there_is_one(reads, tmp_path):
    Family(tmp_path).prepare()
    assert reads == []
    (tmp_path / "preprocessor_config.json").write_text("{}")
    Family(tmp_path).prepare()
    assert reads == [str(tmp_path)]

    class Text(Format):
        model_dir = str(tmp_path)
    Text().prepare()
    assert len(reads) == 1


def test_a_processor_that_does_not_load_fails_its_requests_not_the_server(monkeypatch, tmp_path):
    def missing(model_dir):
        raise ImportError("images and video need torchvision")
    monkeypatch.setattr(pictures, "_from_files", missing)
    monkeypatch.setattr(pictures, "_read", {})
    (tmp_path / "processor_config.json").write_text("{}")
    f = Family(tmp_path)
    f.prepare()
    with pytest.raises(ImportError, match="torchvision"):
        f.processor

# SPDX-License-Identifier: Apache-2.0
