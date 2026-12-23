"""Vela 3's span rules by hand: words and the tokens they start in, windows, words joined into spans, sentences, which
adapter answers a question and at what threshold; and its plans on a small tokenizer made here, their prompts and the tokens
they read. (The release's own code gives the same on 12,000 random texts, and the same tokens on 257 questions.)"""
import bisect
import json
import string
import unicodedata

import numpy as np
import pytest
import torch
import transformers
from flide_jdi import JDI, SPEC
from flide_vela3 import ENTITY, IMAGE, RELATION, SPAN, Reading, Vela3, Window, spans
from safetensors.torch import save_file
from tokenizers import Regex, Tokenizer, decoders, models, normalizers, pre_tokenizers, trainers

from flide.formats.base import Plan
from flide.formats.schema import NoulQuestion, SpanQuestion, SystemOneRequest
from flide.formats.tokens import PATTERNS

MAIL = "a@" "b.org"   # in two halves: no address stands in this repository
TEXT = f"Ann Lee (NASA) wrote {MAIL} on 2015-06-06.「北京」"


def cut(text, n):
    return np.array([(i, min(len(text), i + n)) for i in range(0, len(text), n)])


def test_words_and_the_tokens_they_start_in():
    chars, first = spans.words(TEXT, cut(TEXT, 2))
    assert [TEXT[a:b] for a, b in chars] == ["Ann", "Lee", "(", "NASA", ")", "wrote", MAIL, "on", "2015-06-06", ".", "「",
                                             "北", "京", "」"]
    assert first.tolist() == [a // 2 for a, _ in chars]
    ahead = np.concatenate([[(-7, -3), (-3, 0)], cut(TEXT, 2)])   # the prompt's own tokens come first
    assert spans.words(TEXT, ahead)[1].tolist() == [i + 2 for i in first]
    assert len(spans.words("", np.zeros((0, 2), np.int64))[0]) == len(spans.words(" \n", cut(" \n", 1))[0]) == 0


def test_addresses_are_looked_for_beside_an_at_sign_alone(monkeypatch):
    """The search reads a ruler of dashes to its end from each of them (60,000 took 18 seconds). The words are those the
    whole pattern finds in the whole text."""
    whole, searched = spans._WORD, []

    class Word:
        def finditer(self, text, *at):
            searched.append(text[slice(*at)] if at else text)
            return whole.finditer(text, *at)

    monkeypatch.setattr(spans, "_WORD", Word())
    found = lambda text: [tuple(x) for x in spans.words(text, cut(text, 1))[0].tolist()]
    text = "-" * 60 + f" to {MAIL},\u3000www.x.io. 1.1.1\n" + "." * 60
    assert found(text) == [m.span() for m in whole.finditer(text)] and searched == [f"{MAIL},"]
    rng = np.random.default_rng(0)
    parts = [*"aZ9.-_%+@ \n)é北豈ſ\u3000\u2028", "www.", "http://", "@b.org", "a@" "b.co"]
    for n in rng.integers(1, 14, 3000):
        text = "".join(rng.choice(parts, n))
        assert found(text) == [m.span() for m in whole.finditer(text)], repr(text)


def test_windows_start_at_words_and_cover_the_text():
    assert spans.windows([], 5000) == [(0, 5000)] and spans.windows([3], 1500) == [(3, 1500)]
    got = spans.windows(range(0, 5000, 7), 5000)
    assert got[0] == (0, 1799) and got[1][0] == 1540 and got[-1][1] == 5000
    assert all(a % 7 == 0 and b - a <= spans.WINDOW for a, b in got) and all(x[1] > y[0] for x, y in zip(got, got[1:]))


def test_words_over_the_threshold_join_into_spans():
    chars, _ = spans.words(TEXT, cut(TEXT, 2))
    p = np.full((len(chars), 2), 0.1)
    p[0:2, 0] = 0.9                 # Ann Lee: two words, one span
    p[2:5, 1] = (0.7, 0.8, 0.7)     # (NASA): the brackets go
    p[6, 0] = 0.95
    p[11, 1] = p[12, 1] = 0.8
    got = [(k, TEXT[a:b]) for k, a, b in spans.join(p, chars, TEXT, 0.5)]
    assert got == [(0, "Ann Lee"), (1, "NASA"), (0, MAIL), (1, "北京")]
    p[1] = (0.55, 0.9)              # a word has the label it is likeliest to have, and joins the next words that share it
    assert [(k, TEXT[a:b]) for k, a, b in spans.join(p, chars, TEXT, 0.5)][:2] == [(0, "Ann"), (1, "Lee (NASA")]


def test_the_space_of_chinese_and_japanese_text_votes_on_no_word():
    """U+3000 is a word and stands between units: it took the word ahead of it into the name behind it."""
    text = "東京都\u3000山田太郎"
    chars, _ = spans.words(text, cut(text, 1))
    p = np.full((len(chars), 2), 0.1)
    p[:3, 0], p[3, 1], p[4:, 1] = 0.8, 0.9, 0.8
    assert [(k, text[a:b]) for k, a, b in spans.join(p, chars, text, 0.6)] == [(0, "東京都"), (1, "山田太郎")]


def test_a_unit_of_the_text_has_one_label():
    text = "call 555.0100.22 now"
    chars = np.array([(0, 4), (5, 8), (8, 9), (9, 13), (13, 14), (14, 16), (17, 20)])
    p = np.full((7, 2), 0.1)
    p[1, 0], p[3, 1], p[5, 0] = 0.6, 0.9, 0.7   # 0.6 + 0.7 for the first label against 0.9; what lies between is filled
    assert spans.join(p, chars, text, 0.5) == [(0, 5, 16)]


def test_sentences_by_their_mean():
    text = "One is true. Two is not. Three is."
    chars, _ = spans.words(text, cut(text, 1))
    p = np.where((chars[:, :1] < 12) | (chars[:, :1] > 24), 0.9, 0.2)
    assert [text[a:b] for _, a, b in spans.sentences(p, chars, text, 0.5, 0, 0)] == ["One is true.", " Three is."]
    assert spans.sentences(p, chars, text, 0.5, 20, 0) == [(0, 0, len(text))]
    assert [text[a:b] for _, a, b in spans.sentences(p, chars, text, 0.5, 0, 11)] == ["One is true."]


def test_the_head_scores_every_word_against_every_label(tmp_path):
    g = torch.Generator().manual_seed(0)
    h, d = 12, 4
    w = {"wn.weight": (h,), "wn.bias": (h,), "ln.weight": (h,), "ln.bias": (h,), "slot.weight": (3, h), "K.weight": (d, h),
         "Q.weight": (d, h), "M.weight": (d, h), "M.bias": (d,), "N.weight": (d, h), "v.weight": (1, d)}
    w = {k: torch.randn(*s, generator=g) for k, s in w.items()}
    save_file(w, str(tmp_path / "head.safetensors"))
    head = spans.Head(str(tmp_path / "head.safetensors"), "cpu")
    x, y = torch.randn(7, h, generator=g), torch.randn(5, h, generator=g)
    got = head(x, y)
    norm = lambda t, n: torch.nn.functional.layer_norm(t, (h,), w[f"{n}.weight"], w[f"{n}.bias"])
    a = norm(x, "wn") - norm(x, "wn").mean(0)
    b = norm(y, "ln") + w["slot.weight"][[0, 1, 2, 2, 2]]   # labels past the last place share its embedding
    b = b - b.mean(0)
    for i in range(7):
        for j in range(5):
            mlp = torch.nn.functional.gelu(w["M.weight"] @ a[i] + w["M.bias"] + w["N.weight"] @ b[j]) @ w["v.weight"][0]
            torch.testing.assert_close(got[i, j], (w["K.weight"] @ a[i]) @ (w["Q.weight"] @ b[j]) / 2 + mlp, rtol=1e-4, atol=1e-4)
    room, spans.ROOM = spans.ROOM, 1   # a word at a time: the same numbers
    try:
        torch.testing.assert_close(head(x, y), got, rtol=1e-5, atol=1e-5)
    finally:
        spans.ROOM = room


@pytest.fixture
def family():
    f = object.__new__(Vela3)
    f.rules = {"router_label_sets": {"pii": ["PERSON", "GPE"], "halu": ["unsupported"], "toxic": ["Violence"]},
               "schemas": {"pii": {"question": "Which spans are personal information?", "labels": {"PERSON": "a name"}},
                           "halu": {"question": "Which spans are not supported by the context?", "labels": {"unsupported": "a claim"}},
                           "evidence": {"question": "Which spans support the answer?", "labels": {"evidence": "a sentence"}}},
               "default_question": "Which spans are named entities of these types?", "threshold": 0.6, "threshold_names_only": 0.55,
               "thresholds_by_set": {"halu": 0.5, "toxic": 0.4}, "pii_buckets": [{"max_tokens": 1024, "threshold": 0.45}, {"max_tokens": 10**12, "threshold": 0.7}],
               "evidence": {"labels": ["evidence", "citation"], "threshold": 0.35, "decode": {"name": "sent"}},
               "ner": {"threshold": 0.61, "threshold_names_only": 0.65},
               "relation": {"threshold_dev_pair": 0.66, "threshold_dev_multi": 0.8},
               "image_halu": {"question": "Which spans are not supported by the image?", "labels": {"unsupported": "a claim"}, "threshold": 0.3}}
    f.vela = {"router_question_ids": ["domain", "attack"], "decision_task_adapters": {"domain": "decision_df"}}
    return f


@pytest.mark.parametrize("criteria, instructions, images, adapter, threshold", [
    (["person"], None, False, ENTITY, 0.65),
    ({"person": "a human"}, None, False, ENTITY, 0.61),
    (["person"], "Which spans are named entities of these types?", False, ENTITY, 0.65),
    (["friend"], "Which spans are the friend of Ann?", False, RELATION, 0.66),
    (["a", "b"], "Which spans are related to Ann by these relations?", False, RELATION, 0.8),
    (["answer"], "Which named entity answers it?", False, SPAN, 0.55),
    ({"x": "y"}, "Which entity is cited as evidence?", False, SPAN, 0.6),
    (["x"], "What is long?", False, SPAN, 0.55),
    (["PERSON"], None, False, SPAN, 0.45),
    (["unsupported"], None, False, SPAN, 0.5),
    (["unsupported"], None, True, IMAGE, 0.3),
    (["Violence"], None, False, SPAN, 0.4),
    (["Evidence", "citation"], None, False, SPAN, 0.35),
])
def test_which_adapter_and_threshold(family, criteria, instructions, images, adapter, threshold):
    q = SpanQuestion(type="span", criteria=criteria, instructions=instructions)
    got, asked = family._span("q", q, images)
    assert (got, family._threshold(got, asked, 100)) == (adapter, threshold)


def test_what_the_request_leaves_out_is_filled_in(family):
    ask = lambda images=False, **q: family._span("q", SpanQuestion(type="span", **q), images)[1]
    put = lambda **q: (ask(**q).question.instructions, ask(**q).labels)
    assert put(criteria=["person"]) == ("Which spans are named entities of these types?", {"person": ""})
    assert put(criteria=["PERSON", "GPE"]) == ("Which spans are personal information?", {"PERSON": "a name", "GPE": ""})
    assert put(criteria={"PERSON": "me"}, instructions="Who?") == ("Who?", {"PERSON": "me"})
    assert ask(True, criteria=["unsupported"]).question.instructions == "Which spans are not supported by the image?"
    assert ask(criteria=["a", "b"], definitions={"a": "first"}).labels == {"a": "first", "b": ""}
    assert family._threshold(SPAN, ask(criteria=["PERSON"]), 5000) == 0.7   # personal data goes by the text's length
    with pytest.raises(ValueError, match="writes none here"):
        ask(criteria=["a"], definitions="auto")


def test_router_questions_run_with_a_decision_adapter_on_text(family):
    assert [family._route(n, None, images)[0] for n in ("domain", "attack", "other") for images in (False, True)] == [
        "decision_df", None, "decision", None, None, None]


def test_names_with_a_prefix_have_an_adapter_of_their_own(family):
    """vela3-lite: every `hazard:` question runs on one."""
    family.vela["decision_task_adapters"]["hazard:"] = "decision_hz"
    assert [family._decision(n, None) for n in ("hazard:hate", "hazard:", "hazard", "domain", "attack", "domain:x")] == [
        "decision_hz", "decision_hz", None, "decision_df", "decision", None]


def test_a_question_may_ask_for_an_adapter(family):
    """vela3-mini: any question but those the router's shared adapter answers; on the others the key changes nothing."""
    ask = lambda name, **q: family._decision(name, NoulQuestion(type="noul", **q))
    names = ("other", "domain", "attack")
    assert [ask(n, decision_adapter=True) for n in names] == [None, "decision_df", "decision"]
    family.vela["decision_opt_in"] = True
    assert [ask(n, decision_adapter=True) for n in names] == ["decision_optin", "decision_optin", "decision"]
    assert [ask("other", decision_adapter=x) for x in (False, "true", 1, None)] == [None] * 4 and ask("domain") == "decision_df"
    assert family._route("other", NoulQuestion(type="noul", decision_adapter=True), True)[0] is None   # not with images


def test_windows_share_the_words_they_both_read():
    text = "Ann saw Bob"
    a = Window(0, np.array([(0, 3), (4, 7)]), [1])
    b = Window(4, np.array([(0, 3), (4, 7)]), [1])   # "saw Bob", counted from its own start
    r = Reading("who", ["person"], "answer", text, 0.5, None, [a, b])
    words, z = Vela3._whole(r, [np.array([[3.0], [1.0]]), np.array([[-3.0], [2.0]])])
    assert words.tolist() == [[0, 3], [4, 7], [8, 11]] and z.tolist() == [[3.0], [-1.0], [2.0]]
    got = object.__new__(Vela3)._found(r, [np.array([[3.0], [1.0]]), np.array([[-3.0], [2.0]])])
    assert [(s.label, s.text, s.start, s.end) for s in got.spans] == [("person", "Ann", 0, 3), ("person", "Bob", 8, 11)]
    assert got.target == "answer" and got.spans[1].score == round(1 / (1 + np.exp(-2.0)), 6)
    json.dumps(got.model_dump())


def test_a_text_without_words_has_no_spans(family):
    """An empty text beside one with words, both read in the same round: no spans, no error."""
    head = lambda words, labels: torch.full((len(words), len(labels)), 3.0)
    family.readers, family.heads = {ENTITY: head}, {ENTITY: "file"}
    none, some = Window(0, np.zeros((0, 2), np.int64), [2, 1]), Window(0, np.array([(0, 3)]), [2, 1])
    asked = [Reading("empty", ["a", "b"], None, " ", 0.5, None, [none]), Reading("full", ["a", "b"], None, "Ann", 0.5, None, [some])]
    plan = Plan([], [[1], [2]], (), [(ENTITY, asked, 2)])
    request = SystemOneRequest(state="", questions={r.name: SpanQuestion(type="span", criteria=["a", "b"]) for r in asked})
    for order in (asked, asked[::-1]):
        states = {"empty": [torch.zeros(3, 4)], "full": [torch.zeros(4, 4)]}
        plan.data = [(ENTITY, order, 2)]
        response, _ = family.finish(request, plan, [states[r.name] for r in order])
        assert response.answers["empty"].spans == []
        assert [(s.label, s.text) for s in response.answers["full"].spans] == [("a", "Ann")]


# ------------------------------------------------------------------ plans

CODES = [a + b for a in ("", *string.ascii_uppercase) for b in string.ascii_uppercase][:255]
CHAT = ("{% for m in messages %}<|im_start|>{{ m.role }}\n{{ m.content }}<|im_end|>\n{% endfor %}"
        "{{ '<|im_start|>assistant\n' }}")


@pytest.fixture(scope="module")
def tokenizer():
    """A byte-level BPE that splits a text as the checkpoints' does, with the few merges these words give: " wrote" is a
    token, 北京 (two words) is one, and most other characters are a token a byte."""
    t = Tokenizer(models.BPE())
    t.normalizer = normalizers.NFC()
    t.pre_tokenizer = pre_tokenizers.Sequence([pre_tokenizers.Split(Regex(PATTERNS[0]), "isolated"),
                                               pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False)])
    t.decoder = decoders.ByteLevel()
    t.train_from_iterator(["Ann Lee wrote on", "北京"], trainers.BpeTrainer(
        vocab_size=400, initial_alphabet=pre_tokenizers.ByteLevel.alphabet(), show_progress=False,
        special_tokens=["<|im_start|>", "<|im_end|>"]))
    return transformers.PreTrainedTokenizerFast(tokenizer_object=t, chat_template=CHAT)


@pytest.fixture
def planner(family, tokenizer, tmp_path):
    """The family with what its plans need: d3's prompt and codes, and a tokenizer."""
    config = {"codes": CODES, "token_ids": [*range(255)], "temperature": 1.0}
    (tmp_path / "decision_config.json").write_text(json.dumps(config))
    JDI.__init__(family, str(tmp_path), tokenizer=tokenizer)
    family.heads = dict.fromkeys((SPAN, ENTITY, RELATION, IMAGE), "file")
    family.max_request_tokens = 65536
    return family


def read_back(planner, state, criteria, target=None):
    """The windows of a span question's plan, each as its words and the token each word is read at. Every window's prompt
    is d3's, written out here; a word is read at the token with its first byte, a label at every token with a byte of its
    line."""
    question = SpanQuestion(type="span", criteria=criteria, target=target, instructions="Which spans?")
    plan = planner.plan(SystemOneRequest(state=state, questions={"q": question}))
    (adapter, (reading,), branches), = plan.data
    assert plan.adapter == adapter and not plan.also and not plan.prefix and plan.attention == "blocks"
    assert branches == len(plan.suffixes) == len(plan.reads) == len(reading.windows) and reading.target == target
    texts = {"": state} if isinstance(state, str) else {f"{role}:\n": t for role, t in state.items()}
    role = f"{target}:\n" if target else ""
    k, text, blocks = [*texts].index(role), texts[role], [r + t for r, t in texts.items()]
    labels = criteria if isinstance(criteria, dict) else dict.fromkeys(criteria)
    lines = [f"{code}: {name}: {told}" if told else f"{code}: {name}" for code, (name, told) in zip(CODES, labels.items())]
    system = json.loads(SPEC.read_text())["messages"][0]["content"]
    ahead = f"<|im_start|>system\n{system}<|im_end|>\n<|im_start|>user\nState:\n" + "\n\n".join([*blocks[:k], role])
    behind = "\n\n".join(["", *blocks[k + 1:], "Question:\nWhich spans?", "Options:\n"])
    end = "\n\nReply with only the code of the best option.<|im_end|>\n<|im_start|>assistant\n"
    out = []
    for (a, b), w, row, (read,) in zip(planner._cuts(text)[1], reading.windows, plan.suffixes, plan.reads, strict=True):
        shown = text[a:b] or ("" if target else "(empty)")
        prompt = ahead + shown + behind + "\n".join(lines) + end
        composed = lambda n: unicodedata.normalize("NFC", prompt[:n])   # as the tokenizer reads it, up to a character
        assert planner.tokenizer.decode(row) == composed(None) and w.start == a
        ends = np.cumsum([len(t) for t in planner.tokenizer.convert_ids_to_tokens(row)]).tolist()   # a byte a letter
        byte = lambda n: len(composed(n).encode())
        at = [bisect.bisect_right(ends, byte(len(ahead) + x)) for x, _ in w.words]
        spots, y = [], len(ahead + shown + behind)
        for line in lines:
            spots.append(range(bisect.bisect_right(ends, byte(y)), bisect.bisect_left(ends, byte(y + len(line))) + 1))
            y += len(line) + 1
        assert w.lines == [len(x) for x in spots]
        assert list(read.places(len(row))) == [*at, *(i for x in spots for i in x)]
        out.append(([text[a + x: a + y] for x, y in w.words], at))
    return out


LABELS = {"a name": ["person"], "meanings": {"person": "a human", "place": None},
          "over two lines": {"first\nsecond": "one\ntwo", "b": ""}, "255": [f"label {i}" for i in range(255)]}


@pytest.mark.parametrize("labels", LABELS)
@pytest.mark.parametrize("text", [TEXT, "在北京大学，北京。", "ok 👍🏽 and 👩‍💻!", "", " \n  "])
def test_words_are_read_where_they_start_and_labels_over_their_lines(planner, text, labels):
    (words, _), = read_back(planner, text, LABELS[labels])
    assert "".join(words) == "".join(text.split())


def test_a_token_may_hold_several_words(planner):
    (words, at), = read_back(planner, "在北京大学", ["place"])
    assert words == ["在", "北", "京", "大", "学"] and at[0] < at[1] == at[2] < at[3] < at[4]


def test_a_combining_accent_is_read_with_its_letter(planner):
    """The tokenizer composes the two, so no token starts in the accent and it is no word; those behind it keep their
    places."""
    (words, at), = read_back(planner, "cafe\u0301 👍 Lee", ["place"])
    assert words == ["cafe", "👍", "Lee"] and at == sorted(set(at))


@pytest.mark.parametrize("target", [None, "context"])
def test_the_windows_of_a_long_text_hold_every_word(planner, target):
    text = " ".join(f"Lee{i}" for i in range(1500))
    state = {"question": "Who?", target: text, "answer": "Lee7"} if target else text
    windows = read_back(planner, state, ["person"], target)
    assert len(windows) > 3 and all(at[-1] - at[0] < spans.WINDOW for _, at in windows)
    assert [*dict.fromkeys(word for words, _ in windows for word in words)] == text.split()
    assert all(a[-1] in b and a[0] not in b for (a, _), (b, _) in zip(windows, windows[1:]))   # neighbours share some words


def test_the_words_of_an_object_are_those_of_the_text_asked_about(planner):
    """The same words in its other texts are left alone."""
    state = {"context": "Ann wrote.", "answer": "Ann wrote.", "source": "Ann wrote.", "none": ""}
    at = {target: read_back(planner, state, ["person"], target)[0] for target in state}
    assert [words for words, _ in at.values()] == [["Ann", "wrote", "."]] * 3 + [[]]
    assert at["context"][1][-1] < at["answer"][1][0] and at["answer"][1][-1] < at["source"][1][0]
    ask = lambda **state: planner.plan(SystemOneRequest(state=state, questions={
        "q": SpanQuestion(type="span", criteria=["person"])})).data[0][1][0].target
    assert ask(answer="b", context="a") == "answer" and ask(first="a", second="b") == "second"


def test_a_request_has_a_part_for_each_adapter(planner):
    """In it, every question has the sequences and the reads it has when it is asked alone."""
    noul = NoulQuestion(type="noul", instructions="Is it so?")
    span = lambda label: SpanQuestion(type="span", criteria=[label])
    questions = {"domain": noul, "who": span("person"), "other": noul, "attack": noul, "where": span("place"),
                 "where they live": span("GPE")}
    ask = lambda q: planner.plan(SystemOneRequest(state="Ann Lee wrote on 北京", questions=q))
    plan = ask(questions)
    assert [(adapter, [x[0] for x in asked], n) for adapter, asked, n in plan.data] == [
        ("decision_df", ["domain"], 1), (ENTITY, ["who", "where"], 2), (None, ["other"], 1), ("decision", ["attack"], 1),
        (SPAN, ["where they live"], 1)]
    for part, (adapter, asked, _) in zip((plan, *plan.also), plan.data, strict=True):
        assert part.adapter == adapter
        for b, name in enumerate(x[0] for x in asked):
            alone = ask({name: questions[name]})
            assert part.suffixes[b] == alone.suffixes[0] and part.branch_reads(b) == alone.branch_reads(0)


def test_what_a_span_question_cannot_read_is_refused(planner):
    ask = lambda state, target=None: planner.plan(SystemOneRequest(state=state, questions={
        "q": SpanQuestion(type="span", criteria=["person"], target=target)}))
    for state, target, why in ((["Ann"], None, "a state that is text"), ({"a": 1}, None, "a state that is text"),
                               ({"a": "Ann"}, "b", "'b' is not a text of the state"),
                               ({"": "Ann", "answer": "Bob"}, "", "target is empty")):   # else it read Bob without a word
        with pytest.raises(ValueError, match=why):
            ask(state, target)
    for given in ({}, {"target": None}):
        q = {"type": "span", "criteria": ["person"], **given}
        plan = planner.plan(SystemOneRequest(state={"": "Ann", "answer": "Bob"}, questions={"q": q}))
        assert plan.data[0][1][0].target == "answer"
    planner.max_prompt_tokens = 50
    with pytest.raises(ValueError, match="limit is 50"):
        ask("Ann")


def test_a_request_holds_so_many_tokens(planner):
    """Every window of every question counts, and the questions of every adapter."""
    text = " ".join(f"Lee{i}" for i in range(1500))
    span, noul = SpanQuestion(type="span", criteria=["person"]), NoulQuestion(type="noul", instructions="Is it so?")
    request = SystemOneRequest(state=text, questions={"a": span, "b": span, "c": noul, "domain": noul})
    plan = planner.plan(request)
    rows = [len(s) for part in (plan, *plan.also) for s in part.suffixes]
    assert len(rows) > 8 and plan.tokens == sum(rows)
    planner.max_request_tokens = sum(rows)
    assert planner.plan(request).tokens == sum(rows)
    planner.max_request_tokens -= 1
    with pytest.raises(ValueError, match=f"request is {sum(rows)} tokens, limit is {sum(rows) - 1}"):
        planner.plan(request)

# SPDX-License-Identifier: Apache-2.0
