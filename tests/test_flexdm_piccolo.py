"""The flexdm family on Piccolo's contract, without a checkpoint: which checkpoints take it (decision-inference.json
naming a flex_ prompt variant), and each question's text, options and keys against the release's prepare_question and
render_question (piccolo_inference.py, piccolo_layout.py) written out here: score levels as a choice keyed 0, 1, ...,
noul criteria yes and no, option_order, and the questions both refuse."""
import json

import pytest

import flide_flexdm as fam
from flide.api.schema import SystemOneRequest

MAX_OPTIONS = 255


def _txt(v):
    return v if isinstance(v, str) else json.dumps(v, ensure_ascii=False)


def release(question):
    """prepare_question, then render_question, as the release writes them."""
    if any(k in question for k in ("gold", "answers", "expected", "labels")):
        raise ValueError("Supervision is not an inference input")
    q = dict(question)
    kind, criteria = q["type"], q.get("criteria")
    if kind == "score":
        if not isinstance(criteria, list) or not 2 <= len(criteria) <= 255:
            raise ValueError("score requires an ordered list of 2..255 described levels")
        if any(not isinstance(x, str) or not x.strip() for x in criteria):
            raise ValueError("score levels must be nonempty descriptions")
        q.update(type="choice", criteria={str(i): text for i, text in enumerate(criteria)})
    elif kind == "noul":
        if isinstance(criteria, dict) and set(criteria) == {"yes", "no"}:
            q["criteria"] = {"false": criteria["no"], "true": criteria["yes"]}
    elif kind != "choice":
        raise ValueError("Only choice, noul and ordered score are supported")
    order = q.get("option_order")
    if order is not None:
        if kind == "score":
            raise ValueError("score level order must remain the original numeric order")
        c = q.get("criteria")
        if not isinstance(c, dict) or len(order) != len(set(order)) or set(order) != set(c):
            raise ValueError("option_order must contain every criteria key exactly once")
        q["criteria"] = {key: c[key] for key in order}
    kind, crit, raw = q["type"], q.get("criteria"), q.get("instructions", "")
    if kind == "choice":
        if not isinstance(crit, dict) or not 2 <= len(crit) <= MAX_OPTIONS:
            raise ValueError("options per choice")
        keys = list(crit)
        return _txt(raw), [k if crit[k] in (None, "") else f"{k}: {_txt(crit[k])}" for k in keys], keys
    crit = crit if isinstance(crit, dict) else {}
    no, yes = crit.get("false", crit.get(False)), crit.get("true", crit.get(True))
    text = fam.NOUL_WITHOUT_INSTRUCTIONS if raw in (None, "") else _txt(raw)
    return text, ["no" if no in (None, "") else f"no: {_txt(no)}", "yes" if yes in (None, "") else f"yes: {_txt(yes)}"], \
        ["false", "true"]


THREE = {"a": "first", "b": None, "c": {"why": 1}}
QUESTIONS = [
    {"type": "noul"}, {"type": "noul", "instructions": None}, {"type": "noul", "instructions": "Ok?"},
    {"type": "noul", "criteria": {"true": "t", "false": None}}, {"type": "noul", "criteria": {"true": {"why": 1}}},
    {"type": "noul", "instructions": "Ok?", "criteria": {"yes": "it is", "no": "it is not"}},
    {"type": "noul", "criteria": {"yes": "y"}}, {"type": "noul", "criteria": {"yes": "y", "no": "n", "true": "t"}},
    {"type": "noul", "criteria": {"true": "t", "false": "f"}, "option_order": ["true", "false"]},
    {"type": "noul", "criteria": {"yes": "y", "no": "n"}, "option_order": ["true", "false"]},
    {"type": "noul", "criteria": {"yes": "y", "no": "n"}, "option_order": ["yes", "no"]},
    {"type": "noul", "option_order": []}, {"type": "noul", "criteria": {"true": "t"}, "option_order": ["true"]},
    {"type": "choice", "criteria": THREE}, {"type": "choice", "instructions": {"ask": 1}, "criteria": THREE},
    {"type": "choice", "instructions": None, "criteria": {"x": "", "y": ["l", 2]}},
    {"type": "choice", "criteria": {"only": None}}, {"type": "choice", "criteria": {f"o{i}": None for i in range(255)}},
    {"type": "choice", "criteria": {f"o{i}": None for i in range(256)}},
    {"type": "choice", "criteria": THREE, "option_order": ["c", "a", "b"]},
    {"type": "choice", "criteria": THREE, "option_order": ["c", "a"]},
    {"type": "choice", "criteria": THREE, "option_order": ["c", "a", "a"]},
    {"type": "choice", "criteria": THREE, "option_order": ["c", "a", "b", "d"]},
    {"type": "choice", "criteria": THREE, "option_order": None},
    {"type": "choice", "criteria": {"x": None, "y": None}, "expected": "x"},
    {"type": "score", "instructions": "How good?", "criteria": ["bad", "fine", "good"]},
    {"type": "score", "criteria": [f"level {i}" for i in range(255)]},
    {"type": "score", "criteria": [f"level {i}" for i in range(256)]}, {"type": "score", "criteria": ["only"]},
    {"type": "score", "criteria": ["low", " "]}, {"type": "score", "criteria": ["low", {"why": 1}]},
    {"type": "score", "criteria": ["low", "high"], "option_order": ["1", "0"]},
    {"type": "noul", "labels": ["true"]}, {"type": "text", "instructions": "Name?"},
]


@pytest.mark.parametrize("i", range(len(QUESTIONS)))
def test_questions_as_the_release_writes_them(i):
    q = QUESTIONS[i]
    try:
        want = release(json.loads(json.dumps(q)))
    except (ValueError, TypeError):
        want = None
    try:
        got = fam._piccolo_question(SystemOneRequest(state="s", questions={"q": q}).questions["q"])[:3]
    except ValueError:
        got = None
    assert got == (None if want is None else (want[0], want[1], [str(k) for k in want[2]])), q


def test_score_levels():
    q = SystemOneRequest(state="s", questions={"q": {"type": "score", "criteria": ["bad", "good"]}}).questions["q"]
    assert fam._piccolo_question(q) == ("", ["0: bad", "1: good"], ["0", "1"], ["bad", "good"])


def test_which_checkpoints_take_the_contract(tmp_path):
    cases = {"piccolo": {"attention_mode": "bidirectional_prompt", "prompt_variant": "flex_twice"},
             "other variant": {"prompt_variant": "flex_header"}, "not flex": {"prompt_variant": "d3"},
             "not an object": ["flex_twice"]}
    for name, d in cases.items():
        (tmp_path / name).mkdir()
        (tmp_path / name / fam.INFERENCE).write_text(json.dumps(d))
    (tmp_path / "broken").mkdir()
    (tmp_path / "broken" / fam.INFERENCE).write_text("{")
    (tmp_path / "none").mkdir()
    took = {p.name for p in tmp_path.iterdir() if fam._inference(str(p)) is not None}
    assert took == {"piccolo", "other variant"}
    assert all(fam.FlexDM.detect(str(tmp_path / n), None, None) for n in took)
    assert not fam.FlexDM.detect(str(tmp_path / "none"), None, None)


def test_attention_follows_the_contract():
    """The engine reads a family's attention before any plan (it keeps a session cache for causal ones alone): under
    Piccolo's contract every prompt is read whole both ways, under the others causally."""
    m = fam.FlexDM.__new__(fam.FlexDM)
    m.both_ways = True
    assert m.attention == "blocks"
    m.both_ways = False
    assert m.attention == "causal"

# SPDX-License-Identifier: Apache-2.0
