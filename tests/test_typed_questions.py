"""Typed questions in the request schema (text, number read or estimated, date, box, boxes, a choice with `multiple`):
they parse into their own classes, the old three types parse as before, a family answers only the types it declares
(the others are refused before planning), and the typed answers serialize as the API gives them."""
import pytest
from pydantic import ValidationError

from flide.formats.base import Format, check_limits
from flide.formats.schema import (BoxAnswer, BoxesAnswer, BoxesQuestion, BoxQuestion, ChoiceQuestion,
                                       ChoicesAnswer, DateQuestion, EstimateAnswer, NoulQuestion, NumberAnswer,
                                       NumberQuestion,
                                       ScoreQuestion, SystemOneRequest, SystemOneResponse, TextAnswer, TextQuestion,
                                       Usage)


def request(**questions):
    return SystemOneRequest.model_validate({"state": "s", "questions": questions})


def test_each_type_parses_into_its_class():
    r = request(a={"type": "noul", "instructions": "x"}, b={"type": "choice", "instructions": "x", "criteria": {"p": None}},
                c={"type": "score", "instructions": "x", "criteria": ["lo", "hi"]},
                d={"type": "text", "instructions": "x"}, e={"type": "number", "instructions": "x", "unit": "EUR"},
                f={"type": "number", "instructions": "x", "range": [0, 10], "step": 1},
                g={"type": "date", "instructions": "x"}, h={"type": "box", "instructions": "x"},
                i={"type": "boxes", "instructions": "x", "max": 4},
                j={"type": "choice", "instructions": "x", "criteria": {"p": None, "q": None}, "multiple": True})
    kinds = {k: type(q) for k, q in r.questions.items()}
    assert kinds == {"a": NoulQuestion, "b": ChoiceQuestion, "c": ScoreQuestion, "d": TextQuestion,
                     "e": NumberQuestion, "f": NumberQuestion, "g": DateQuestion, "h": BoxQuestion,
                     "i": BoxesQuestion, "j": ChoiceQuestion}
    assert r.questions["f"].range == [0, 10] and r.questions["f"].step == 1 and r.questions["e"].unit == "EUR"
    assert r.questions["j"].multiple and not r.questions["b"].multiple
    assert r.questions["i"].max == 4


@pytest.mark.parametrize("q", [{"type": "number", "instructions": "x", "step": 1},
                               {"type": "number", "instructions": "x", "range": [5, 1]},
                               {"type": "number", "instructions": "x", "range": [0, 10], "step": 3},
                               {"type": "number", "instructions": "x", "range": [0, 10], "step": 0},
                               {"type": "boxes", "instructions": "x", "max": 0},
                               {"type": "ocr", "instructions": "x"}])
def test_bad_typed_questions_are_refused(q):
    with pytest.raises(ValidationError):
        request(q=q)


class Basic(Format):
    name = "basic"


class Typed(Format):
    name = "typed"
    question_types = frozenset({"noul", "choice", "score", "text", "number", "date", "box", "boxes", "multiple"})


@pytest.mark.parametrize("q, what", [({"type": "text", "instructions": "x"}, "'text' questions"),
                                     ({"type": "box", "instructions": "x"}, "'box' questions"),
                                     ({"type": "choice", "instructions": "x", "criteria": {"p": None, "q": None},
                                       "multiple": True}, '"multiple": true')])
def test_a_family_refuses_the_types_it_does_not_declare(q, what):
    r = request(q=q)
    with pytest.raises(ValueError, match=f"question 'q': the basic family does not answer .*{what[:8]}"):
        check_limits(Basic, r)
    check_limits(Typed, r)


def test_basic_requests_pass_as_before():
    check_limits(Basic, request(a={"type": "noul", "instructions": "x"},
                                b={"type": "choice", "instructions": "x", "criteria": {"p": None}}))


def test_typed_answers_serialize():
    resp = SystemOneResponse(model="m", usage=Usage(input_tokens=1, output_tokens=0), answers={
        "t": TextAnswer(text="Acme", span=[3, 7], found=0.98, path="/payee"),
        "n": EstimateAnswer(number=4.0, interval=[3.0, 5.0]),
        "r": NumberAnswer(number=1200, unit="EUR", text="1.200 €", span=[9, 16], found=0.97),
        "b": BoxAnswer(box={"top": 0.1, "bottom": 0.5, "left": 0.2, "right": 0.4}, found=0.9, confidence=0.8),
        "e": BoxesAnswer(boxes=[], count=0, at_least=False, presence=[0.1]),
        "m": ChoicesAnswer(choices=["p"], probabilities={"p": 0.9, "q": 0.2})})
    d = resp.model_dump()
    assert d["answers"]["t"] == {"type": "text", "text": "Acme", "span": [3, 7], "found": 0.98, "path": "/payee"}
    assert d["answers"]["n"] == {"type": "number", "number": 4.0, "interval": [3.0, 5.0], "unit": None}
    assert d["answers"]["r"]["number"] == 1200 and isinstance(d["answers"]["r"]["number"], int)
    assert d["answers"]["b"]["box"]["right"] == 0.4 and d["answers"]["m"]["choices"] == ["p"]


@pytest.mark.parametrize("field, wrong", [("images", {"a": "x"}), ("images", "x"), ("images", 0), ("media", {"type": "x"}),
                                          ("media", "x"), ("stream_id", ["a"]), ("stream_id", {"a": 1}), ("stream_id", 5)])
def test_pictures_come_in_lists_and_a_stream_has_a_name(field, wrong):
    ask = lambda x: SystemOneRequest(state="s", questions={"q": {"type": "noul"}}, **{field: x})   # noqa: E731
    with pytest.raises(ValidationError, match=f"{field} must be a {'string' if field == 'stream_id' else 'list'}"):
        ask(wrong)
    for right in (None, "a" if field == "stream_id" else ["x"]):
        assert getattr(ask(right), field) == right

# SPDX-License-Identifier: Apache-2.0
