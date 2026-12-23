"""Request and response types for the TypeSafe-compatible System One API.

Shapes follow TypeSafe's public OpenAPI description and the
behaviour of the official Python SDK (msgspec structs). Extra keys are tolerated everywhere;
Score legend and probability keys are integer-parseable strings.
"""
from __future__ import annotations

import json
import math
from typing import Any, Literal, Union

from pydantic import BaseModel, ConfigDict, Field, ValidationInfo, model_validator

Entry = Union[str, dict[str, Any], list[Any], None]   # a text field: a string or any JSON value

MAX_CHOICE_OPTIONS = 256
MAX_SCORE_LEVELS = 256
MAX_SPAN_LABELS = 255
# A request's fields besides its state and questions that some family reads (formats.base.Format.inputs); the server passes
# them through as sent. PICTURES: those for pictures and clips.
PICTURES = ("media", "images", "videos", "video")
INPUTS = (*PICTURES, "assets", "audio", "audio_roles", "streaming", "pad_final_chunk", "read_kwargs")
# Names a caller may give a picture, a clip or a sound that no family reads.
MISNAMED = ("image", "image_url", "image_urls", "video_url", "audios", "audio_url")


class _Lenient(BaseModel):
    """Keeps the keys it does not declare: a request's `images` or `video` reach the families that read them."""

    model_config = ConfigDict(extra="allow")


class NoulCriteria(_Lenient):
    """What true and what false mean for a noul question; either may be left out."""

    true: Entry = None
    false: Entry = None


class NoulQuestion(_Lenient):
    """A yes-or-no question. Its answer is the probability of true."""

    type: Literal["noul"]
    instructions: Entry = None
    criteria: NoulCriteria | None = None


class ChoiceQuestion(_Lenient):
    """One of several options. `criteria` maps each option's name to what it means (1 to 256 options); the answer
    gives every option's probability under the same names. With `multiple` true, any of them: each option its own
    probability of applying (a family that answers such questions; others refuse them)."""

    type: Literal["choice"]
    instructions: Entry = None
    criteria: dict[str, Entry]
    multiple: bool = False

    @model_validator(mode="after")
    def _check(self) -> "ChoiceQuestion":
        if not self.criteria:
            raise ValueError("choice question needs at least one option in criteria")
        if len(self.criteria) > MAX_CHOICE_OPTIONS:
            raise ValueError(f"choice question has {len(self.criteria)} options, maximum is {MAX_CHOICE_OPTIONS}")
        return self


class ScoreQuestion(_Lenient):
    """A level on an ordered scale. `criteria` lists the levels from the lowest (1 to 256); the answer is keyed by
    each level's index as a string, "0" for the first."""

    type: Literal["score"]
    instructions: Entry = None
    criteria: list[Entry]

    @model_validator(mode="after")
    def _check(self) -> "ScoreQuestion":
        if not self.criteria:
            raise ValueError("score question needs at least one level in criteria")
        if len(self.criteria) > MAX_SCORE_LEVELS:
            raise ValueError(f"score question has {len(self.criteria)} levels, maximum is {MAX_SCORE_LEVELS}")
        return self


class TextQuestion(_Lenient):
    """A span of text read from the state, or nothing when it is absent."""

    type: Literal["text"]
    instructions: Entry = None


class NumberQuestion(_Lenient):
    """A number read from the state (`unit`, the number's), or with `range` [low, high] an estimate on that scale,
    `step` apart when given."""

    type: Literal["number"]
    instructions: Entry = None
    unit: str | None = None
    range: list[float] | None = None
    step: float | None = None

    @model_validator(mode="after")
    def _check(self) -> "NumberQuestion":
        if self.step is not None and self.range is None:
            raise ValueError('"step" needs a "range": {"type": "number", "range": [0, 10], "step": 1}')
        if self.range is not None:
            if (len(self.range) != 2 or not self.range[0] < self.range[1]
                    or not all(map(math.isfinite, (*self.range, self.range[1] - self.range[0])))):
                raise ValueError("an estimate's range is [low, high], two finite numbers with low below high")
            if self.step is not None:
                n = (self.range[1] - self.range[0]) / self.step if self.step > 0 else -1
                if n <= 0 or not math.isfinite(n) or not math.isclose(n, round(n)):
                    raise ValueError(f"an estimate's step, above 0, divides its range: not {self.range} in steps of "
                                     f"{self.step}")
        return self


class DateQuestion(_Lenient):
    """A date read from the state."""

    type: Literal["date"]
    instructions: Entry = None


class BoxQuestion(_Lenient):
    """Where one object is in the request's picture: its four edges, or nothing."""

    type: Literal["box"]
    instructions: Entry = None


class BoxesQuestion(_Lenient):
    """Every instance of something in the request's picture, in reading order; `max`, the most read."""

    type: Literal["boxes"]
    instructions: Entry = None
    max: int | None = Field(default=None, ge=1)


class SpanQuestion(_Lenient):
    """Every stretch of the state one of the labels names: people, amounts, claims nothing supports. `criteria` lists the
    labels (1 to 255) or maps each to what it means; a label is found any number of times, or not at all. In a state of
    several texts, `target` names the one to read. `threshold`: the score a stretch needs; both are the family's when
    left out."""

    type: Literal["span"]
    instructions: Entry = None
    criteria: dict[str, Entry] | list[str]
    target: str | None = None
    threshold: float | None = Field(default=None, ge=0, le=1)

    @model_validator(mode="after")
    def _check(self) -> "SpanQuestion":
        if not 1 <= len(self.criteria) <= MAX_SPAN_LABELS:
            raise ValueError(f"span question has {len(self.criteria)} labels: 1 to {MAX_SPAN_LABELS} are read")
        if len(set(self.criteria)) != len(self.criteria):
            raise ValueError("span question names a label twice")
        if self.target == "":
            raise ValueError("span question's target is empty: name one of the state's texts, or leave target out")
        return self


Question = Union[NoulQuestion, ChoiceQuestion, ScoreQuestion, TextQuestion, NumberQuestion, DateQuestion, BoxQuestion,
                 BoxesQuestion, SpanQuestion]
# the types every family answers; the others only where a family says so (formats.base.Format.question_types)
BASIC_TYPES = frozenset({"noul", "choice", "score"})


class SystemOneRequest(_Lenient):
    """One state and the questions asked about it. `state` is any JSON value (text, an object, chat messages), which
    the family renders; `questions` maps a name to each question, and the answers come back under the same names.
    `model` is the served model's name, one of its aliases or "jev-latest". Undeclared keys such as `images` are kept
    for the family that reads them."""

    state: Any = None
    model: str = "jev-latest"
    questions: dict[str, Question] = Field(discriminator=None)

    @model_validator(mode="before")
    @classmethod
    def _whole_text(cls, data: Any, info: ValidationInfo) -> Any:
        """When the validation context asks for it (it costs a second reading of the body): no text holds half of a
        surrogate pair, which no tokenizer takes."""
        if info.context:
            try:
                json.dumps(data, ensure_ascii=False).encode()
            except UnicodeEncodeError as e:
                raise ValueError(f"a text holds \\u{ord(e.object[e.start]):04x}, half of a character, as a text cut inside "
                                 "an emoji does") from None
        return data

    @model_validator(mode="after")
    def _check(self) -> "SystemOneRequest":
        if not self.questions:
            raise ValueError("at least one question is required")
        given = self.model_extra or {}
        for field, kind, what in (("images", list, "list"), ("media", list, "list"), ("stream_id", str, "string")):
            if not isinstance(given.get(field), (kind, type(None))):
                raise ValueError(f"{field} must be a {what}")
        return self


class NoulAnswer(BaseModel):
    """`noul`: the probability of true, from 0 to 1."""

    type: Literal["noul"] = "noul"
    noul: float


class ChoiceAnswer(BaseModel):
    """`choice`: the most probable option; `probabilities`: every option's, summing to 1; `confidence`: the top
    probability rescaled from uniform (0) to certain (1), as api/answers.py computes it."""

    type: Literal["choice"] = "choice"
    choice: str
    probabilities: dict[str, float]
    confidence: float


class ScoreAnswer(BaseModel):
    """`score`: the expected level index under `probabilities` (keyed "0", "1", ...); `legend`: the level each index
    stands for, as the question gave it; `confidence`: 1 when every bit of probability is on the most likely level,
    0 when it is spread as widely as the uniform distribution or wider."""

    type: Literal["score"] = "score"
    score: float
    legend: dict[str, Entry]
    probabilities: dict[str, float]
    confidence: float


class ChoicesAnswer(BaseModel):
    """A choice with `multiple` true: `choices`, the options whose probability is at least one half; `probabilities`,
    each option's own probability of applying."""

    type: Literal["choice"] = "choice"
    choices: list[str]
    probabilities: dict[str, float]


class TextAnswer(BaseModel):
    """`text`: what was read (None when not found); `span`: its [start, end) characters in the state as the family
    renders it; `found`: the probability it is there; `path`: the JSON pointer of the string it sits in, if any."""

    type: Literal["text"] = "text"
    text: str | None
    span: list[int] | None = None
    found: float
    path: str | None = None


class NumberAnswer(BaseModel):
    """A number read from the state: `number`, the value written (None when not found or not one value), `unit`, the
    `text` it was read from, `span`, `found` and `path` as for text."""

    type: Literal["number"] = "number"
    number: int | float | None
    unit: str | None = None
    text: str | None
    span: list[int] | None = None
    found: float
    path: str | None = None


class EstimateAnswer(BaseModel):
    """A number with a `range`: `number`, the median estimate, and `interval`, its 10th and 90th percentiles."""

    type: Literal["number"] = "number"
    number: float
    interval: list[float]
    unit: str | None = None


class DateAnswer(BaseModel):
    """`date`: ISO 8601, read from the state (`text`, `span`, `found`, `path` as for text)."""

    type: Literal["date"] = "date"
    date: str | None
    text: str | None = None
    span: list[int] | None = None
    found: float
    path: str | None = None


class Box(BaseModel):
    """Edges as fractions of the picture: top and bottom from its top edge, left and right from its left edge."""

    top: float
    bottom: float
    left: float
    right: float


class BoxAnswer(BaseModel):
    """`box`: the object's edges (None when not found); `found`: the probability it is there; `confidence`: how
    likely the box overlaps it."""

    type: Literal["box"] = "box"
    box: Box | None
    found: float
    confidence: float


class FoundBox(BaseModel):
    box: Box
    found: float
    confidence: float


class BoxesAnswer(BaseModel):
    """`boxes`: every instance found, in reading order; `count`: how many; `at_least`: every block read was found, so
    there may be more; `presence`: the probability of at least k instances, k = 1, 2, ..."""

    type: Literal["boxes"] = "boxes"
    boxes: list[FoundBox]
    count: int
    at_least: bool
    presence: list[float]


class FoundSpan(BaseModel):
    """One stretch a span question found: its `label`, its `text`, its characters [`start`, `end`) in the text read, and
    its `score`, how sure the model is of it (0 to 1)."""

    label: str
    text: str
    start: int
    end: int
    score: float


class SpanAnswer(BaseModel):
    """`spans`: every stretch found, in reading order; `target`: the part of the state read, when it holds several texts;
    `threshold`: the score a stretch needed."""

    type: Literal["span"] = "span"
    spans: list[FoundSpan]
    target: str | None = None
    threshold: float


Answer = Union[NoulAnswer, ChoiceAnswer, ScoreAnswer, ChoicesAnswer, TextAnswer, NumberAnswer, EstimateAnswer,
               DateAnswer, BoxAnswer, BoxesAnswer, SpanAnswer]


class Usage(BaseModel):
    """`input_tokens`: the tokens Flide read for the request; `output_tokens`: one per question answered."""

    input_tokens: int
    output_tokens: int


class SystemOneResponse(BaseModel):
    """The answer to a SystemOneRequest: the served model's name, an answer under each question's name, and usage."""

    model: str
    answers: dict[str, Answer]
    usage: Usage


class ModelMetadata(BaseModel):
    """One entry of GET /v1/models: the served model or one of its aliases."""

    name: str
    description: str
    release_date: str


class ModelMetadataList(BaseModel):
    """GET /v1/models: the served model first, then its aliases."""

    models: list[ModelMetadata]

# SPDX-License-Identifier: Apache-2.0
