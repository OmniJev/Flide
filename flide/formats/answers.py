"""Answer assembly: probabilities to typed answers, with TypeSafe's confidence formulas.

The two confidence functions are ported from typesafe-ai/system-one-adapter-python
(MIT License, Copyright (c) 2026 TypeSafe AI) and verified against Jev's published answers
(mean absolute error 0.013 for Choice, 0.005 for Score, within two-decimal rounding).
"""
from __future__ import annotations

import json
import math
from typing import Any, Sequence

from .schema import ChoiceAnswer, NoulAnswer, ScoreAnswer


def set_fields(model: Any) -> dict:
    """The fields a caller set on a request part (pydantic model or dict), extra keys included, as a dict."""
    if model is None:
        return {}
    if isinstance(model, dict):
        return model
    return {k: getattr(model, k) for k in model.model_fields_set} | dict(model.model_extra or {})


def entry_text(entry: Any) -> str:
    """An instructions or criteria entry (string, object, array or null) as text, objects as indented JSON."""
    if entry is None:
        return ""
    if isinstance(entry, str):
        return entry.strip()
    return json.dumps(entry, ensure_ascii=False, indent=2)


def softmax(logits: Sequence[float], add=sum) -> list[float]:
    """`add` adds up the weights. Some releases use math.fsum, which rounds once: an answer's last bit can then differ from
    the one with sum."""
    m = max(logits)
    w = [math.exp(x - m) for x in logits]
    s = add(w)
    return [x / s for x in w]


def softmax_at(logits: Sequence[float], t: float) -> list[float]:
    """softmax at temperature `t`, which divides each logit's distance from the largest: softmax of the logits already
    over `t` rounds differently."""
    m = max(logits)
    return softmax([(x - m) / t for x in logits])


def logsumexp(logits: Sequence[float]) -> float:
    m = max(logits)
    return m + math.log(sum(math.exp(x - m) for x in logits))


def log_softmax(logits: Sequence[float]) -> list[float]:
    s = logsumexp(logits)
    return [x - s for x in logits]


def _normalize(probs: Sequence[float]) -> list[float]:
    total = float(sum(probs))
    if total <= 0:
        return [1.0 / len(probs)] * len(probs)
    return [float(p) / total for p in probs]


def choice_confidence(probs: Sequence[float]) -> float:
    """Peak probability rescaled from uniform (0) to certainty (1)."""
    if len(probs) == 1:
        return 1.0
    p = _normalize(probs)
    uniform = 1.0 / len(p)
    return (max(p) - uniform) / (1.0 - uniform)


def score_confidence(probs: Sequence[float]) -> float:
    """One minus the probability-weighted mean absolute deviation from the modal level,
    normalised by the mean absolute deviation of the uniform distribution over the levels."""
    if len(probs) == 1:
        return 1.0
    p = _normalize(probs)
    k = len(p)
    mode = max(range(k), key=p.__getitem__)
    distance = sum(pi * abs(i - mode) for i, pi in enumerate(p))
    center = (k - 1) / 2
    uniform_mad = sum(abs(i - center) for i in range(k)) / k
    return max(0.0, 1.0 - distance / uniform_mad)


def expected_score(probs: Sequence[float]) -> float:
    p = _normalize(probs)
    return float(sum(i * pi for i, pi in enumerate(p)))


def _round(x: float, nd: int = 6) -> float:
    return float(round(x, nd))


def make_noul(p_yes: float) -> NoulAnswer:
    return NoulAnswer(noul=_round(min(1.0, max(0.0, float(p_yes)))))


def make_choice(options: Sequence[str], probs: Sequence[float]) -> ChoiceAnswer:
    p = _normalize(probs)
    best = max(range(len(p)), key=p.__getitem__)
    return ChoiceAnswer(
        choice=options[best],
        probabilities={o: _round(pi) for o, pi in zip(options, p)},
        confidence=_round(choice_confidence(p)),
    )


def make_score(levels: Sequence[Any], probs: Sequence[float]) -> ScoreAnswer:
    p = _normalize(probs)
    return ScoreAnswer(
        score=_round(expected_score(p)),
        legend={str(i): lvl for i, lvl in enumerate(levels)},
        probabilities={str(i): _round(pi) for i, pi in enumerate(p)},
        confidence=_round(score_confidence(p)),
    )

# SPDX-License-Identifier: Apache-2.0 AND MIT
