"""The release's prompt (qwen_audio_jev.protocol and hf.processing_jev, non-streaming): the task as compact JSON in the
system message, then the user message of the clips' spans and the decision token, read at that token. The text is
tokenized in the pieces the release encodes apart, so the token ids are the release's."""
from __future__ import annotations

import json

MODEL = "qwen-audio-jev"
SYSTEM = "You are an audio decision model. Base each answer on the supplied audio."
DECIDE = "<decide>"
AUDIO_START = "<|audio_start|>"
AUDIO_END = "<|audio_end|>"
ROLES = ("input", "reference", "comparison")
NOUL_DEFAULT = {"true": "The proposition in the question is true.", "false": "The proposition in the question is false."}


def compact(value) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def criteria(kind: str, value):
    """A question's criteria as the release checks and writes them (protocol.criteria_for, and the true/false
    sentences it puts in for a noul without criteria)."""
    if kind == "choice":
        if isinstance(value, list):
            if not all(isinstance(x, str) for x in value) or len(set(value)) != len(value):
                raise ValueError("choice options must be distinct strings")
            value = {x: x for x in value}
        if not isinstance(value, dict) or not 2 <= len(value) <= 64:
            raise ValueError("a choice has 2 to 64 options")
        if not all(isinstance(k, str) and k.strip() and (v is None or isinstance(v, str) and v.strip())
                   for k, v in value.items()):
            raise ValueError("choice criteria map nonempty option names to descriptions or null")
        return value
    if kind == "noul":
        if value is None or value == [0, 1] and not any(isinstance(x, bool) for x in value):
            return NOUL_DEFAULT
        if not (isinstance(value, dict) and set(value) == {"true", "false"}
                and all(isinstance(x, str) and x.strip() for x in value.values())):
            raise ValueError("noul criteria are [0, 1] or descriptions of true and false")
        return value
    if kind == "score":
        if not isinstance(value, list) or not 2 <= len(value) <= 10:
            raise ValueError("a score has 2 to 10 ordered levels")
        if not all(isinstance(x, str) and x.strip() for x in value) or len(set(value)) != len(value):
            raise ValueError("score levels are distinct nonempty strings, lowest first")
        return value
    raise ValueError(f"question type {kind!r}: choice, noul or score")


def system_text(qid: str, kind: str, instructions: str, crit, roles: list[str]) -> str:
    """The system turn with its end marker and newline, as the release renders it before encoding."""
    if not isinstance(instructions, str) or not instructions.strip():
        raise ValueError(f"question {qid!r}: instructions are a nonempty string")
    if not qid.strip():
        raise ValueError("a question's name is nonempty")
    if not 1 <= len(roles) <= 2 or any(r not in ROLES for r in roles):
        raise ValueError("one or two clips, each with the role input, reference or comparison")
    request = {"state": {"audio": [{"id": f"audio_{i}", "role": r} for i, r in enumerate(roles)]}, "model": MODEL,
               "questions": {qid: {"type": kind, "instructions": instructions, "criteria": crit}}}
    text = compact(request)
    if DECIDE in text or "<decide_streaming>" in text:
        raise ValueError("a question may not hold the decision tokens")
    return f"<|im_start|>system\n{SYSTEM}\n\n{text}<|im_end|>\n"


def pieces(qid: str, kind: str, instructions: str, crit, roles: list[str]) -> list[str | int]:
    """The prompt as text pieces to encode apart and clip indices between them: system turn, user header, then for
    each clip its start marker, the clip, its end marker (joined to what follows), and the decision token."""
    out: list[str | int] = [system_text(qid, kind, instructions, crit, roles), "<|im_start|>user\n"]
    for i in range(len(roles)):
        out += [AUDIO_START if i == 0 else AUDIO_END + AUDIO_START, i]
    out.append(AUDIO_END + DECIDE)
    return out

# SPDX-License-Identifier: Apache-2.0 AND MIT
