"""The release's prompt (qwen_audio_jev.protocol and hf.processing_jev): the task as compact JSON in the system
message, then the user message of the clips' spans and the decision token, read at that token. The text is tokenized in
the pieces the release encodes apart, so the token ids are the release's. A streaming request (hf.streaming_jev) has one
clip and one question: the user message opens the audio and every 160 ms chunk's audio token is followed by the
streaming decision token, read at each (stream_prefix)."""
from __future__ import annotations

import json

MODEL = "qwen-audio-jev"
SYSTEM = "You are an audio decision model. Base each answer on the supplied audio."
DECIDE = "<decide>"
STREAM_DECIDE = "<decide_streaming>"
AUDIO_START = "<|audio_start|>"
AUDIO_END = "<|audio_end|>"
ROLES = ("input", "reference", "comparison")
NOUL_DEFAULT = {"true": "The proposition in the question is true.", "false": "The proposition in the question is false."}
STREAM_NOUL_DEFAULT = {"true": "The proposition is supported by the audio.",
                       "false": "The proposition is not supported by the audio."}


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


def stream_criteria(kind: str, value):
    """A streaming question's criteria as the release writes them (protocol._prompt_bundle, streaming): a noul without
    sentences of its own says the proposition is or is not supported by the audio, a score's levels are keyed "0", "1",
    and so on."""
    crit = criteria(kind, value)
    if kind == "noul" and crit is NOUL_DEFAULT:
        return STREAM_NOUL_DEFAULT
    if kind == "score":
        return {str(i): level for i, level in enumerate(crit)}
    return crit


def stream_prefix(qid: str, kind: str, instructions: str, crit, roles: list[str]) -> str:
    """The text before a stream's first chunk, which the release encodes whole: the system turn, the user header and
    the audio start."""
    if len(roles) != 1:
        raise ValueError("streaming reads exactly one clip")
    return system_text(qid, kind, instructions, crit, roles) + "<|im_start|>user\n" + AUDIO_START

# SPDX-License-Identifier: Apache-2.0 AND MIT
