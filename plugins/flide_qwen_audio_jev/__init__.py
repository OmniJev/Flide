"""Qwen-Audio-Jev family (FunAudioLLM/Qwen-Audio-3.1-Jev and -Jev-Tiny; github.com/QwenAudio/Qwen-Audio-Jev at
144576d): audio decision checkpoints read as the release's HF backend reads them (qwen_audio_jev.hf).

A request carries one or two clips in `audio` (data URLs or base64 of WAV, MP3, FLAC or anything FFmpeg reads) and
their roles in `audio_roles` ("input", "reference" or "comparison"; "input" each by default). Every question is a
prompt of its own (prompt.py): the system message with the task as compact JSON, then the clips' spans and the decision
token, read at that token by three linear heads (choice over up to 64 options, noul, score over up to 10 levels). A
clip is decoded to 16 kHz mono and read as Whisper log-mel frames (audio.py); the encoder and adaptor turn sixteen
frames (Tiny) or eight (the full-size checkpoint) into one decoder token (encoder.py). The question comes before the
audio, so the prompt up to the first clip is the plan's prefix and the clips sit in the branch
(formats.base.Plan.branch_media): requests of a round that ask the same question about different clips share it. A noul
answers the sigmoid of its logit, a choice and a score the softmax over their first options or levels; a question's
`score_values` (numbers rising with the levels) also give the expected value on that scale, in the meta's
`mapped_scores`. The release's 2,048-token limit holds (`max_length` 4096 or 8192 as its seq_length allows).

A request with `streaming` true (Tiny only, as the release streams) has one clip and one question and is answered every
160 ms of it (hf.streaming_jev, a file read whole): each 2560-sample chunk's features are its own, the chunks are
encoded in the release's groups, each becomes one decoder token followed by the streaming decision token, and the heads
read every such token in one pass over the stream. A stream that ends inside a chunk needs `pad_final_chunk` (zeros to
the chunk's end). The answers hold the last step's; the response's `stream` holds every step's, with its end sample
and time, as the release's stream response does. With a `stream_id` the request is one part of a live stream: its
clip is the audio that came since the last part, in whole chunks, and the engine runs it after the chunks the stream
already holds, from the state they left (formats.base.Stream), so each part costs its own chunks alone; the steps are
counted from the stream's start, and the part with `pad_final_chunk` ends the stream.
"""
from __future__ import annotations

import json
import logging
import math
from pathlib import Path
from typing import Any

import numpy as np
import torch
import transformers
from safetensors import safe_open
from torch.nn import functional as F

from flide.formats import register
from flide.formats.answers import make_choice, make_noul, make_score
from flide.formats.base import Format, Plan, Read, Stream, media_bytes
from flide.formats.schema import SystemOneRequest, SystemOneResponse, Usage

from . import audio, prompt


class StreamingResponse(SystemOneResponse):
    """A streaming request's response: the last step's answers, and under `stream` every step's."""

    stream: dict[str, Any]


MODEL_TYPE = "qwen_audio_jev"

HEAD = "jev"
READS = (Read(HEAD),)
CHOICE, NOUL, SCORE = 64, 1, 10   # the heads' widths, concatenated in this order
LENGTHS = (2048, 4096, 8192)

log = logging.getLogger(__name__)


def _sigmoid(x: float) -> float:
    return 1 / (1 + math.exp(-x)) if x >= 0 else math.exp(x) / (1 + math.exp(x))


def _softmax(logits: list[float]) -> list[float]:
    m = max(logits)
    w = [math.exp(x - m) for x in logits]
    s = sum(w)
    return [x / s for x in w]


class _Heads:
    """The checkpoint's three decision heads in bfloat16 on the final hidden state, as the release reads them; logits
    [rows, 75] in float32 (choice, noul, score)."""

    def __init__(self, tensors: dict, device):
        self.w = [(tensors[f"jev_decision_head.{k}.weight"].to(device), tensors[f"jev_decision_head.{k}.bias"].to(device))
                  for k in ("choice", "noul", "score")]

    def __call__(self, h):
        h = h.to(self.w[0][0].dtype)
        return torch.cat([F.linear(h, w, b) for w, b in self.w], -1).float()


@register(MODEL_TYPE)
class QwenAudioJev(Format):
    name = MODEL_TYPE
    backbones = (MODEL_TYPE,)
    max_choice_options = CHOICE
    max_score_levels = SCORE

    @classmethod
    def detect(cls, model_dir: str, config: Any, decision_config: dict | None) -> bool:
        return getattr(config, "model_type", None) == MODEL_TYPE

    def __init__(self, model_dir: str, max_length: int = 2048, **_):
        if max_length not in LENGTHS:
            raise ValueError(f"max_length is one of {LENGTHS}, as the release's seq_length")
        self.model_dir = model_dir
        self.max_length = max_length
        raw = json.loads((Path(model_dir) / "config.json").read_text())
        c = raw["audio_config"]
        self.window = c["window_size"]
        self.rate = 4 * c["adaptor_downsample_rate"]   # two stride-2 convolutions, then the adaptor's frames
        if (raw.get("max_choice_options"), raw.get("max_score_levels")) != (CHOICE, SCORE):
            raise ValueError("qwen_audio_jev: heads of 64 choice options and 10 score levels expected")
        self.tokenizer = transformers.Qwen2Tokenizer.from_pretrained(model_dir, local_files_only=True)
        with np.load(Path(model_dir) / "mel_filters.npz", allow_pickle=False) as f:
            self.filters = torch.from_numpy(f["mel_128"])
        self.decide = self.tokenizer.convert_tokens_to_ids(prompt.DECIDE)
        marker = self.tokenizer.convert_tokens_to_ids(prompt.STREAM_DECIDE)   # a streaming-trained Tiny's token
        known = self.rate == 16 and isinstance(marker, int) and marker != self.tokenizer.unk_token_id
        self.stream_marker = marker if known else None
        self.whole_stream = self.max_length if known else None   # a streaming request reads past the flat graphs' slots
        self._fixed: dict[str, list[int]] = {}
        note = audio.pyav_note()
        if note:
            log.info(note)

    def load_heads(self, backbone) -> dict[str, Any]:
        root = Path(self.model_dir)
        tensors = {}
        if getattr(backbone, "blank", False):   # loaded without weights (`flide kernels export`): zero heads

            hidden = json.loads((root / "config.json").read_text())["hidden_size"]
            for k, n in (("choice", CHOICE), ("noul", 1), ("score", SCORE)):
                tensors[f"jev_decision_head.{k}.weight"] = torch.zeros(n, hidden, dtype=torch.bfloat16)
                tensors[f"jev_decision_head.{k}.bias"] = torch.zeros(n, dtype=torch.bfloat16)
            return {HEAD: _Heads(tensors, backbone.device)}
        index = root / "model.safetensors.index.json"
        files = sorted(set(json.loads(index.read_text())["weight_map"].values())) if index.is_file() else \
            ["model.safetensors"]
        for name in files:
            with safe_open(str(root / name), framework="pt", device="cpu") as f:
                tensors.update({k: f.get_tensor(k) for k in f.keys() if k.startswith("jev_decision_head.")})
        return {HEAD: _Heads(tensors, backbone.device)}

    def _encode(self, text: str, fixed: bool = False) -> list[int]:
        if not fixed:
            return self.tokenizer.encode(text)
        if text not in self._fixed:
            self._fixed[text] = self.tokenizer.encode(text)
        return self._fixed[text]

    def _clips(self, request) -> tuple[list, list[str]]:
        clips = getattr(request, "audio", None)
        if isinstance(clips, str):
            clips = [clips]
        if not isinstance(clips, list) or not 1 <= len(clips) <= 2 or not all(isinstance(c, str) for c in clips):
            raise ValueError("audio: one or two clips, each a data URL or base64 string of an audio file")
        roles = getattr(request, "audio_roles", None)
        if roles is None:
            roles = ["input"] * len(clips)
        if not isinstance(roles, list) or len(roles) != len(clips):
            raise ValueError("audio_roles: one role a clip")
        speech = [audio.log_mel(audio.samples(media_bytes(c, "audio")), self.filters) for c in clips]
        return speech, roles

    @staticmethod
    def _question(qid: str, q) -> tuple[Any, Any, Any]:
        """A question's criteria as the request gives them (None for a noul's default sentences), as the release
        checks them (prompt.criteria) and its `score_values`, checked."""
        if q.type == "noul":
            c = q.criteria
            raw = None if c is None or (c.true is None and c.false is None) else {"true": c.true, "false": c.false}
        else:
            raw = dict(q.criteria) if q.type == "choice" else list(q.criteria)
        crit = prompt.criteria(q.type, raw)
        values = getattr(q, "score_values", None)
        if values is not None:
            if q.type != "score" or not isinstance(values, list) or len(values) != len(crit) or not all(
                    type(x) in (int, float) and math.isfinite(x) for x in values) or any(
                    a >= b for a, b in zip(values, values[1:])):
                raise ValueError(f"question {qid!r}: score_values are finite numbers rising with the levels")
        return raw, crit, values

    def plan(self, request: SystemOneRequest, **_) -> Plan:
        if getattr(request, "images", None) or getattr(request, "video", None):
            raise ValueError("images: the qwen_audio_jev family hears audio only")
        if request.state not in (None, "", {}, []):
            raise ValueError("state: the qwen_audio_jev family reads the clips in `audio` and no text state")
        streaming, pad = getattr(request, "streaming", False), getattr(request, "pad_final_chunk", False)
        if type(streaming) is not bool or type(pad) is not bool or pad and not streaming:
            raise ValueError("streaming and pad_final_chunk are true or false, pad_final_chunk only with streaming")
        if getattr(request, "stream_id", None) is not None and not streaming:
            raise ValueError("stream_id: only with streaming")
        if streaming:
            return self._stream_plan(request, pad)
        speech, roles = self._clips(request)
        counts = [audio.token_count(s.shape[0], self.rate, self.window) for s in speech]
        seqs, spans, data = [], [], []
        for qid, q in request.questions.items():
            _, crit, values = self._question(qid, q)
            ids, sp = [], []
            for k, piece in enumerate(prompt.pieces(qid, q.type, q.instructions, crit, roles)):
                if isinstance(piece, str):
                    ids += self._encode(piece, fixed=k > 0)
                else:
                    sp.append((len(ids), counts[piece]))
                    ids += [0] * counts[piece]
            if len(ids) > self.max_length or ids[-1] != self.decide:
                raise ValueError(f"question {qid!r}: {len(ids)} tokens, more than the {self.max_length} the release "
                                 "reads (max_length)")
            seqs.append(ids)
            spans.append(sp)
            data.append((qid, q.type, crit, values))
        cut = min(sp[0][0] for sp in spans)   # the prefix holds no clip
        s0 = seqs[0]
        n = 0
        while n < cut and all(s[n] == s0[n] for s in seqs[1:]):
            n += 1
        value = {"speech": speech}   # one object for every question of the request: its clips are encoded once
        media = [(tuple((a - n, c) for a, c in sp), value) for sp in spans]
        return Plan(s0[:n], [s[n:] for s in seqs], READS, data=data, branch_media=media)

    def _stream_plan(self, request, pad: bool) -> Plan:
        """One clip and one question read every 160 ms, or a live stream's next part (the module's docstring)."""
        key = getattr(request, "stream_id", None)
        if key is not None and (not isinstance(key, str) or not key or len(key) > 256):
            raise ValueError("stream_id: a name of 1 to 256 characters")
        if self.stream_marker is None:
            raise ValueError("streaming: the release streams with Qwen-Audio-3.1-Jev-Tiny trained with "
                             "<decide_streaming>, and this checkpoint has no such token")
        clips = getattr(request, "audio", None)
        if isinstance(clips, str):
            clips = [clips]
        if not isinstance(clips, list) or len(clips) != 1 or not isinstance(clips[0], str):
            raise ValueError("audio: a stream is one clip, a data URL or base64 string of an audio file")
        roles = getattr(request, "audio_roles", None)
        roles = ["input"] if roles is None else roles
        if len(request.questions) != 1:
            raise ValueError("questions: a stream answers one question")
        ((qid, q),) = request.questions.items()
        raw, crit, values = self._question(qid, q)
        prefix = self._encode(prompt.stream_prefix(qid, q.type, q.instructions, prompt.stream_criteria(q.type, raw),
                                                   roles if isinstance(roles, list) else [roles]))
        wave_ = audio.samples(media_bytes(clips[0], "audio"), cut=False)
        n = wave_.numel()
        padding = -n % audio.CHUNK
        if padding and not pad:
            raise ValueError("audio: the stream ends inside a 160 ms chunk (2560 samples); pad_final_chunk pads it")
        steps = (n + padding) // audio.CHUNK
        if steps == 0:
            raise ValueError("audio: a stream's clip holds no samples")
        if key is None and len(prefix) + 2 * steps > self.max_length:
            raise ValueError(f"audio: a stream of {steps} chunks takes {len(prefix) + 2 * steps} tokens, more than the "
                             f"{self.max_length} the release reads (max_length)")
        speech = audio.chunk_log_mel(torch.nn.functional.pad(wave_, (0, padding)), self.filters)
        reads = (Read(HEAD, positions=tuple(2 * k + 1 - 2 * steps for k in range(steps))),)
        media = [(tuple((2 * k, 1) for k in range(steps)), {"speech": speech})]
        data = {"stream": (qid, q.type, crit, values, n, padding, key)}
        live = None if key is None else Stream(key, end=pad, limit=self.max_length)
        return Plan(prefix, [[0, self.stream_marker] * steps], reads, data=data, branch_media=media, stream=live)

    @staticmethod
    def _answer(kind: str, crit, values, logits):
        """One reading's answer, and the expected value on the question's `score_values` (else None)."""
        if kind == "noul":
            return make_noul(_sigmoid(logits[CHOICE])), None
        probs = _softmax(logits[:len(crit)] if kind == "choice" else logits[CHOICE + NOUL:CHOICE + NOUL + len(crit)])
        if kind == "choice":
            return make_choice(list(crit), probs), None
        mapped = None if values is None else float(sum(v * p for v, p in zip(values, probs)))
        return make_score(list(crit), probs), mapped

    def finish(self, request: SystemOneRequest, plan: Plan, outputs, **_):
        if isinstance(plan.data, dict):
            return self._stream_finish(plan, outputs)
        answers, mapped = {}, {}
        for (qid, kind, crit, values), branch in zip(plan.data, outputs):
            answers[qid], value = self._answer(kind, crit, values, branch[0][0])
            if value is not None:
                mapped[qid] = value
        meta = {"format": MODEL_TYPE, "prefix_tokens": len(plan.prefix), "sequences": len(plan.suffixes)}
        if mapped:
            meta["mapped_scores"] = mapped
        usage = Usage(input_tokens=plan.tokens, output_tokens=len(answers))
        return SystemOneResponse(model="", answers=answers, usage=usage), meta


    def _stream_finish(self, plan: Plan, outputs):
        """Every step's answer, the last one's as the request's (the module's docstring)."""
        qid, kind, crit, values, n, padding, key = plan.data["stream"]
        rows = outputs[0][0]
        rows = rows.tolist() if isinstance(rows, torch.Tensor) else [list(map(float, r)) for r in rows]
        before = (outputs[1] - len(plan.prefix)) // 2 if key is not None else 0   # chunks the stream held before
        steps, answer = [], None
        for k, logits in enumerate(rows, 1):
            answer, value = self._answer(kind, crit, values, logits)
            end = before * audio.CHUNK + min(k * audio.CHUNK, n)
            step = {"step": before + k, "end_sample": end, "time_seconds": end / audio.RATE,
                    "answer": answer.model_dump()}
            if kind == "score":
                p = answer.probabilities
                step["score_level"] = max(range(len(p)), key=lambda i: p[str(i)])
            if value is not None:
                step["mapped_score"] = value
            if padding and k == len(rows):
                step["padded_samples"] = padding
            steps.append(step)
        meta = {"format": MODEL_TYPE, "prefix_tokens": len(plan.prefix), "sequences": 1}
        stream = {"sample_rate": audio.RATE, "chunk_samples": audio.CHUNK, "audio_samples": before * audio.CHUNK + n,
                  "padded_samples": padding, "steps": steps}
        if key is not None:
            stream["stream_id"] = key
        usage = Usage(input_tokens=plan.tokens, output_tokens=len(steps))
        return StreamingResponse(model="", answers={qid: answer}, usage=usage, stream=stream), meta

# SPDX-License-Identifier: Apache-2.0 AND MIT
