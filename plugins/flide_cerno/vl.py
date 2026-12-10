"""Cerno-VL (apertixai/cerno-vl-2b-v1.0 and cerno-vl-4b-v1.0 on Qwen3.5 with its vision tower, decider_config.json reader
"cerno-vl"): the release's evals/decision_index/engine_vl.py.

Every choice question is a prompt of its own, layout qwen35_qhbc_empty_think_v1: a user turn opened by "Question:" and
the question, the images (one placeholder line each, each after an "[Image k]" line when there are two or more), the
context (a string stripped, anything else JSON, an empty state "Examine the attached image(s) to make a decision."),
the question again with its options, "(A) ..." up to ten, past ten "(" and the option's single-token label (A..Z, then
two capitals) tokenized apart, then "Think it through briefly, then answer with the option letter only." and the reply
opened with "Answer: (" after an empty think block. The whole prompt is one block, read both ways in the full-attention
layers, the Gated DeltaNet layers causal. The answer is the untied 255-way head readout.safetensors at the last token,
cut to the question's options, softmax at the temperature of the option-count bucket (temp_bin for two options, temp_mc
for 3 to 10, temp_wide past 10). Images go to the processor as sent, or past 1,638,400 pixels downscaled to fit (aspect
kept, LANCZOS, re-encoded as PNG for PNG sources and JPEG quality 95 otherwise). Choice questions of 2 to 255 options;
prompts of up to 65,536 tokens. The vision tower runs in float32 (the backbone's float32_vision), its features rounded
once as they enter the decoder."""
from __future__ import annotations

import io
import json
import math
from pathlib import Path
from typing import Any

import torch
from PIL import Image

from flide.api.answers import make_choice
from flide.api.schema import SystemOneRequest, SystemOneResponse, Usage
from flide.formats import register
from flide.formats.base import Format, Plan, Read, media_bytes
from flide.formats.next_token import NextToken, TokenRows

READER = "cerno-vl"
PROMPT_FORMAT = "qwen35_qhbc_empty_think_v1"
MAX_PIXELS = 1638400
MAX_PROMPT = 65536
MAX_OPTIONS = 255
LETTERS = "ABCDEFGHIJ"
IMG_TOKEN = "<|vision_start|><|image_pad|><|vision_end|>"
CHAT_PREFIX = "<|im_start|>user\n"
BODY_TAIL = "\n\nThink it through briefly, then answer with the option letter only."
CHAT_SUFFIX = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\nAnswer: ("
EMPTY_STATE = "Examine the attached image(s) to make a decision."
READ = Read("labels")


def fit(w: int, h: int, max_pixels: int) -> tuple[int, int]:
    if not max_pixels or w * h <= max_pixels:
        return w, h
    s = (max_pixels / (w * h)) ** 0.5
    w2, h2 = max(1, int(w * s)), max(1, int(h * s))
    while w2 * h2 > max_pixels:
        if w2 >= h2:
            w2 -= 1
        else:
            h2 -= 1
    return w2, h2


def capped(raw: bytes, max_pixels: int) -> bytes:
    with Image.open(io.BytesIO(raw)) as im:
        size = fit(im.width, im.height, max_pixels)
        if size == im.size:
            return raw
        fmt = "PNG" if im.format == "PNG" else "JPEG"
        out = im.convert("RGBA" if fmt == "PNG" and ("A" in im.mode or "transparency" in im.info) else "RGB").resize(
            size, Image.LANCZOS)
    buf = io.BytesIO()
    out.save(buf, format=fmt, **({"quality": 95} if fmt == "JPEG" else {}))
    return buf.getvalue()


def load_image(ref: Any, max_pixels: int = MAX_PIXELS):
    if not isinstance(ref, str):
        raise ValueError("images: each image is a data URL or base64 string")
    raw = media_bytes(ref)
    try:
        im = Image.open(io.BytesIO(capped(raw, max_pixels) if max_pixels else raw))
        im.load()
        return im.convert("RGB")
    except Exception as exc:
        raise ValueError(f"images: not a readable image ({type(exc).__name__})") from None


def image_prefix(n: int, tags: bool = True) -> str:
    if n <= 0:
        return ""
    s = IMG_TOKEN * n if (not tags or n == 1) else "".join(f"[Image {k + 1}]\n{IMG_TOKEN}\n" for k in range(n))
    return s if s.endswith("\n") else s + "\n"


def context_text(state: Any) -> str:
    if isinstance(state, str):
        return state.strip() or EMPTY_STATE
    if not state:
        return EMPTY_STATE
    return json.dumps(state, ensure_ascii=False)


@register("cerno_vl")
class CernoVL(Format):
    backbones = ("qwen3_5", "qwen3_5_text")
    max_choice_options = MAX_OPTIONS
    question_types = frozenset({"choice"})
    attention = "blocks"
    # in 16 bits the vision tower is what moves its answers off a float32 run most (its 16-bit products), so it runs
    # in float32, as torchcast-decision-4b's does
    backbone_options = {"float32_vision": True, "share_vision": True}

    def __init__(self, model_dir: str, tokenizer=None):
        self.model_dir = model_dir
        dc = json.loads((Path(model_dir) / "decider_config.json").read_text())
        if dc.get("reader") != READER or dc.get("attention") != "bidir" \
                or dc.get("prompt_format", PROMPT_FORMAT) != PROMPT_FORMAT:
            raise ValueError(f"{model_dir}: decider_config.json is not the {READER} reader this family reads")
        self.tags = bool(dc.get("multi_img_tags", True))
        self.temps = {k: float(dc.get(k, 1.0)) for k in ("temp_bin", "temp_mc", "temp_wide")}
        self.head_file = Path(model_dir) / dc.get("readout_head", "readout.safetensors")
        self.tokenizer = tok = tokenizer or self.processor.tokenizer
        enc = self._enc
        names = [chr(c) for c in range(65, 91)]
        names += [a + b for a in names for b in names]
        single = [(n, t[0]) for n, t in ((n, enc(n)) for n in names) if len(t) == 1][:MAX_OPTIONS]
        self.label_ids = [i for _, i in single]
        if len(set(self.label_ids)) != MAX_OPTIONS:
            raise ValueError(f"{model_dir}: the tokenizer does not have {MAX_OPTIONS} distinct single-token labels")
        self.open = enc("\n(")
        self.tail = enc(BODY_TAIL + CHAT_SUFFIX)
        self.slot = enc(" (")[-1]
        self.pad = tok.convert_tokens_to_ids("<|image_pad|>")

    processor = NextToken.processor

    def for_thread(self):
        twin = super().for_thread()
        twin._processor = None   # an image processor of its own, as its tokenizer
        return twin

    @classmethod
    def detect(cls, model_dir: str, config: Any, decision_config: dict | None) -> bool:
        p = Path(model_dir) / "decider_config.json"
        try:
            dc = json.loads(p.read_text()) if p.is_file() else None
        except ValueError:
            return False
        return isinstance(dc, dict) and dc.get("reader") == READER

    def _enc(self, text: str) -> list[int]:
        return self.tokenizer.encode(text, add_special_tokens=False)

    def load_heads(self, backbone) -> dict[str, Any]:
        from safetensors.torch import load_file

        w = load_file(str(self.head_file), device="cpu")["weight"]
        if w.shape[0] != MAX_OPTIONS:
            raise ValueError(f"{self.head_file}: readout head of {tuple(w.shape)}, expected {MAX_OPTIONS} rows")
        return {"labels": TokenRows(w.to(backbone.device), list(range(MAX_OPTIONS)))}

    def temperature(self, n: int) -> float:
        t = self.temps
        return t["temp_bin"] if n == 2 else t["temp_mc"] if n <= 10 else t["temp_wide"]

    def _question(self, q) -> tuple[str, list[str], list[str]]:
        crit = q.criteria
        if isinstance(crit, dict):
            keys = [str(k) for k in crit]
            opts = [str(v) if (v is not None and str(v).strip()) else str(k) for k, v in crit.items()]
        else:
            keys = opts = [str(x) for x in crit]
        if len(keys) < 2:
            raise ValueError("a choice needs at least two options")
        return str(q.instructions or "").strip(), keys, opts

    def _row(self, text: str, context: str, opts: list[str], n_images: int, counts: list[int]) -> list[int]:
        pre = CHAT_PREFIX + (f"Question: {text}\n\n" if text else "") + image_prefix(n_images, self.tags)
        ids = []
        k = 0
        for t in self._enc(pre) if pre else []:
            if t == self.pad:
                if k == len(counts):
                    raise ValueError("the question holds the image placeholder <|image_pad|>")
                ids.extend([t] * counts[k])
                k += 1
            else:
                ids.append(t)
        ctx = "Context:\n" + context
        head = f"\n\nQuestion: {text}\n\nOptions:"
        if len(opts) <= len(LETTERS):
            body = self._enc(ctx + head + "".join(f"\n({LETTERS[j]}) {o}" for j, o in enumerate(opts)))
        else:
            body = self._enc(ctx + head)
            for j, o in enumerate(opts):
                body += self.open + [self.label_ids[j]] + self._enc(f") {o}")
        ids += body + self.tail
        if ids.count(self.pad) != sum(counts):
            raise ValueError("the state or a question holds the image placeholder <|image_pad|>")
        if ids[-1] != self.slot:
            raise ValueError("the prompt does not end at the readout slot")
        return ids

    def plan(self, request: SystemOneRequest, **_) -> Plan:
        if getattr(request, "videos", None) or getattr(request, "video", None):
            raise ValueError("videos: the Cerno-VL models read images")
        qs = [(qid, *self._question(q)) for qid, q in request.questions.items()]
        refs = list(getattr(request, "images", None) or [])
        pics = [load_image(r) for r in refs]
        counts, enc = [], None
        if pics:
            ip = self.processor.image_processor
            enc = ip(images=pics, return_tensors="pt")
            counts = (enc["image_grid_thw"].prod(-1) // ip.merge_size ** 2).tolist()
        context = context_text(request.state)
        rows = [self._row(text, context, opts, len(pics), counts) for _, text, _, opts in qs]
        for r in rows:
            if len(r) > MAX_PROMPT:
                raise ValueError(f"a prompt of {len(r)} tokens exceeds the declared maximum context length of "
                                 f"{MAX_PROMPT}")
        vision = None
        if pics:
            vision = [{"pixel_values": enc["pixel_values"], "image_grid_thw": enc["image_grid_thw"],
                       "mm_token_type_ids": (torch.tensor(r) == self.pad).long()[None]} for r in rows]
        data = [(qid, keys) for qid, _, keys, _ in qs]
        return Plan([], rows, (READ,), data, vision=vision, attention="blocks")

    def finish(self, request: SystemOneRequest, plan: Plan, outputs, **_):
        answers = {}
        for (qid, keys), out in zip(plan.data, outputs):
            n = len(keys)
            t = self.temperature(n)
            z = [float(x) / t for x in out[0][0][:n]]
            m = max(z)
            w = [math.exp(x - m) for x in z]
            s = sum(w)
            answers[qid] = make_choice(keys, [x / s for x in w])
        usage = Usage(input_tokens=plan.tokens, output_tokens=0)
        return SystemOneResponse(model="", answers=answers, usage=usage), {"format": "cerno_vl",
                                                                          "sequences": len(plan.suffixes)}

# SPDX-License-Identifier: Apache-2.0
