"""T-Decision family (t-tech/T-Decision-1 at 0.8B, 2B, 4B and 9B on Qwen3.5, 27B on Qwen3.8-27B): the release's
src/tdecision_adapter.py, which renders the prompts its SGLang or vLLM server reads.

Every question is one chat prompt, thinking off: a user turn "Decide using the state below. Return only the label of the
best option.", "State:" with the state as JSON (keys sorted, no spaces, a string quoted), "Question:" with the
instructions, "Options:" with one line per option, labelled A to Z, AA, AB, ... up to 256 labels (the New256 set of
new256-profile.json). The full-attention layers read each prompt whole in both directions and the Gated DeltaNet layers
stay causal (config.json's is_causal false), so every question is a sequence of its own (the plan's attention "blocks",
nothing shared). The answer is the softmax over the labels shown of the logits at the prompt's last position.

A noul shows its criteria in the request's order, "true" before "false" when both are given, with "False" and "True"
for those left out, and in the order false, true when there are none; a score's levels are labelled from level 0. A
request's images (data URLs) go first in the user turn of every question, read by the checkpoint's processor. Prompts
hold at most 32,767 tokens, as the release's servers at their 32,768-token context take them.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import torch
import transformers

from flide.api.answers import make_choice, make_noul, make_score
from flide.api.schema import SystemOneRequest, SystemOneResponse, Usage
from flide.formats import register
from flide.formats.base import Format, Plan, Read
from flide.formats.next_token import NextToken, TokenRows
from flide.formats.tokens import Pieces

LABELS = tuple("""
A B C D E F G H I J K L M N O P Q R S T U V W X Y Z AA AB AC AD AE AF AG AH AI AJ AK AL AM AN
AO AP AQ AR AS AT AU AV AW AX AY AZ BA BB BC BD BE BF BG BH BI BJ BK BL BM BN BO BP BR BS BT
BU BV BW BX BY CA CB CC CD CE CF CG CH CI CK CL CM CN CO CP CR CS CT CU CV CW CX CY DA DB DC
DD DE DF DG DH DI DJ DK DL DM DN DO DP DR DS DT DU DV DW DX DY EA EB EC ED EE EF EG EH EI EK
EL EM EN EO EP EQ ER ES ET EU EV EW EX EZ FA FB FC FD FE FF FG FH FI FK FL FM FN FO FP FR FS
FT FU FW FX FY GA GB GC GD GE GF GG GH GI GL GM GN GO GP GR GS GT GU GV GW GX GY HA HB HC HD
HE HF HG HH HI HK HL HM HN HO HP HQ HR HS HT HU HV HW HX HY HZ IA IB IC ID IE IF IG IH II IJ
IK IL IM IN IO IP IQ IR IS IT IU IV IW IX IZ JA JB JC JD JE JI JJ JK JM JO JP JR JS JT JU
""".split())
CONTRACT = "oss-new256-ascii-v1"
HEAD = "labels"
READ = Read(HEAD)
INTRO = "Decide using the state below. Return only the label of the best option.\n"
NOUL_DEFAULT = {"false": "False", "true": "True"}
MAX_PROMPT = 32767
IMAGE_TOKEN, VIDEO_TOKEN = "<|image_pad|>", "<|video_pad|>"


def _json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _options(q) -> tuple[str, dict]:
    """(type, option name to its text as given), as the release's _options takes a question."""
    kind, c = q.type, q.criteria
    if kind == "noul":
        extra = dict(c.model_extra or {}) if c is not None else {}
        if extra:
            raise ValueError("expected criteria for choice, noul or score")
        given = {k: getattr(c, k) for k in ("true", "false") if c is not None and k in c.model_fields_set}
        options = dict(given or NOUL_DEFAULT)
        for name, default in NOUL_DEFAULT.items():
            options.setdefault(name, default)
    elif kind == "choice" and isinstance(c, dict):
        options = dict(c)
    elif kind == "score" and isinstance(c, list):
        options = {str(i): v for i, v in enumerate(c)}
    else:
        raise ValueError("expected criteria for choice, noul or score")
    if not 2 <= len(options) <= len(LABELS) or any(not isinstance(k, str) or not k for k in options):
        raise ValueError("expected 2 to 256 options with nonempty names")
    return kind, options


def _image(ref: Any) -> str:
    """An image as the release takes it: a data:image/...;base64 URL, alone or under image_url."""
    if isinstance(ref, dict):
        ref = ref.get("image_url", ref)
        if isinstance(ref, dict):
            ref = ref.get("url")
    if not isinstance(ref, str) or not ref.startswith("data:image/") or ";base64," not in ref:
        raise ValueError("images must be inline data:image/...;base64 URLs")
    return ref


def _softmax(xs: list[float]) -> list[float]:
    m = max(xs)
    w = [math.exp(x - m) for x in xs]
    s = math.fsum(w)
    return [x / s for x in w]


@register("tdecision")
class TDecision(Format):
    backbones = ("qwen3_5", "qwen3_5_text")
    max_choice_options = len(LABELS)
    max_score_levels = len(LABELS)
    attention = "blocks"

    def __init__(self, model_dir: str, tokenizer=None):
        self.model_dir = model_dir
        d = Path(model_dir)
        profile = json.loads((d / "new256-profile.json").read_text())
        ids = profile.get("token_ids") or []
        if (profile.get("contract_id") != CONTRACT or profile.get("status") != "verified" or len(ids) != len(LABELS)
                or any(type(t) is not int or t < 0 for t in ids) or len(set(ids)) != len(LABELS)):
            raise ValueError(f"{model_dir}: new256-profile.json is not the verified New256 label map")
        self.token_ids = list(ids)
        self.tokenizer = tokenizer or transformers.AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
        self._pieces = Pieces(self.tokenizer)
        probe = self._chat("Choose.")
        base = self._enc(probe)
        got = [self._enc(probe + code) for code in LABELS]
        if any(g[:-1] != base or g[-1] != t for g, t in zip(got, self.token_ids)):
            raise ValueError(f"{model_dir}: a New256 label is not its profile's one token after the reply opens")

    @classmethod
    def detect(cls, model_dir: str, config: Any, decision_config: dict | None) -> bool:
        d = Path(model_dir)
        try:
            profile = json.loads((d / "new256-profile.json").read_text())
            cfg = json.loads((d / "config.json").read_text())
        except (OSError, ValueError):
            return False
        text = cfg.get("text_config") or cfg
        return profile.get("contract_id") == CONTRACT and text.get("is_causal", cfg.get("is_causal", True)) is False

    def _enc(self, text: str) -> list[int]:
        return self.tokenizer.encode(text, add_special_tokens=False)

    def _chat(self, content: Any, images: int = 0) -> str:
        if images:
            parts = [{"type": "image"} for _ in range(images)] + [{"type": "text", "text": content}]
            return self.processor.apply_chat_template([{"role": "user", "content": parts}], tokenize=False,
                                                      add_generation_prompt=True, enable_thinking=False)
        return self.tokenizer.apply_chat_template([{"role": "user", "content": content}], tokenize=False,
                                                  add_generation_prompt=True, enable_thinking=False)

    processor = NextToken.processor

    def for_thread(self):
        twin = super().for_thread()
        twin._processor = None   # an image processor of its own, as its tokenizer
        return twin

    _open = staticmethod(NextToken._open)

    def token_heads(self) -> dict[str, list[int]]:
        return {HEAD: list(self.token_ids)}

    def load_heads(self, backbone) -> dict[str, Any]:
        weight, bias = backbone.output_head()
        return {HEAD: TokenRows(weight, self.token_ids, bias)}

    def plan(self, request: SystemOneRequest, **_) -> Plan:
        if getattr(request, "videos", None) or getattr(request, "video", None):
            raise ValueError("videos: the T-Decision family reads text and images")
        if "state" not in request.model_fields_set:
            raise ValueError("request must contain state")
        refs = getattr(request, "images", None) or []
        if not isinstance(refs, list):
            raise ValueError("images must be a list")
        refs = [_image(r) for r in refs]
        state = _json(request.state)
        texts, data = [], []
        for qid, q in request.questions.items():
            kind, options = _options(q)
            ins = q.instructions or ""
            if not isinstance(ins, str):
                ins = _json(ins)
            shown = [k if v is None or v == "" else v if isinstance(v, str) else _json(v) for k, v in options.items()]
            content = (INTRO + f"State:\n{state}\nQuestion:\n{ins}\nOptions:\n"
                       + "\n".join(f"{code}: {text}" for code, text in zip(LABELS, shown)))
            texts.append(self._chat(content, len(refs)))
            data.append((qid, kind, list(options)))
        head, tails = self._pieces.rows(self.tokenizer, texts)
        rows = [head + t for t in tails]
        vision = None
        if refs:
            rows, vision = self._media(rows, refs)
        longest = max(len(r) for r in rows)
        if longest > MAX_PROMPT:
            raise ValueError(f"prompt is {longest} tokens, limit is {MAX_PROMPT}")
        return Plan([], rows, (READ,), data, vision=vision, attention="blocks")

    def _media(self, rows: list[list[int]], refs: list[str]) -> tuple[list[list[int]], dict]:
        """Every image token repeated once per merged patch; the images sit in the head all prompts share."""
        proc = self.processor
        ip = proc.image_processor
        enc = ip(images=[self._open(r) for r in refs], return_tensors="pt")
        counts = (enc["image_grid_thw"].prod(-1) // ip.merge_size ** 2).tolist()
        pad = proc.image_token_id
        out = []
        for row in rows:
            ids, k = [], 0
            for t in row:
                if t == pad:
                    if k == len(counts):
                        raise ValueError("more image places than images")
                    ids.extend([t] * counts[k])
                    k += 1
                else:
                    ids.append(t)
            if k != len(counts):
                raise ValueError("fewer image places than images")
            out.append(ids)
        m = min(len(r) for r in out) - 1
        for i in range(m):
            if any(r[i] != out[0][i] for r in out):
                m = i
                break
        head = out[0][:m]
        if sum(t == pad for t in head) != sum(counts):
            raise ValueError("the images must come before every question")
        vision = {"pixel_values": enc["pixel_values"], "image_grid_thw": enc["image_grid_thw"],
                  "mm_token_type_ids": (torch.tensor(head) == pad).long()[None]}
        return out, vision

    def finish(self, request: SystemOneRequest, plan: Plan, outputs, **_):
        answers = {}
        for (qid, kind, keys), out in zip(plan.data, outputs):
            row = out[0][0]
            probs = _softmax([float(x) for x in row[: len(keys)]])
            if kind == "noul":
                answers[qid] = make_noul(probs[keys.index("true")])
            elif kind == "choice":
                answers[qid] = make_choice(keys, probs)
            else:
                answers[qid] = make_score(list(request.questions[qid].criteria), probs)
        usage = Usage(input_tokens=plan.tokens, output_tokens=0)
        return SystemOneResponse(model="", answers=answers, usage=usage), {"format": "tdecision",
                                                                          "sequences": len(plan.suffixes)}

# SPDX-License-Identifier: Apache-2.0
