"""Cerno's text reader (apertixai/cerno-2b-v1.0 and cerno-4b-v1.3 on Qwen3.5, decider_config.json reader "cerno-text"):
the release's evals/decision_index/engine_text.py.

Every question is a prompt of its own in the decider layout of the shipped configuration formats/known/apertixai__cerno.json
(the state cut to 32,768 tokens), read whole in both directions in the full-attention layers, the Gated DeltaNet layers
causal. When the state and that one question are estimated at no more than read_twice_tokens (3,500), its state becomes the
state, the question with its options, "Read the same input again before answering:" and the state again. The bands of
layer_loop run twice each pass, as the backbone's midloop. The answer is the softmax of the label logits at "Answer: (" at
the temperature of the question's bucket (temp_bin for a noul and two options, temp_mc for 3 to 10, temp_wide past 10). A
question whose top probability is under perm_tta_thresh (0.8) is read once more with its options in reverse order, and the
two log-probability vectors are averaged. Choice (2 to 255 options) and noul questions, text only."""
from __future__ import annotations

import copy
import json
import math
import re
from pathlib import Path
from typing import Any

from flide.api.answers import make_choice, make_noul
from flide.api.schema import SystemOneRequest, SystemOneResponse, Usage
from flide.formats import register
from flide.formats.base import Format, Plan
from flide.formats.template import KNOWN, READ, Template

from . import SPEC, release_questions

READER = "cerno-text"
AGAIN = "\n\nRead the same input again before answering:\n\n"
MAX_STATE = 32768
MAX_OPTIONS = 255


def _dumps(x: Any) -> str:
    return x if isinstance(x, str) else json.dumps(x, ensure_ascii=False)


def read_twice_single(state: Any, q: dict) -> str:
    """The release's _read_twice_single: the state, that one question with its options, the line asking to read again, the
    state again."""
    st = _dumps(state)
    ins = _dumps(q.get("instructions", ""))
    if q["type"] == "choice":
        c = q.get("criteria") or {}
        opts = "; ".join(f"{k}: {_dumps(v)}" if v not in (None, "") and v != k else str(k) for k, v in c.items())
        line = f"- {ins} Options: {opts}"
    else:
        line = f"- {ins} (yes or no)"
    return f"{st}\n\nQuestions:\n{line}{AGAIN}{st}"


def parse_loop(spec: str) -> dict:
    """decider_config's layer_loop ("a-b,c-d:P", 0-based inclusive bands, P passes) as the backbone's midloop."""
    m = re.fullmatch(r"(\d+-\d+(?:,\d+-\d+)*):(\d+)", str(spec).replace(" ", ""))
    if not m:
        raise ValueError(f"layer_loop {spec!r}: expected 'a-b[,c-d...]:P'")
    return {"blocks": [[int(x) for x in b.split("-")] for b in m.group(1).split(",")], "passes": int(m.group(2))}


@register("cerno_text")
class CernoText(Format):
    backbones = ("qwen3_5", "qwen3_5_text")
    max_choice_options = MAX_OPTIONS
    question_types = frozenset({"noul", "choice"})
    attention = "blocks"

    def __init__(self, model_dir: str, tokenizer=None):
        self.model_dir = model_dir
        dc = json.loads((Path(model_dir) / "decider_config.json").read_text())
        if dc.get("reader") != READER or dc.get("attention") != "bidir" or dc.get("prompt_format", "decider") != "decider" \
                or int(dc.get("unpack_questions", 1)) != 1 or dc.get("readout_head"):
            raise ValueError(f"{model_dir}: decider_config.json is not the {READER} reader this family reads")
        self.read_twice_tokens = int(dc.get("read_twice_tokens", 0))
        self.midloop = parse_loop(dc["layer_loop"]) if dc.get("layer_loop") else None
        if self.midloop and self.midloop["passes"] < 2:
            self.midloop = None
        self.perm = max(1, int(dc.get("perm_tta", 1))) > 1
        self.thresh = float(dc.get("perm_tta_thresh", 0.0))
        if max(1, int(dc.get("perm_tta", 1))) > 2:
            raise ValueError(f"{model_dir}: perm_tta {dc['perm_tta']}; this family reads one order or two")
        self.temps = {k: (None if dc.get(k) is None else float(dc[k])) for k in ("temp_bin", "temp_mc", "temp_wide")}
        self.default_t = float(dc.get("temperature", 1.0))
        spec = json.loads((KNOWN / f"{SPEC}.json").read_text())
        spec.pop("match", None)
        spec.update(attention="bidirectional", temperature=1.0, types=["choice", "noul"], max_options=MAX_OPTIONS,
                    max_prompt_tokens=1 << 30)
        spec["state"] = dict(spec["state"], max_tokens=MAX_STATE)
        flipped = copy.deepcopy(spec)
        flipped["noul"] = ["true", "false"]
        self.t = Template(model_dir, tokenizer=tokenizer, spec=spec)
        self.t_flip = Template(model_dir, tokenizer=self.t.tokenizer, spec=flipped)
        if self.t.row_ids != self.t_flip.row_ids:
            raise ValueError("the two noul orders read different labels")
        self.tokenizer = self.t.tokenizer

    def for_thread(self):
        """A twin whose two templates encode with tokenizers of its own (a tokenizer fails when two threads encode at
        once)."""
        twin = super().for_thread()
        twin.t = self.t.for_thread()
        twin.t_flip = self.t_flip.for_thread()
        twin.t_flip.tokenizer = twin.tokenizer = twin.t.tokenizer
        return twin

    @classmethod
    def detect(cls, model_dir: str, config: Any, decision_config: dict | None) -> bool:
        p = Path(model_dir) / "decider_config.json"
        try:
            dc = json.loads(p.read_text()) if p.is_file() else None
        except ValueError:
            return False
        return isinstance(dc, dict) and dc.get("reader") == READER

    def load_heads(self, backbone) -> dict[str, Any]:
        return self.t.load_heads(backbone)

    def estimate(self, state: Any, qs: dict) -> float:
        """The release's _est_tokens."""
        txt = json.dumps(state, ensure_ascii=False) + json.dumps(qs, ensure_ascii=False)
        if len(txt) < 24000:
            return len(txt) / 3.5
        return len(self.tokenizer(txt, add_special_tokens=False)["input_ids"]) * 1.08

    def temperature(self, kind: str, n: int) -> float:
        """The release's _item_temp."""
        b, mc, wide = self.temps["temp_bin"], self.temps["temp_mc"], self.temps["temp_wide"]
        if kind == "noul" or n == 2:
            t = b
        elif n > 10:
            t = wide if wide is not None else mc
        else:
            t = mc
        return self.default_t if t is None else t

    def _round(self, request: SystemOneRequest, qids: list[str], reverse: bool) -> tuple[list[list[int]], list]:
        """The prompts of these questions in one order: every question's sequence and its (qid, kind, keys, rows), keys
        and rows in the order the prompt shows them."""
        qs = release_questions(request)
        groups: dict[Any, list[str]] = {}
        for qid in qids:
            spec = qs[qid]
            if reverse and spec["type"] == "choice":
                spec = dict(spec, criteria=dict(reversed(list(spec["criteria"].items()))))
            twice = self.read_twice_tokens and self.estimate(request.state, {qid: spec}) <= self.read_twice_tokens
            key = read_twice_single(request.state, spec) if twice else None
            groups.setdefault(key, []).append(qid)
        seqs, data = {}, {}
        t = self.t_flip if reverse else self.t
        for key, ids in groups.items():
            questions = {}
            for qid in ids:
                q = request.questions[qid]
                if reverse and q.type == "choice":
                    q = q.model_copy(update={"criteria": dict(reversed(list(q.criteria.items())))})
                questions[qid] = q
            sub = request.model_copy(update={"questions": questions, **({} if key is None else {"state": key})})
            p = t.plan(sub)
            for s, d in zip(p.suffixes, p.data):
                seqs[d[0]], data[d[0]] = list(p.prefix) + list(s), d
        return [seqs[q] for q in qids], [data[q] for q in qids]

    def plan(self, request: SystemOneRequest, **_) -> Plan:
        if getattr(request, "images", None):
            raise ValueError("images: the Cerno text models read text only")
        for qid, q in request.questions.items():
            if q.type == "choice" and not 2 <= len(q.criteria) <= MAX_OPTIONS:
                raise ValueError(f"question {qid!r}: a choice needs 2 to {MAX_OPTIONS} options")
        qids = list(request.questions)
        seqs, data = self._round(request, qids, False)
        return Plan([], seqs, (READ,), {"round": 1, "rows": data}, attention="blocks")

    def _logprobs(self, out, d) -> list[float]:
        """Log-probabilities at the question's temperature, in the order the prompt showed the options."""
        _, kind, keys, rows = d
        t = self.temperature(kind, len(keys))
        z = [float(out[0][0][r]) / t for r in rows]
        top = max(z)
        lse = top + math.log(sum(math.exp(x - top) for x in z))
        return [x - lse for x in z]

    @staticmethod
    def _canon(lp: list[float], keys: list[str], canon: list[str]) -> list[float]:
        at = {k: x for k, x in zip(keys, lp)}
        return [at[k] for k in canon]

    def follow_up(self, request: SystemOneRequest, plan: Plan, outputs, **_) -> Plan | None:
        d = plan.data
        if d["round"] != 1 or not self.perm:
            return None
        first = {row[0]: (row[2], self._logprobs(out, row)) for row, out in zip(d["rows"], outputs)}
        todo = [qid for qid, (_, lp) in first.items() if math.exp(max(lp)) < self.thresh]
        if not todo:
            return None
        seqs, data = self._round(request, todo, True)
        return Plan([], seqs, (READ,), {"round": 2, "first": first, "rows": data, "first_tokens": plan.tokens},
                    attention="blocks")

    def finish(self, request: SystemOneRequest, plan: Plan, outputs, **_):
        d = plan.data
        if d["round"] == 1:
            per = {row[0]: (row[2], [self._logprobs(out, row)]) for row, out in zip(d["rows"], outputs)}
        else:
            per = {qid: (keys, [lp]) for qid, (keys, lp) in d["first"].items()}
            for row, out in zip(d["rows"], outputs):
                keys = per[row[0]][0]
                per[row[0]][1].append(self._canon(self._logprobs(out, row), row[2], keys))
        answers = {}
        for qid, q in request.questions.items():
            keys, lps = per[qid]
            avg = [sum(lp[i] for lp in lps) / len(lps) for i in range(len(keys))]
            top = max(avg)
            w = [math.exp(x - top) for x in avg]
            s = sum(w) or 1.0
            probs = [x / s for x in w]
            if q.type == "noul":
                answers[qid] = make_noul(probs[keys.index("true")])
            else:
                answers[qid] = make_choice(keys, probs)
        rereads = len(d["rows"]) if d["round"] == 2 else 0
        usage = Usage(input_tokens=d.get("first_tokens", 0) + plan.tokens, output_tokens=0)
        return SystemOneResponse(model="", answers=answers, usage=usage), {"format": "cerno_text",
                                                                          "sequences": len(plan.suffixes),
                                                                          "rereads": rereads}

# SPDX-License-Identifier: Apache-2.0
