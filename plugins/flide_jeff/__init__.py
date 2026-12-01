"""Jeff family (jgeuter/Jeff-1.0 and Jeff-1.1: Qwen-4B on Qwen3.5-4B, Medium on Gemma 4 12B, Large on Gemma 4 31B):
checkpoints whose folder holds jeff_config.json, head.safetensors and serving_rule.json, read as the release's serving
code reads them (github.com/j-geuter/Jeff, release v1.3.0: JeffModel with reasoning off, its default).

Every question is a prompt of its own (prompting.py, typesafe.py, from the release): SemIf's system message, then the
question as a JSON object, the state as its evidence, the instructions as its criterion and the options lettered A to
P as JevBench's adapter builds them, in the model's chat template with thinking off. A prompt past the checkpoint's
max_input_tokens (8,192) keeps the parts of the state that mention the question (longinput.py), as the release does
by default. The decision head reads the final-norm hidden state at the prompt's last token, rounded to bfloat16: one
logit per option, cap(h W0) + A (h - mu) / sigma + b, W0 the letters' rows of the LM head and cap the head's soft
capping (Gemma 4: 30; Qwen: none). The softmax over a question's options then takes the serving rule
(serving_rule.json): a temperature per type, and yes/no answers between 0.2 and 0.8 moved just outside the nearer
edge (`commit` off keeps the calibrated P(yes), as the release's --commit off). A score answers its most
probable level, as the release does.

With "bidirectional": "full" (Jeff 1.1) the full-attention layers read each prompt whole in both directions and the
other layers stay causal, so every question is a sequence of its own (the plan's attention "blocks"). Causal
checkpoints (Jeff 1.0) fork every question from the start their prompts share. A question with more than 16 options
(up to 256) is answered in groups of at most 16, then in a round between the group winners (follow_up): an option's
probability is its group winner's in that round times its own in its group.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

from flide.api.answers import make_choice, make_noul, make_score
from flide.api.schema import SystemOneRequest, SystemOneResponse, Usage
from flide.formats import register
from flide.formats.base import Format, Plan, Read

from . import longinput, prompting, typesafe

HEAD = "jeff"
READ = Read(HEAD)


def split_groups(n: int, size: int) -> list[list[int]]:
    """Indices 0..n-1 in consecutive groups of at most `size`, as equal in size as possible (the release's
    jeff.model.split_groups: 17 -> 9 + 8)."""
    count = -(-n // size)
    bounds = [round(i * n / count) for i in range(count + 1)]
    return [list(range(bounds[i], bounds[i + 1])) for i in range(count)]


def _softmax(logits) -> list[float]:
    m = max(logits)
    w = [math.exp(x - m) for x in logits]
    s = sum(w)
    return [x / s for x in w]


def _common(seqs: list[list[int]]) -> int:
    """Tokens every sequence starts with, leaving at least one token in each."""
    m = min(len(s) for s in seqs) - 1
    for i in range(m):
        if any(s[i] != seqs[0][i] for s in seqs):
            return i
    return max(m, 0)


class _Head:
    """The decision head on the backbone's device, float32: logits [rows, 16] from final-norm hidden rows."""

    def __init__(self, tensors: dict, softcap: float | None, device):
        import torch

        t = {k: v.to(device=device, dtype=torch.float32) for k, v in tensors.items() if not k.startswith("abstain_net.")}
        self.w0, self.a, self.b, self.mu, self.sigma = (t["base_rows"], t["delta.weight"], t["delta.bias"], t["mu"],
                                                        t["sigma"])
        self.softcap = float(softcap) if softcap else None

    def __call__(self, h):
        import torch

        h = h.to(torch.bfloat16).float()   # bfloat16 h, as the release evaluates (jeff.model.Decider.first)
        z = h @ self.w0.T
        if self.softcap is not None:
            z = self.softcap * torch.tanh(z / self.softcap)
        return z + (h - self.mu) / self.sigma @ self.a.T + self.b


@register("jeff")
class Jeff(Format):
    backbones = ()
    max_choice_options = prompting.MAX_WIDE
    max_score_levels = prompting.MAX_WIDE

    def __init__(self, model_dir: str, tokenizer=None, long_input: str = "filter", commit="on"):
        import transformers

        d = Path(model_dir)
        self.model_dir = model_dir
        self.config = json.loads((d / "jeff_config.json").read_text())
        self.head_config = json.loads((d / "head_config.json").read_text())
        self.rule = json.loads((d / "serving_rule.json").read_text())
        if str(commit).lower() in ("off", "false", "0", "no"):   # the release's --commit off: the calibrated P(yes) as it is
            self.rule = {k: v for k, v in self.rule.items() if k != "noul_edge"}
        hc = self.head_config
        if (hc.get("kind") != "residual" or hc.get("extra_dim") or hc.get("extra_layers")
                or hc.get("k_slots") != prompting.MAX_OPTIONS):
            raise ValueError(f"{model_dir}: a decision head this family does not read: {hc}")
        if self.config.get("prompt_version", prompting.PROMPT_VERSION) != prompting.PROMPT_VERSION:
            raise ValueError(f"{model_dir}: prompt {self.config.get('prompt_version')!r}, this family renders "
                             f"{prompting.PROMPT_VERSION!r}")
        bidir = self.config.get("bidirectional")
        if bidir not in (None, "full"):
            raise ValueError(f"{model_dir}: bidirectional {bidir!r}, this family reads causal or 'full'")
        self.attention = "blocks" if bidir == "full" else "causal"
        if long_input not in ("filter", "refuse"):
            raise ValueError("long_input is 'filter' or 'refuse'")
        self.long_input = long_input
        self.max_tokens = int(self.config.get("max_input_tokens", 8192))
        self.tokenizer = tokenizer or transformers.AutoTokenizer.from_pretrained(model_dir, local_files_only=True)

    @classmethod
    def detect(cls, model_dir: str, config: Any, decision_config: dict | None) -> bool:
        d = Path(model_dir)
        return all((d / f).is_file() for f in ("jeff_config.json", "head_config.json", "head.safetensors",
                                               "serving_rule.json"))

    def load_heads(self, backbone) -> dict[str, Any]:
        from safetensors.torch import load_file

        tensors = load_file(str(Path(self.model_dir) / "head.safetensors"))
        return {HEAD: _Head(tensors, self.head_config.get("softcap"), backbone.device)}

    def _ids(self, row: dict) -> list[int]:
        """A row's prompt tokens as the release reads it (jeff.model.Decider.prepare)."""
        row = longinput.plain_state(row)
        try:
            return prompting.encode_prompt(self.tokenizer, row, self.max_tokens)
        except ValueError as error:
            if self.long_input != "filter" or "exceed limit" not in str(error):
                raise
            row, _ = longinput.shorten(self.tokenizer, row, self.max_tokens, prompting.render_prompt)
            return prompting.encode_prompt(self.tokenizer, row, self.max_tokens)

    def _plan(self, seqs: list[list[int]], data: dict) -> Plan:
        if self.attention == "blocks":   # every prompt read whole, both ways: sequences of their own
            return Plan([], seqs, (READ,), data, attention="blocks")
        m = _common(seqs)
        return Plan(seqs[0][:m], [s[m:] for s in seqs], (READ,), data)

    def plan(self, request: SystemOneRequest, **_) -> Plan:
        if getattr(request, "images", None) or getattr(request, "media", None):
            raise ValueError("images: the jeff family reads text only")
        questions, seqs = [], []
        for qid, q in request.questions.items():
            raw = q.model_dump(exclude_unset=True)   # the question as it came, so absent criteria stay absent
            if "instructions" not in raw:   # the release reads question["instructions"] and refuses a question without
                raise ValueError(f"question {qid!r} has no instructions")
            row = typesafe.question_row(request.state, raw, qid)
            ids = [o["id"] for o in row["options"]]
            if len(ids) > prompting.MAX_OPTIONS:   # groups, then a round between their winners (decide_wide)
                row = longinput.plain_state(row)
                prompting.validate_row(row, prompting.MAX_WIDE)
                groups = split_groups(len(ids), prompting.MAX_OPTIONS)
            else:
                groups = [list(range(len(ids)))]
            first = len(seqs)
            for g in groups:
                seqs.append(self._ids({**row, "options": [row["options"][i] for i in g]}))
            questions.append({"qid": qid, "type": q.type, "ids": ids, "row": row, "groups": groups,
                              "seqs": list(range(first, len(seqs)))})
        return self._plan(seqs, {"round": 1, "questions": questions})

    @staticmethod
    def _probs(out, k: int) -> list[float]:
        logits = out[0][0]
        logits = logits.tolist() if hasattr(logits, "tolist") else logits
        return _softmax(logits[:k])

    def follow_up(self, request: SystemOneRequest, plan: Plan, outputs, **_) -> Plan | None:
        d = plan.data
        if d["round"] != 1:
            return None
        inner, todo, seqs = {}, [], []
        for i, q in enumerate(d["questions"]):
            if len(q["groups"]) == 1:
                continue
            groups = [self._probs(outputs[s], len(g)) for s, g in zip(q["seqs"], q["groups"])]
            winners = [g[max(range(len(g)), key=p.__getitem__)] for g, p in zip(q["groups"], groups)]
            inner[i] = groups
            todo.append((i, winners))
            seqs.append(self._ids({**q["row"], "options": [q["row"]["options"][j] for j in winners]}))
        if not seqs:
            return None
        return self._plan(seqs, {**d, "round": 2, "first": outputs, "inner": inner, "todo": todo,
                                 "first_tokens": plan.tokens})

    def _answer(self, request: SystemOneRequest, q: dict, probs: list[float]):
        """The served answer (jeff.model.served_answer: TypeSafe's answer, then the serving rule) as Flide's."""
        a = typesafe.answer(q["type"], q["ids"], probs)
        if q["type"] == "noul":
            p = typesafe.apply_rule("noul", {"yes": a["noul"], "no": 1 - a["noul"]}, self.rule)["yes"]
            return make_noul(p)
        served = typesafe.apply_rule(q["type"], a["probabilities"], self.rule)
        p = [served[i] for i in q["ids"]]
        if q["type"] == "choice":
            return make_choice(q["ids"], p)
        out = make_score(list(request.questions[q["qid"]].criteria), p)
        return out.model_copy(update={"score": float(max(range(len(p)), key=p.__getitem__))})

    def finish(self, request: SystemOneRequest, plan: Plan, outputs, **_):
        d = plan.data
        first = outputs if d["round"] == 1 else d["first"]
        final = {} if d["round"] == 1 else {i: self._probs(outputs[k], len(w)) for k, (i, w) in enumerate(d["todo"])}
        answers = {}
        for i, q in enumerate(d["questions"]):
            if len(q["groups"]) == 1:
                probs = self._probs(first[q["seqs"][0]], len(q["ids"]))
            else:
                probs = [0.0] * len(q["ids"])
                for gi, (g, inner) in enumerate(zip(q["groups"], d["inner"][i])):
                    for j, k in enumerate(g):
                        probs[k] = final[i][gi] * inner[j]
            answers[q["qid"]] = self._answer(request, q, probs)
        usage = Usage(input_tokens=d.get("first_tokens", 0) + plan.tokens, output_tokens=len(d["questions"]))
        return SystemOneResponse(model="", answers=answers, usage=usage), {"format": "jeff", "rounds": d["round"],
                                                                          "prefix_tokens": len(plan.prefix),
                                                                          "sequences": len(plan.suffixes)}

# SPDX-License-Identifier: Apache-2.0
