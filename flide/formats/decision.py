"""decision: a checkpoint that ships transformers' decision config, read the way transformers reads it.

The config is decision.json beside the weights, and its prompt decision_template.jinja (without one, transformers'
prompt for any chat model). transformers renders every question (transformers 5.23 or later: its `prepare_inputs`),
so the tokens are its tokens; a question is read at the token before each `<|mark|>` of its prompt, or at the
prompt's end without one, through the output head's rows of its type's labels, which are divided by the type's
temperature before the softmax; the answers take the same formulas (answers.py). Prompts that open the same way
share that start, as every family's do.

A checkpoint with a decision head of its own (head.safetensors or readout.safetensors: JEV, vLLM's decision models)
belongs to that family's plugin, not here, and so does one that reads its prompts both ways (config.json's is_causal
false), which this family's causal reading would answer wrongly; one whose config names a LoRA subfolder, and requests
with images, are refused, until they are needed."""
from __future__ import annotations

import json
import string
from pathlib import Path
from typing import Any

import transformers

from .checkpoint import load_tokenizer
from .answers import make_choice, make_noul, make_score, softmax
from .base import Format, Plan, Read
from .registry import register
from .schema import SystemOneRequest, SystemOneResponse, Usage
from .next_token import TokenRows

HEADS = ("head.safetensors", "readout.safetensors")
DEFAULT_LABELS = {"noul": ["Yes", "No"], "choice": list(string.ascii_uppercase), "score": list(string.ascii_uppercase)}


def _api():
    try:
        from transformers.decision import DecisionConfig, label_token_ids, prepare_inputs
    except ImportError:
        raise ValueError("decision.json: transformers 5.23 or later reads it: pip install -U transformers") from None
    return DecisionConfig, label_token_ids, prepare_inputs


@register("decision")
class Decision(Format):
    backbones = ()

    @classmethod
    def detect(cls, model_dir: str, config: Any, decision_config: dict | None) -> bool:
        d = Path(model_dir)
        if not (d / "decision.json").is_file() or any((d / f).is_file() for f in HEADS):
            return False
        try:
            cfg = json.loads((d / "config.json").read_text())
        except (OSError, ValueError):
            return True
        text = cfg.get("text_config") if isinstance(cfg.get("text_config"), dict) else cfg
        return text.get("is_causal", cfg.get("is_causal", True)) is not False

    def __init__(self, model_dir: str, tokenizer=None, max_request_tokens: int = 65536):
        DecisionConfig, label_token_ids, _ = _api()
        self.model_dir = model_dir
        self.config = DecisionConfig.from_pretrained(model_dir)
        if self.config.adapter:
            raise ValueError(f"decision.json names a LoRA subfolder ({self.config.adapter!r}), which this family does "
                             "not load yet")
        self.tokenizer = tokenizer or load_tokenizer(model_dir)
        self.max_request_tokens = max_request_tokens
        self.labels = {k: list(self.config.labels.get(k) or v) for k, v in DEFAULT_LABELS.items()}
        ids = {k: label_token_ids(self.tokenizer, tuple(v)) for k, v in self.labels.items()}
        self.row_ids = sorted({i for v in ids.values() for i in v})
        row_of = {t: r for r, t in enumerate(self.row_ids)}
        self.rows = {k: [row_of[t] for t in v] for k, v in ids.items()}
        self.max_choice_options = len(self.labels["choice"])
        self.max_score_levels = len(self.labels["score"])

    def load_heads(self, backbone) -> dict[str, Any]:
        weight, bias = backbone.output_head()
        return {"labels": TokenRows(weight, self.row_ids, bias, softcap=getattr(backbone, "logit_softcap", None))}

    @staticmethod
    def _request(request: SystemOneRequest) -> dict:
        """The request as transformers' decision API takes it (questions with their type, instructions, criteria)."""
        qs = {}
        for name, q in request.questions.items():
            c = q.criteria
            if q.type == "noul" and c is not None:
                c = {k: v for k, v in (("true", c.true), ("false", c.false)) if v is not None} or None
            qs[name] = {"type": q.type, "instructions": q.instructions, **({"criteria": c} if c is not None else {})}
        return {"state": request.state, "questions": qs}

    def plan(self, request: SystemOneRequest, **_) -> Plan:
        if getattr(request, "images", None):
            raise ValueError("images: this family reads text only so far")
        _, _, prepare_inputs = _api()
        prompts = prepare_inputs(self.config, self._request(request), self.tokenizer)
        suffixes, reads, data = [], [], []
        for inputs, group in prompts:
            ids = inputs["input_ids"][0].tolist()
            marks = [int(m) for m in inputs["marks"]]
            if len(marks) != len(group):
                raise ValueError(f"the prompt reads {len(marks)} positions for {len(group)} questions")
            suffixes.append(ids)
            reads.append((Read("labels", positions=tuple(m - 1 - len(ids) for m in marks)),))
            data.append([(q.name, q.type, list(q.options)) for q in group])
        longest = max(len(s) for s in suffixes)
        if longest > self.max_request_tokens:
            raise ValueError(f"a prompt is {longest} tokens, limit is {self.max_request_tokens}")
        return Plan([], suffixes, reads, data)

    def finish(self, request: SystemOneRequest, plan: Plan, outputs, **_):
        answers = {}
        for group, out in zip(plan.data, outputs):
            for (name, kind, options), row in zip(group, out[0]):
                t = float(self.config.temperature.get(kind, 1.0))
                probs = softmax([row[r] / t for r in self.rows[kind][: len(options)]])
                if kind == "noul":
                    answers[name] = make_noul(probs[options.index("true")])
                elif kind == "choice":
                    answers[name] = make_choice(options, probs)
                else:
                    answers[name] = make_score(list(request.questions[name].criteria), probs)
        usage = Usage(input_tokens=plan.tokens, output_tokens=len(answers))
        return SystemOneResponse(model="", answers=answers, usage=usage), {"format": "decision",
                                                                          "prompts": len(plan.suffixes)}

# SPDX-License-Identifier: Apache-2.0
