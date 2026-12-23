"""Vela 3 (vllm-sr/vela3-flash, vela3-mini and vela3-lite): d3-flash, d3-mini or d3-lite with LoRA adapters its release
switches on by question, and heads that read spans. The repository holds the adapters, the heads and their rules
(vela3_config.json); the base comes at the revision it pins (`run_dir`), and its plain questions are answered as the jdi
family answers it, every adapter off.

- A question under one of the router's names (attack, domain, intent, ...; `hazard:` and a name on vela3-lite) runs with a
  decision adapter, and on vela3-mini so does any that sets "decision_adapter": true, unless the request has images.
- A question of type "span" finds every stretch of a text that one of its labels names. It is d3's prompt with the question
  and a line per label, read both ways in one pass; its head scores every word, from the state at its first token, against
  every label, from the mean state over its line. The release's rules pick the adapter and the threshold: entity questions
  ("Which spans are named entities of these types?", asked when the question gives no instructions) run on the entity
  adapter, relation questions on theirs, and evidence, unsupported claims, personal data and toxic labels on the span
  adapter; an answer checked against images has one of its own. A text over 2,048 tokens is read in windows, which count
  towards the most a request may hold (`max_request_tokens`).

The questions of a request run in one round, a part of its plan per adapter. A label is read as the request gives it: its
name, and what `criteria` says it means. So reads vela3-lite's release; the other two have the model write a definition for
every label of an entity question that comes without one, a generation, unless the request turns it off.
"""
from __future__ import annotations

import dataclasses
import json
import re
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np
import torch
from flide_jdi import JDI
from safetensors import safe_open

from flide import lora, settings
from flide.formats import register
from flide.formats.answers import _round
from flide.formats.base import Format, Plan, Read
from flide.formats.checkpoint import resolve_model
from flide.formats.next_token import Hidden
from flide.formats.schema import FoundSpan, SpanAnswer, SpanQuestion, SystemOneRequest, SystemOneResponse, Usage

from . import spans

CONFIG, FORMAT = "vela3_config.json", "vela3/3"
BASES = {"vllm-sr/d3-flash", "vllm-sr/d3-mini", "vllm-sr/d3-lite"}   # what the jdi family reads; d3-turbo's layout is another
STATES = "states"
SPAN, ENTITY, RELATION, IMAGE = "span", "ner", "relation", "image_halu"   # the adapters span questions run with
ROUTER, ASKED_FOR = "decision", "decision_optin"   # the router's questions, and any question that asks for it
# instructions that ask for a relation, for an answer or its evidence, for entities (the release's _span_route)
_RELATION = re.compile(r"\bspans? (?:are|is) the .+ (?:of|for)\b|\brelat(?:ed|ion|ions|es|ing)?\b|\b(?:head|tail)\b"
                       r"|\bstands? in\b|\bwith respect to\b|\bcounterpart\b|\bsuch that\b|\brole of\b")
_ANSWER = re.compile(r"\b(?:answers?|evidence|support(?:s|ing|ed)?|cite[sd]?|citations?)\b")
_ENTITIES = re.compile(r"\b(?:entit(?:y|ies)|types?|categor(?:y|ies)|named)\b")


class Asked(NamedTuple):
    """A span question as its prompt puts it: the question with the instructions it is asked with, its labels with what
    each means, and the label set of the release's it falls in."""

    question: SpanQuestion
    labels: dict[str, str]
    known: str | None


class Window(NamedTuple):
    """One pass over a text or a part of it: the part's first character, its words' characters and each label's tokens."""

    start: int
    words: np.ndarray
    lines: list[int]


class Reading(NamedTuple):
    """What the answer to a span question is made from: `sentences`, for one answered in whole sentences, how the release
    joins them; its windows, one a branch of the plan."""

    name: str
    labels: list[str]
    target: str | None
    text: str
    threshold: float
    sentences: dict | None
    windows: list[Window]


@register("vela3")
class Vela3(JDI):
    question_types = Format.question_types | {"span"}
    inputs = frozenset({"images"})   # what the release's system_one takes beside the state and the questions
    on_device = read_rows = True
    # the residual stream in float32: words and decisions both lie nearer a float32 reference than the release's, whose
    # stream is in 16 bits, and with a 16-bit one they lie no nearer
    backbone_options = {"float32_residual": True}

    def __init__(self, model_dir: str, tokenizer=None, max_request_tokens: int = 65536):
        super().__init__(model_dir, tokenizer=tokenizer)
        self.max_request_tokens = max_request_tokens
        self.vela = v = json.loads((Path(model_dir) / CONFIG).read_text())
        self.rules = s = v["span"]
        odd = [k for k, bad in {"router_gate": v.get("router_gate", "id") != "id",
                                "decision_opt_in": v.get("decision_opt_in") and ASKED_FOR not in v["adapters"],
                                "span.evidence.decode": s["evidence"]["decode"]["name"] != "sent",
                                "span.ner.names_only_route": s["ner"].get("names_only_route") != ENTITY}.items() if bad]
        if odd:
            raise ValueError(f"{model_dir}: this family does not read {CONFIG} with this {', '.join(odd)}")
        self.heads = {SPAN: s["head_file"], **{a: s[a]["head_file"] for a in (ENTITY, RELATION, IMAGE)}}

    @classmethod
    def detect(cls, model_dir: str, config: Any, decision_config: dict | None) -> bool:
        f = Path(model_dir) / CONFIG
        if not f.is_file():
            return False
        v = json.loads(f.read_text())
        return v.get("format") == FORMAT and v["base"]["repo_id"] in BASES

    @classmethod
    def run_dir(cls, model_dir: str) -> str:
        """The base at the pinned revision with this repository's files beside its own, linked once."""
        src = Path(model_dir).resolve()
        if (src / "decision_config.json").is_file():   # laid out so already
            return model_dir
        base = json.loads((src / CONFIG).read_text())["base"]
        root = Path(resolve_model(base["repo_id"], base["revision"])).resolve()
        files = {f.name: f for d in (src, root) for f in d.iterdir() if not f.name.startswith(".")}
        return str(settings.linked("vela3", files=files))

    def adapters(self, device) -> dict[str, lora.Adapter]:
        """The repository's adapters, each a file of `<module>.A` and `<module>.B`."""
        out = {}
        for name, spec in self.vela["adapters"].items():
            pairs: dict[str, dict] = {}
            with safe_open(str(Path(self.model_dir) / spec["file"]), framework="pt", device=str(device)) as f:
                for key in f.keys():
                    module, _, side = key.rpartition(".")
                    pairs.setdefault(f"{module}.weight", {})[side] = f.get_tensor(key)
            if len(pairs) != spec["modules"] or any(set(p) != {"A", "B"} or len(p["A"]) != spec["r"] for p in pairs.values()):
                raise ValueError(f"{self.model_dir}: {spec['file']} does not hold the adapter {name} of {CONFIG}")
            out[name] = lora.Adapter.of({k: (p["A"], p["B"]) for k, p in pairs.items()}, spec["alpha"] / spec["r"])
        return out

    def load_heads(self, backbone) -> dict[str, Any]:
        self.readers = {a: spans.Head(str(Path(self.model_dir) / f), backbone.device) for a, f in self.heads.items()}
        return {**super().load_heads(backbone), STATES: Hidden()}

    # ------------------------------------------------------------------ which adapter, asked how

    def _route(self, name: str, q, images: bool) -> tuple[str | None, Any]:
        """The adapter a question runs with (None: none) and what it is asked: itself, or for a span question an Asked."""
        if isinstance(q, SpanQuestion):
            return self._span(name, q, images)
        return None if images else self._decision(name, q), q

    def _decision(self, name: str, q) -> str | None:
        """The adapter a decision on text runs with, by the release's rules. A router question runs with its own when it has
        one, else with the router's; another question with the one for the prefix of its name (`hazard:`), else with none.
        One that asks for an adapter gets the one made for that, except where the router's answers."""
        v, router = self.vela, name in self.vela["router_question_ids"]
        tasks = v.get("decision_task_adapters", {})
        own = tasks.get(name) if router else next((a for p, a in tasks.items() if p.endswith(":") and name.startswith(p)), None)
        if v.get("decision_opt_in") and getattr(q, "decision_adapter", None) is True and (own or not router):
            return ASKED_FOR
        return own or (ROUTER if router else None)

    def _span(self, name: str, q: SpanQuestion, images: bool) -> tuple[str, Asked]:
        s, given = self.rules, getattr(q, "definitions", None) or {}
        if q.instructions is not None and not isinstance(q.instructions, str):
            raise ValueError(f"question {name!r}: a span question's instructions are a string")
        if not isinstance(given, dict):
            raise ValueError(f"question {name!r}: definitions {given!r}: the model writes none here; say what a label means "
                             "in criteria, {label: meaning}")
        labels = q.criteria if isinstance(q.criteria, dict) else dict.fromkeys(q.criteria)
        labels = {n: "" if d is None else str(d) for n, d in labels.items()}
        lower = {n.strip().lower() for n in labels}
        known = next((k for k, own in s["router_label_sets"].items() if set(labels) <= set(own)), None)
        if known is None and lower <= {x.lower() for x in s["evidence"]["labels"]}:
            known = "evidence"
        ask = " ".join((q.instructions or "").split()).lower()
        if images and known == "halu":
            adapter = IMAGE
        elif known is not None or lower & {"answer", "answers"}:
            adapter = SPAN
        elif _RELATION.search(ask):
            adapter = RELATION
        else:
            adapter = ENTITY if not ask or _ENTITIES.search(ask) and not _ANSWER.search(ask) else SPAN
        ask = q.instructions
        schema = s["image_halu"] if adapter == IMAGE else s["schemas"].get(known)
        if schema is not None:   # what the request leaves out, as the adapter was trained to be asked
            labels = {n: d or schema["labels"].get(n, "") for n, d in labels.items()}
            ask = ask or schema["question"]
        labels = {n: str(given.get(n) or d) for n, d in labels.items()}
        return adapter, Asked(q.model_copy(update={"instructions": ask or s["default_question"]}), labels, known)

    def _threshold(self, adapter: str, q: Asked, tokens: int) -> float:
        """The probability a word needs unless the request says (the release's, picked on its dev sets), for a text of
        `tokens` tokens."""
        s, told = self.rules, any(q.labels.values())
        if adapter == ENTITY:
            return s["ner"]["threshold" if told else "threshold_names_only"]
        if adapter == IMAGE:
            return s["image_halu"]["threshold"]
        if adapter == RELATION:
            return s["relation"]["threshold_dev_pair" if len(q.labels) == 1 else "threshold_dev_multi"]
        if q.known == "pii":
            return next(b["threshold"] for b in s["pii_buckets"] if tokens <= b["max_tokens"])
        if q.known == "evidence":
            return s["evidence"]["threshold"]
        if q.known is None and not told:
            return s["threshold_names_only"]
        return s["thresholds_by_set"].get(q.known, s["threshold"])

    # ------------------------------------------------------------------ plan

    def plan(self, request: SystemOneRequest, **options) -> Plan:
        """A plan with a part for each adapter the questions need; its `data`: per part the adapter, what `finish` needs of
        its questions (Readings, or the template's own bookkeeping) and its branches."""
        refs = getattr(request, "images", None) or []
        groups: dict[str | None, dict] = {}
        for name, q in request.questions.items():
            adapter, asked = self._route(name, q, bool(refs))
            groups.setdefault(adapter, {})[name] = asked
        plans, images = [], None
        for adapter, asked in groups.items():
            if adapter in self.heads:
                images = [self._open(r) for r in refs] if images is None else images
                plan = self._span_plan(adapter, request.state, asked, images)
            else:
                plan = super().plan(request.model_copy(update={"questions": asked}), **options)
            plan.adapter = adapter
            plans.append(plan)
        first, *also = plans
        plan = dataclasses.replace(first, data=[(p.adapter, p.data, len(p.suffixes)) for p in plans], also=also)
        if plan.tokens > self.max_request_tokens:
            raise ValueError(f"request is {plan.tokens} tokens, limit is {self.max_request_tokens}")
        return plan

    def _span_plan(self, adapter: str, state: Any, asked: dict[str, Asked], images: list) -> Plan:
        """Span questions under one adapter: a sequence of its own per question, or per window of a long text."""
        parts = {"user": state} if isinstance(state, str) else state
        if not isinstance(parts, dict) or not parts or not all(isinstance(t, str) for t in parts.values()):
            raise ValueError("a span question reads a state that is text, or an object of texts, {name: text}")
        rows, reads, data, head, vision = [], [], [], None, None
        for name, q in asked.items():
            target = q.question.target or ("answer" if "answer" in parts else list(parts)[-1])
            if target not in parts:
                raise ValueError(f"question {name!r}: target {target!r} is not a text of the state")
            text, windows = parts[target], []
            tokens, cuts = self._cuts(text)
            if images and len(cuts) > 1:
                raise ValueError(f"question {name!r}: with images a text of up to {spans.WHOLE} tokens is read, this one is "
                                 f"{tokens}")
            for a, b in cuts:
                prompt, start, lines = self._prompt({**parts, target: text[a:b]}, target, q, len(images))
                enc = self.tokenizer(prompt, add_special_tokens=False, return_offsets_mapping=True)
                row, chars = enc["input_ids"], np.array(enc["offset_mapping"], np.int64).reshape(-1, 2)
                words, first = spans.words(text[a:b], chars - start)
                at = [np.flatnonzero((chars[:, 0] < z) & (chars[:, 1] > y)) for y, z in lines]
                at = [np.arange(x[0], x[-1] + 1) for x in at]
                reads.append((Read(STATES, positions=tuple((np.concatenate([first, *at]) - len(row)).tolist())),))
                windows.append(Window(a, words, [len(x) for x in at]))
                if images:   # every sequence starts with the pictures: their placeholders grow once
                    pad = self.processor.image_token_id
                    if row.count(pad) != len(images):
                        raise ValueError(f"question {name!r}: the request holds a literal image placeholder token")
                    cut = len(row) - row[::-1].index(pad)
                    if head is None:
                        head, vision = self._vision(row[:cut], images, prompt, row[cut:])
                    row = head + row[cut:]
                if len(row) > self.max_prompt_tokens:
                    raise ValueError(f"question {name!r}: its prompt is {len(row)} tokens, limit is {self.max_prompt_tokens}")
                rows.append(row)
            threshold = q.question.threshold
            threshold = self._threshold(adapter, q, tokens) if threshold is None else threshold
            data.append(Reading(name, list(q.labels), None if isinstance(state, str) else target, text, float(threshold),
                                self.rules["evidence"]["decode"] if q.known == "evidence" else None, windows))
        return Plan([], rows, reads, data, vision=vision, attention="blocks")

    def _cuts(self, text: str) -> tuple[int, list[tuple[int, int]]]:
        """A text's tokens (at most, for a short one) and the characters of each window it is read in."""
        size = len(text.encode())   # no more tokens than bytes
        if size <= min(spans.WHOLE, *(b["max_tokens"] for b in self.rules["pii_buckets"])):
            return size, [(0, len(text))]
        enc = self.tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
        chars = np.array(enc["offset_mapping"], np.int64).reshape(-1, 2)
        if len(chars) <= spans.WHOLE:
            return len(chars), [(0, len(text))]
        _, first = spans.words(text, chars)
        return len(chars), [(int(chars[a, 0]), int(chars[b - 1, 1])) for a, b in spans.windows(first, len(chars))]

    def _prompt(self, parts: dict[str, str], target: str, q: Asked, images: int) -> tuple[str, int, list[tuple[int, int]]]:
        """A span question's prompt, d3's own for a choice between its labels, with `images` pictures ahead of its text; where
        the target's text starts in it and the characters of each label's line, by marks the template carries along: one
        ahead of the text, one ahead of each label's code, one behind its meaning (its name, when it has none)."""
        at, told = self.boundary, dict(parts)
        if told[target]:   # an empty text is not in the prompt: the template says so in words
            told[target] = at + told[target]
        state = told[target] if len(told) == 1 else "\n\n".join(f"{role}:\n{t}" for role, t in told.items())
        pieces = self._render(state, "choice", q.question, [n if d else n + at for n, d in q.labels.items()],
                              [d + at if d else None for d in q.labels.values()],
                              [at + code for code in self._labels("choice", len(q.labels))], images=images).split(at)
        marks = np.cumsum([len(x) for x in pieces[:-1]]).tolist()
        start = marks.pop(0) if told[target] else 0
        return "".join(pieces), start, list(zip(marks[::2], marks[1::2]))

    # ------------------------------------------------------------------ answers

    def finish(self, request: SystemOneRequest, plan: Plan, outputs, **options):
        answers, readings, scores, at = {}, [], [], 0
        for adapter, asked, n in plan.data:
            outs, at = outputs[at: at + n], at + n
            if adapter in self.heads:
                windows = [w for r in asked for w in r.windows]
                readings += asked
                scores += [self._scores(self.readers[adapter], w, states) for w, (states,) in zip(windows, outs)]
            else:
                answers.update(super().finish(request, dataclasses.replace(plan, data=asked), outs, **options)[0].answers)
        if scores:
            flat = torch.cat([z.flatten() for z in scores]).cpu().numpy().astype(np.float64)   # one wait for the card
            logits = iter(np.split(flat, np.cumsum([z.numel() for z in scores])[:-1]))
            answers.update({r.name: self._found(r, [next(logits).reshape(len(w.words), len(w.lines)) for w in r.windows])
                            for r in readings})
        usage = Usage(input_tokens=plan.tokens, output_tokens=len(answers))
        return SystemOneResponse(model="", answers={n: answers[n] for n in request.questions}, usage=usage), {
            "format": self.name, "tokens": plan.tokens}

    @staticmethod
    def _scores(head: spans.Head, w: Window, states: torch.Tensor) -> torch.Tensor:
        """A window's logits [words, labels], on the device, from its states: a row a word, then every label's tokens."""
        n = len(w.words)
        if not n:
            return torch.zeros((0, len(w.lines)), device=states.device)
        return head(states[:n], torch.stack([x.mean(0) for x in states[n:].split(w.lines)]))

    @staticmethod
    def _whole(r: Reading, logits: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
        """A question's words and their logits from its windows', a word that several windows read taking their mean."""
        words, z = np.concatenate([w.words + w.start for w in r.windows]), np.concatenate(logits)
        if len(r.windows) > 1:
            words, at = np.unique(words, axis=0, return_inverse=True)
            total = np.zeros((len(words), z.shape[1]))
            np.add.at(total, at.reshape(-1), z)
            z = total / np.bincount(at.reshape(-1))[:, None]
        return words, z

    def _found(self, r: Reading, logits: list[np.ndarray]) -> SpanAnswer:
        """A question's spans."""
        words, z = self._whole(r, logits)
        p, found = 1 / (1 + np.exp(-z)), []
        if len(words) and r.sentences:
            found = spans.sentences(p, words, r.text, r.threshold, r.sentences.get("gap", 0), r.sentences.get("min_chars", 0))
        elif len(words) and p.max() > r.threshold:
            found = spans.join(p, words, r.text, r.threshold)
        out = []
        for k, s, e in found:
            over = (words[:, 0] < e) & (words[:, 1] > s)
            out.append(FoundSpan(label=r.labels[k], text=r.text[s:e], start=s, end=e, score=_round(p[over, k].mean())))
        return SpanAnswer(spans=out, target=r.target, threshold=r.threshold)

# SPDX-License-Identifier: Apache-2.0
