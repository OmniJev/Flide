"""Nemotron Decision family (nvidia/NVIDIA-Nemotron-3.5-Decision-8B-BF16: Ministral 3 read both ways), as the
checkpoint's own decision_utils.prepare_decisions renders a request and NemotronForDecision reads it, in either of the
release's two layouts (option `layout`, or a request's `read_kwargs` {"decision_attention_layout": ...} as vLLM takes it):

- state_sees_no_questions (the default; the release's throughput mode): the state is the shared prefix and each
  question a branch (attention "blocks": the state reads itself both ways, a question the state and itself both ways),
  so every question sits at the positions right after the state, as in the release's packed read, and the state runs
  once.
- state_sees_own_question (the release's default, its accuracy mode): every question is a read of its own, the state and
  the question read whole both ways, so nothing is shared.

The state part is the decision template's system and user openers, then the request's state as the JSON object
{"state": ...} without its closing brace, then the state's end token (decision.json's state_end_token_id). Each question
continues that object, `, "question": ..., "options": [{"code": "A", "label": ..., "meaning": ...}, ...]}`, then the
template's close of the user turn, the assistant's empty thinking and the readout token (readout_token_id). JSON keeps
text that is not ASCII as it is. A noul's options are false and true, with the release's meanings where the request
gives none; a choice's are its criteria; a score's its levels, labelled 0, 1, ... The codes are decision.json's labels.
A question's answer is the softmax over its codes of the output head's logits at its readout token, rounded to bfloat16
as the release's head gives them, over the type's temperature.

Text a request spells as a control token stays text, as transformers (5.23) encodes the template's input under
sanitize_control_tokens: the input's control tokens are wrapped in markers, and the rendered prompt is encoded piece by
piece around them, each marked token as plain text. The release's refusals hold: its request fields only (an empty
input field counts as none), 512 questions, two options at least, the labels it has, 131,072 tokens a read, and in the
shared read 1,024 codes.
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import jinja2
import torch
import transformers

from flide.api.schema import SystemOneRequest, SystemOneResponse, Usage
from flide.formats import register
from flide.formats.answers import make_choice, make_noul, make_score, set_fields
from flide.formats.base import Format, Plan, Read
from flide.formats.next_token import TokenRows
from flide.formats.schema import INPUTS

ARCHITECTURE = "NemotronForDecision"
SHARED, OWN = "state_sees_no_questions", "state_sees_own_question"
LAYOUTS = {SHARED: SHARED, OWN: OWN, "throughput": SHARED, "accuracy": OWN}   # the release's names and its README's
KINDS = ("choice", "noul", "score")
NOUL_MEANINGS = {"false": "No, the condition does not hold.", "true": "Yes, the condition holds."}
QUESTION_FIELDS = {"type", "instructions", "criteria"}
START, END = "\U000f0000", "\U000f0001"   # transformers' private markers around a request's control tokens
SLOT = "\x00decision_content\x00"   # where the template writes the content, to cut its text around it
POSITIONS = 262144   # the backbone's positions, which bound a read too
HEAD = "codes"


def _literal_text(template: str) -> str:
    """The template's literal strings, as transformers finds the added tokens a template writes (_get_template_literal_text)."""
    ast = jinja2.Environment().parse(template)
    literals = {node.data for node in ast.find_all(jinja2.nodes.TemplateData)}
    literals |= {node.value for node in ast.find_all(jinja2.nodes.Const) if isinstance(node.value, str)}
    return "\0".join(literals)


def _alternatives(tokens) -> str:
    return "|".join(map(re.escape, sorted(tokens, key=len, reverse=True))) or "(?!)"


@register("nemotron")
class Nemotron(Format):
    backbones = ("ministral3",)
    attention = "blocks"
    inputs = frozenset({"read_kwargs"})   # the layout a request picks

    def __init__(self, model_dir: str, tokenizer=None, max_request_tokens: int | None = None, layout: str = SHARED):
        d = Path(model_dir)
        self.model_dir = model_dir
        self.layout = self._layout_named(layout)
        dc = json.loads((d / "decision.json").read_text())
        self.labels = {k: list(dc["labels"][k]) for k in KINDS}
        self.temperature = {k: float(dc.get("temperature", {}).get(k, 1.0)) for k in KINDS}
        if list(dc.get("noul_options", ["false", "true"])) != ["false", "true"]:
            raise ValueError("nemotron: decision.json's noul_options must be false, true")
        self.max_questions = int(dc.get("max_questions", 512))
        self.max_codes = int(dc.get("max_candidates_per_read", 1024))
        self.limit = min(int(dc.get("max_input_tokens", 131072)), POSITIONS)
        if max_request_tokens is not None:
            self.limit = min(self.limit, int(max_request_tokens))
        self.readout, self.state_end = int(dc["readout_token_id"]), dc.get("state_end_token_id")
        if self.state_end is None:
            raise ValueError("nemotron: the shared-state layout needs decision.json's state_end_token_id")
        self.max_choice_options, self.max_score_levels = len(self.labels["choice"]), len(self.labels["score"])
        tok = tokenizer or transformers.AutoTokenizer.from_pretrained(model_dir, local_files_only=True,
                                                                      trust_remote_code=False)
        self.tokenizer = tok
        if self.state_end not in tok.added_tokens_decoder:
            raise ValueError("nemotron: state_end_token_id is not an added token of the tokenizer")
        template = (d / "decision_template.jinja").read_text()
        self._parts = {part: self._cut(template, part) for part in ("state", "question")}
        listed = json.loads((d / "tokenizer_config.json").read_text()).get("chat_control_tokens")
        added = tok.added_tokens_decoder.values()
        if listed is not None:
            control = [t.content for t in added if t.special or t.content in set(listed)]
        else:
            literal = _literal_text(template)
            control = [t.content for t in added if t.special or (t.content in literal and not t.content.isspace())]
        self._control = re.compile(_alternatives(control))
        self._markers = re.compile(f"{START}({_alternatives(tok.added_tokens_encoder)}){END}|[{START}{END}]")
        self._newline = self._encode("\n")
        codes = {k: self._label_ids(v) for k, v in self.labels.items()}
        self.row_ids = sorted({i for v in codes.values() for i in v})
        row_of = {t: r for r, t in enumerate(self.row_ids)}
        self.rows = {k: [row_of[t] for t in v] for k, v in codes.items()}

    def _cut(self, template: str, part: str) -> tuple[str, str]:
        """The text the template writes before and after the content of a part."""
        text = self.tokenizer.apply_chat_template([{"role": "user", "content": ""}], chat_template=template,
                                                  tokenize=False, add_generation_prompt=False,
                                                  decision_content=SLOT, decision_part=part)
        if text.count(SLOT) != 1:
            raise ValueError(f"nemotron: the decision template does not write its {part} content once")
        before, after = text.split(SLOT)
        return before, after

    @classmethod
    def detect(cls, model_dir: str, config: Any, decision_config: dict | None) -> bool:
        d = Path(model_dir)
        if not (d / "decision.json").is_file():
            return False
        try:
            cfg = json.loads((d / "config.json").read_text())
        except (OSError, ValueError):
            return False
        return ARCHITECTURE in (cfg.get("architectures") or ())

    @staticmethod
    def _layout_named(name: Any) -> str:
        if name not in LAYOUTS:
            raise ValueError(f"layout {name!r}: {SHARED} (throughput) or {OWN} (accuracy); state_sees_all_questions "
                             "is not served")
        return LAYOUTS[name]

    def _layout(self, request: SystemOneRequest) -> str:
        """The request's layout: its read_kwargs' decision_attention_layout (vLLM's per-request field), else the family's."""
        extra = request.model_extra or {}
        if "read_kwargs" not in extra:
            return self.layout
        kw = extra["read_kwargs"]
        if not isinstance(kw, dict) or set(kw) - {"decision_attention_layout"}:
            raise ValueError("read_kwargs may only set decision_attention_layout")
        return self._layout_named(kw.get("decision_attention_layout", self.layout))

    def _encode(self, text: str, plain: bool = False) -> list[int]:
        """`text`'s ids; `plain`: with no added token matched, through the backend's normalizer, pre-tokenizer and model
        alone, as transformers 5.23 encodes a marked control token (TokenizersBackend._encode_without_added_tokens)."""
        if not plain:
            return self.tokenizer.encode(text, add_special_tokens=False)
        bt = self.tokenizer.backend_tokenizer
        if bt.normalizer is not None:
            text = bt.normalizer.normalize_str(text)
        splits = [s for s, _ in bt.pre_tokenizer.pre_tokenize_str(text)] if bt.pre_tokenizer is not None else [text]
        return [t.id for s in splits for t in bt.model.tokenize(s)]

    def _label_ids(self, labels: list[str]) -> list[int]:
        """Each label's one token, as transformers' label_token_ids reads them."""
        ids = self.tokenizer(list(labels), add_special_tokens=False)["input_ids"]
        out = [t[0] for t in ids if len(t) == 1 and t[0] != self.tokenizer.unk_token_id]
        if len(set(out)) != len(ids):
            raise ValueError("nemotron: decision.json's labels are not distinct single tokens of this tokenizer")
        return out

    def _render(self, content: str, part: str) -> list[int]:
        """A part's ids: the content's control tokens marked, the template around it, then each piece encoded (transformers'
        mark_control_tokens and encode_marked_chat)."""
        content = content.replace(START, "").replace(END, "")
        before, after = self._parts[part]
        pieces = self._markers.split(before + self._control.sub(f"{START}\\g<0>{END}", content) + after)
        ids = self._encode(pieces[0])
        for i, piece in enumerate(pieces[1:], start=1):
            if not piece:
                continue
            plain = i % 2 == 1   # a marked token, read as text
            got = self._encode("\n" + piece, plain)
            got = got[len(self._newline):] if got[:len(self._newline)] == self._newline else self._encode(piece, plain)
            if plain and self.tokenizer.convert_tokens_to_ids(piece) in got:
                raise ValueError(f"the request's text {piece!r} cannot be read as text by this tokenizer")
            ids += got
        return ids

    def _questions(self, request: SystemOneRequest) -> list[tuple]:
        """(name, kind, instructions, options, meanings) of each question, with the release's refusals."""
        given = set_fields(request)
        if "state" not in given:
            raise ValueError("a decision request needs a state")
        empty = {k for k in INPUTS if (request.model_extra or {}).get(k) in (None, [], {})}   # an empty input: none given
        extra = set(request.model_extra or {}) - {"assets", "read_kwargs"} - empty
        if extra:
            raise ValueError(f"unsupported request fields {sorted(extra)}: this checkpoint reads text decisions")
        assets = (request.model_extra or {}).get("assets")
        if "assets" in (request.model_extra or {}) and (not isinstance(assets, dict) or assets):
            raise ValueError("assets must be an empty object: this checkpoint reads text decisions")
        if not 1 <= len(request.questions) <= self.max_questions:
            raise ValueError(f"questions must hold 1 to {self.max_questions} named questions")
        out = []
        for name, q in request.questions.items():
            g = set_fields(q)
            if not name:
                raise ValueError("each question needs a name")
            if g.get("type") not in KINDS or "instructions" not in g:
                raise ValueError(f"{name}: type must be choice, noul or score, and instructions are required")
            if set(g) - QUESTION_FIELDS:
                raise ValueError(f"{name}: unsupported question fields {sorted(set(g) - QUESTION_FIELDS)}")
            kind, criteria = g["type"], g.get("criteria")
            if kind == "noul":
                crit = set_fields(criteria)
                if set(crit) - set(NOUL_MEANINGS):
                    raise ValueError(f"{name}: a noul's criteria may only describe false and true")
                options, meanings = ["false", "true"], [crit.get(k, NOUL_MEANINGS[k]) for k in ("false", "true")]
            elif kind == "choice":
                crit = set_fields(criteria)
                if len(crit) < 2 or any(not k for k in crit):
                    raise ValueError(f"{name}: a choice's criteria need two named options at least")
                options, meanings = list(crit), list(crit.values())
            else:
                levels = list(criteria or [])
                if len(levels) < 2:
                    raise ValueError(f"{name}: a score's criteria need two ordered levels at least")
                options, meanings = [str(i) for i in range(len(levels))], levels
            if len(options) > len(self.labels[kind]):
                raise ValueError(f"{name}: at most {len(self.labels[kind])} options")
            out.append((name, kind, g["instructions"], options, meanings))
        return out

    def load_heads(self, backbone) -> dict[str, Any]:
        weight, bias = backbone.output_head()
        return {HEAD: TokenRows(weight, self.row_ids, bias)}

    def plan(self, request: SystemOneRequest, **_) -> Plan:
        layout = self._layout(request)
        questions = self._questions(request)
        try:
            json.dumps([request.state, request.model_extra, {k: q.model_dump() for k, q in request.questions.items()}],
                       allow_nan=False)
        except ValueError:
            raise ValueError("the request holds a number JSON cannot write (NaN or infinity)") from None
        state = self._render(json.dumps({"state": request.state}, ensure_ascii=False)[:-1], "state")
        if self.state_end in state or self.readout in state:
            raise ValueError("the rendered state already holds a reserved token")
        state.append(self.state_end)
        suffixes, data, codes = [], [], 0
        for name, kind, instructions, options, meanings in questions:
            fields = {"question": instructions, "options": [{"code": c, "label": o, "meaning": m}
                                                            for c, o, m in zip(self.labels[kind], options, meanings)]}
            ids = self._render(", " + json.dumps(fields, ensure_ascii=False)[1:], "question")
            if self.state_end in ids:
                raise ValueError(f"{name}: the rendered question holds the state's end token")
            if not ids or ids[-1] != self.readout or ids.count(self.readout) != 1:
                raise ValueError(f"{name}: the rendered question does not end at its one readout token")
            if len(state) + len(ids) > self.limit:
                raise ValueError(f"{name}: {len(state) + len(ids)} tokens, over the {self.limit} a read takes")
            suffixes.append(ids)
            data.append((name, kind, options))
            codes += len(options)
        if layout == OWN:   # a read per question, the state with it, both read whole both ways
            return Plan([], [state + ids for ids in suffixes], (Read(HEAD),), data, attention="blocks")
        total = len(state) + sum(map(len, suffixes))
        if total > self.limit or codes > self.max_codes:
            raise ValueError(f"the shared read holds {total} tokens and {codes} codes, over the {self.limit} tokens and "
                             f"{self.max_codes} codes it takes")
        return Plan(state, suffixes, (Read(HEAD),), data, attention="blocks")

    def probabilities(self, row, kind: str, n: int) -> list[float]:
        """A question's answer over its `n` codes: their logits rounded to bfloat16, over the temperature, softmaxed."""
        z = torch.tensor([row[r] for r in self.rows[kind][:n]], dtype=torch.float32)
        z = z.to(torch.bfloat16).float() / self.temperature[kind]
        return torch.softmax(z, -1).tolist()

    def finish(self, request: SystemOneRequest, plan: Plan, outputs, **_):
        answers = {}
        for (name, kind, options), out in zip(plan.data, outputs):
            probs = self.probabilities(out[0][0], kind, len(options))
            if kind == "noul":
                answers[name] = make_noul(probs[1])
            elif kind == "choice":
                answers[name] = make_choice(options, probs)
            else:
                answers[name] = make_score(list(request.questions[name].criteria), probs)
        usage = Usage(input_tokens=plan.tokens, output_tokens=len(answers))
        return SystemOneResponse(model="", answers=answers, usage=usage), {
            "format": "nemotron", "layout": SHARED if plan.prefix else OWN, "prefix_tokens": len(plan.prefix),
            "branches": len(plan.suffixes)}

# SPDX-License-Identifier: Apache-2.0 AND LicenseRef-OpenMDW-1.1
