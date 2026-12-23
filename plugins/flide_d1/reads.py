"""Typed questions on d1 under attention "set": text, number and date read from the state, a number estimated on a
range, a box or every box of a thing in the picture, a choice with `multiple`. Each question's suffix carries its named
answer slots (`prompt.suffix_layout`), and a sequence is read at every slot; a sequence holding a read is read at its
state positions too, which the read's start and end slots point into (`pointer`). A code slot scores its token groups
in float32 off the output head, as the other questions do. The answers are the release's (`answers`), through its
calibration tables. The prompt, readouts, pointer and answers are the release's, ported in the package
flide-contrib (installed apart; d1_typed, under the LFM Open License); the noul, choice and score questions of a
request are planned and answered as before.
"""
from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Any

import torch

from flide.api.schema import (BoxAnswer, BoxesAnswer, ChoicesAnswer, DateAnswer, EstimateAnswer, NumberAnswer,
                                   TextAnswer)
from flide.formats.base import Read
from flide.formats.next_token import readout

TYPED_TYPES = frozenset({"text", "number", "date", "box", "boxes", "multiple"})
STYLE = "json_only"   # the release's state style, which Flide's state block writes
TABLES = 256   # readout tables kept on the device, the latest used (a choice's table is keyed by its options)


def is_typed(q) -> bool:
    return q.type in ("text", "number", "date", "box", "boxes") or q.type == "choice" and bool(getattr(q, "multiple", False))


def as_question(q, said: Any):
    """The release's class for a typed question of the request; `said`, its instructions as the text writes them."""
    from flide_contrib.d1_typed import prompt as tp

    if q.type == "number" and q.range is not None:
        return tp.Estimate(said, q.range[0], q.range[1], q.step, q.unit)
    if q.type in ("text", "number", "date"):
        return tp.Read(said, q.type, getattr(q, "unit", None))
    if q.type == "box":
        return tp.Box(said)
    if q.type == "boxes":
        return tp.Boxes(said, max=q.max)
    return tp.Choice(said, dict(q.criteria), multiple=True)


@dataclass
class Asked:
    """One question of a typed plan: the release's class (None for a noul, choice or score, whose token groups are
    `groups`), its slots, its sequence and its rows in that sequence's read."""

    name: str
    kind: str
    question: Any = None
    slots: tuple = ()
    groups: list | None = None
    seq: int = 0
    rows: list[int] = field(default_factory=list)


@dataclass
class TypedData:
    asked: list[Asked]
    slots: list[int]          # per sequence, its slot rows (its state positions follow)
    maps: list[Any]           # per sequence, its state positions (`d1_typed.pointer.StatePositions`) or None
    context: str              # the state's text, which read numbers and dates are parsed against


def check(fam, qs, pictures: int) -> None:
    """What the release refuses of typed questions on this checkpoint."""
    from flide_contrib.d1_typed import prompt as tp

    most = tp.most_blocks(fam.tokenizer)
    for name, q in qs:
        if q.type == "boxes" and q.max is not None and q.max > most:
            raise ValueError(f'question {name!r}: "max" is a whole number from 1 to {most} on this checkpoint')
        if q.type == "choice" and getattr(q, "multiple", False) and not q.criteria:
            raise ValueError(f"question {name!r}: a choice with no options")
    if any(q.type in ("box", "boxes") for _, q in qs) and pictures != 1:
        raise ValueError(f"a box or boxes question reads exactly one picture in `images`; this request has {pictures}")


def set_plan(fam, qs, state, head: str, voices, groups, spoken: str, read_head: str):
    """The sequences, segments, reads and data of a "set" plan holding typed questions: up to `fam.set_size`
    questions after the state, the first tokenized with it, each further one after `QUESTION:\\n`, read at every
    slot; a sequence holding a read also at its state positions, after its slots. `spoken`: the placeholder of a
    spoken question's text; `read_head`: the head every sequence is read through."""
    from flide_contrib.d1_typed import pointer as tpp
    from flide_contrib.d1_typed import prompt as tp

    tok = fam.tokenizer
    enc = lambda s: tok.encode(s, add_special_tokens=False)
    layouts, asked = [], []
    for (name, q), v, gs in zip(qs, voices, groups):
        voice = "" if v is None else fam.audio_markup(v[1])
        if is_typed(q):
            said = spoken if v is not None else getattr(q, "instructions", None) or ""
            if not isinstance(said, str):
                raise ValueError(f"question {name}: a {q.type} question's instructions are text")
            tq = as_question(q, said)
            text, offsets = tp.suffix_layout(tok, tq, fam.lead)
            layouts.append((text.replace(spoken, voice) if voice else text, offsets))
            asked.append(Asked(name, "multiple" if q.type == "choice" else q.type, tq, tp.question_slots(tq, tok)))
        else:
            layouts.append((fam.suffix_text(q, voice), [0]))
            asked.append(Asked(name, q.type, groups=gs))
    header = "" if state is None else "QUESTION:\n"
    seqs, segments, reads, slots, maps = [], [], [], [], []
    for k in range(0, len(qs), fam.set_size):
        group = layouts[k: k + fam.set_size]
        text = head + group[0][0]
        pointed = any(isinstance(a.question, tp.Read) for a in asked[k: k + fam.set_size])
        encoded = tok(text, add_special_tokens=False, return_offsets_mapping=True) if pointed else None
        ids = list(encoded["input_ids"]) if pointed else enc(text)
        state_end = len(ids) - len(enc(group[0][0]))
        ends, at = [len(ids)], [[len(ids) - 1 + o for o in group[0][1]]]
        for sfx, offsets in group[1:]:
            ids = ids + enc(header + sfx)
            ends.append(len(ids))
            at.append([len(ids) - 1 + o for o in offsets])
        row = 0
        for a, own in zip(asked[k: k + fam.set_size], at):
            a.seq, a.rows = len(seqs), list(range(row, row + len(own)))
            row += len(own)
        positions = [p for own in at for p in own]
        smap = tpp.state_positions(tok, state, head, text, STYLE, encoded=encoded) if pointed else None
        if smap is not None:
            positions += range(len(smap.pointer_mask))
        seqs.append(ids)
        segments.append((state_end, *ends))
        reads.append((Read(read_head, positions=tuple(positions)),))
        slots.append(row)
        maps.append(smap)
    context = tp.state_text(state, STYLE)
    return seqs, segments, reads, TypedData(asked, slots, maps, context)


def answers(fam, request, plan, outputs) -> dict:
    """Every question's answer off a typed plan's reads: `fam._answer` for a noul, choice or score, the release's
    `answer` for a typed one."""
    from flide_contrib.d1_typed import answers as ta
    from flide_contrib.d1_typed import pointer as tpp
    from flide_contrib.d1_typed import prompt as tp

    data: TypedData = plan.data
    tok = fam.tokenizer
    rows = [out[0] for out in outputs]
    tables: dict[tuple, list[tuple[int, int]]] = {}   # each readout table's (question, slot) pairs
    for i, a in enumerate(data.asked):
        if a.question is None:
            tables.setdefault(("groups", tuple(map(tuple, a.groups))), []).append((i, 0))
        else:
            for j, s in enumerate(a.slots):
                if not isinstance(s, tp.Position):
                    tables.setdefault(table_key(s), []).append((i, j))
    scores: dict[tuple[int, int], list[float]] = {}
    for key, pairs in tables.items():   # one product, one max over the forms and one transfer a table
        some = rows[data.asked[pairs[0][0]].seq]
        tokens, idx = table(fam, key, data.asked[pairs[0][0]], pairs[0][1], some.device)
        h = torch.stack([rows[data.asked[i].seq][data.asked[i].rows[j]] for i, j in pairs]).float()
        best = readout(h, fam._head.weight.index_select(0, tokens).float())[:, idx].amax(-1)
        if key[0] != "groups":   # a typed slot's probabilities, raw: its table calibrates the answer
            best = torch.softmax(best.double(), -1)
        for pair, s in zip(pairs, best.tolist()):
            scores[pair] = s
    found: dict[int, dict] = {}
    for s, smap in enumerate(data.maps):
        if smap is None:
            continue
        own = [i for i, a in enumerate(data.asked) if a.seq == s and isinstance(a.question, tp.Read)]
        width = len(smap.pointer_mask)
        state = rows[s][data.slots[s]: data.slots[s] + width].float()[None]
        query = torch.stack([rows[s][r] for i in own for r in data.asked[i].rows]).float()[None]
        valid = torch.tensor(smap.pointer_mask, device=state.device)[None]
        logits = tpp.position_logits(query, state, valid)[0].reshape(len(own), 2, width)
        capped: dict[int, list[int]] = {}
        for n, i in enumerate(own):
            capped.setdefault(tpp.SPAN_CAPS[data.asked[i].question.type], []).append(n)
        for cap, ns in capped.items():
            at, p = tpp.spans(logits[ns], max_tokens=cap)
            for n, span, q in zip(ns, at.tolist(), p.tolist()):
                found[own[n]] = {**smap.read(*span, max_tokens=cap), "found": q}
    out = {}
    for i, a in enumerate(data.asked):
        if a.question is None:
            out[a.name] = fam._answer(request.questions[a.name], a.kind, scores[(i, 0)])
            continue
        q = a.question
        if isinstance(q, tp.Read):
            probs = found[i]
        else:
            probs = [scores[(i, j)] for j in range(len(a.slots))]
            if isinstance(q, tp.Estimate):
                probs = probs[0]
            elif isinstance(q, tp.Choice):
                probs = [p[0] for p in probs]
        out[a.name] = shaped(ta.answer(q, probs, data.context if isinstance(q, tp.Read) else "", fam.calibration,
                                       tok.d1_box_edges))
    return out


def table_key(s) -> tuple:
    """What a code slot's token groups depend on (`flide_contrib.d1_typed.prompt.readout_ids`)."""
    from flide_contrib.d1_typed import prompt as tp

    if isinstance(s, tp.Number):
        return ("number", s.grid.low, s.grid.high, s.grid.size, s.scale)
    if isinstance(s, tp.Noul):
        return ("noul",)
    if isinstance(s, tp.Score):
        return ("score", len(s.criteria))
    return ("choice", tuple(s.criteria))


def table(fam, key: tuple, asked: Asked, slot: int, device):
    """A readout table on `device`, made once: every token its groups score, and each group's forms as positions among
    them (a short group repeating its first form)."""
    cache = fam.__dict__.setdefault("_tables", OrderedDict())   # the latest TABLES (options are the request's own)
    if (key, device) in cache:
        cache.move_to_end((key, device))
    else:
        from flide_contrib.d1_typed import prompt as tp

        groups = [list(g) for g in key[1]] if key[0] == "groups" else tp.readout_ids(fam.tokenizer, asked.slots[slot])
        tokens = list(dict.fromkeys(t for g in groups for t in g))
        at = {t: k for k, t in enumerate(tokens)}
        width = max(map(len, groups))
        idx = [[at[t] for t in g] + [at[g[0]]] * (width - len(g)) for g in groups]
        cache[(key, device)] = (torch.tensor(tokens, device=device), torch.tensor(idx, device=device))
        while len(cache) > TABLES:
            cache.popitem(last=False)
    return cache[(key, device)]


def shaped(d: dict):
    """The release's answer as the API's, its probabilities to six places as Flide's other answers give them."""
    r = lambda x: round(x, 6)
    d = {**d, **{k: r(d[k]) for k in ("found", "confidence") if k in d}}
    if "presence" in d:
        d["presence"] = [r(x) for x in d["presence"]]
        d["boxes"] = [{**b, "found": r(b["found"]), "confidence": r(b["confidence"])} for b in d["boxes"]]
    if "choices" in d:
        d["probabilities"] = {k: r(x) for k, x in d["probabilities"].items()}
    kind = d["type"]
    if kind == "text":
        return TextAnswer(text=d["text"], span=d["span"], found=d["found"], path=d.get("path"))
    if kind == "number" and "interval" in d:
        return EstimateAnswer(number=d["number"], interval=d["interval"], unit=d["unit"])
    if kind == "number":
        return NumberAnswer(number=d["number"], unit=d["unit"], text=d["text"], span=d["span"], found=d["found"],
                            path=d.get("path"))
    if kind == "date":
        return DateAnswer(date=d["date"], text=d["text"], span=d["span"], found=d["found"], path=d.get("path"))
    if kind == "box":
        return BoxAnswer(**d)
    if kind == "boxes":
        return BoxesAnswer(**d)
    return ChoicesAnswer(**d)

# SPDX-License-Identifier: Apache-2.0
