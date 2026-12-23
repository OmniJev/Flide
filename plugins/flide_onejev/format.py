"""OneJev: onejev-labels-v2 prompts, answer slots read from the output head at the last token of each
question, optional cyclic-shift debiasing, and chunking of choices with more options than slots.

`plan` builds the branches of a request and `finish` turns their slot logits into typed answers.

Checkpoints trained with OneJev's readout variants carry them in readout.json, the full-attention mask also under
`modeling_overrides` in config.json. "noncausal" (block_bidirectional) attention: the prefix (system turn and state
block) and each question read bidirectionally inside themselves and the question sees the prefix, the plan's
attention "blocks"; a request's images sit inside the prefix block, as its training reads them (train.common.batch_scores
of OneJev's train package). The learned "head" readout is not read.
"""
from __future__ import annotations

import bisect
import hashlib
import json
import logging
from pathlib import Path
from typing import Any

import torch

from flide.api.answers import make_choice, make_noul, make_score, softmax
from flide.api.schema import Answer, ChoiceQuestion, SystemOneRequest, SystemOneResponse, Usage
from flide.formats import Format, Plan, Read, register
from flide.formats.checkpoint import load_tokenizer, model_config
from flide.formats.next_token import TokenRows
from flide.formats.pictures import Pictures, QwenPictures, checkpoint_processor, expand, media_spans
from flide.formats.tokens import Pieces, TokenCache, encode_many, encode_offsets

from . import media as mmedia
from .calibrate import Calibration
from .prompt import DEFAULT_STYLE, LETTERS, PROMPT_VERSION, SLOT_LABELS, PromptStyle, RenderedQuestion, build_messages, \
    render_question

log = logging.getLogger("flide.onejev")

NONE_OPTION = "none of the options listed here"
NONE_DESCRIPTION = "The correct option is not among the options listed in this question."
PREFIX_MARK = "FLIDE_PREFIX_MARK"
NAME_HINTS = ("onejev", "omnijev")
SLOTS = Read("slots")
READOUT_KEYS = {"attention", "readout", "head_dim", "n_slots"}
FULL_ATTENTION_MASK = {"causal": "causal", "block_bidirectional": "noncausal"}
OVERRIDES_KEYS = ("modeling_overrides", "baseten_modeling_overrides")


def readout_config(model_dir: str) -> dict | None:
    """The readout variant a checkpoint was trained with (readout.json, the attention also under `modeling_overrides`
    in config.json, or `baseten_modeling_overrides` as some checkpoints name it, which must agree), or None when it
    carries neither."""
    path, cfg = Path(model_dir) / "readout.json", Path(model_dir) / "config.json"
    fields = json.loads(path.read_text()) if path.is_file() else None
    config = json.loads(cfg.read_text()) if cfg.is_file() else {}
    overrides = next((config[k] for k in OVERRIDES_KEYS if config.get(k)), None)
    if fields is None and not overrides:
        return None
    fields = dict(fields or {})
    if not set(fields) <= READOUT_KEYS:
        return None
    if overrides:
        masks = overrides.get("attention", {})
        mask = masks.get("full_attention")
        attention = FULL_ATTENTION_MASK.get(mask)
        if attention is None:
            raise ValueError(f"unsupported full_attention mask {mask!r} in {cfg}")
        other = {t: m for t, m in masks.items() if t != "full_attention" and m != "causal"}
        if other:
            raise ValueError(f"unsupported masks {other} in {cfg}: only full attention layers read both ways")
        if fields.get("attention", attention) != attention:
            raise ValueError(f"{path} says attention {fields['attention']!r} but {cfg} says {mask!r}")
        fields["attention"] = attention
    fields.setdefault("attention", "causal")
    fields.setdefault("readout", "slot_lm")
    return fields


@register("onejev", format_ids=("onejev-slot-v2",))
class OneJev(Format):
    backbones = ("qwen3_5", "qwen3_5_text", "qwen4", "qwen4_text", "qwen4_moe", "qwen4_moe_text", "gemma4", "gemma4_text",
                 "gemma4_unified")
    meta_key = "onejev"
    aliases = ("jev-latest", "jev-preview")
    max_choice_options = 256
    inputs = frozenset({"media"})   # pictures and clips

    @classmethod
    def detect(cls, model_dir: str, config: Any, decision_config: dict | None) -> bool:
        if decision_config is not None:
            return False
        if getattr(config, "model_type", None) not in cls.backbones:
            return False
        # the path names it (a local folder, or the repository's own name), the Hub organization does not: OmniJev
        # publishes other models (PlayJev) under the same organization
        parts = [p.split("--")[-1] if p.startswith("models--") else p for p in Path(model_dir).resolve().parts]
        path = "/".join(parts).lower()
        if any(h in path for h in NAME_HINTS):
            return True
        try:
            rc = readout_config(model_dir)
        except ValueError:   # overrides this family cannot read (T-Decision's "full_bidirectional"): another family's
            return False
        return rc is not None and rc["readout"] in ("slot_lm", "head")

    def __init__(self, model_dir: str, tokenizer=None, calibration: Calibration | str | None = None,
                 style: PromptStyle = DEFAULT_STYLE, max_branch_tokens: int = 32768, max_request_tokens: int = 65536,
                 media_root: str | None = None, allow_local_paths: bool | None = None,
                 allow_media_urls: bool | str = False):
        self.tokenizer = tokenizer or load_tokenizer(model_dir)
        if calibration is None:
            found = Path(model_dir) / "calibration.json"
            calibration = Calibration.load(found) if found.is_file() else Calibration()
        elif isinstance(calibration, (str, Path)):
            calibration = Calibration.load(calibration)
        self.calibration = calibration
        self.style = style
        self.max_branch_tokens = max_branch_tokens
        self.max_request_tokens = max_request_tokens
        config = model_config(model_dir)   # a FileConfig off config.json where transformers lacks the model type (Qwen4)
        self.template_kwargs = {"enable_thinking": False} if config.model_type.startswith(("qwen", "gemma4")) else {}
        self.slot_ids = self._verify_slots()
        self.max_score_levels = self.max_slots
        self.token_cache = TokenCache()
        self.token_cache.selfcheck(self.tokenizer)
        self._splitter = Pieces(self.tokenizer)
        self.model_dir = model_dir
        self.media_root = media_root
        self.allow_local_paths = media_root is not None if allow_local_paths is None else allow_local_paths
        # `--format-arg allow_media_urls=1` arrives as a string
        self.allow_media_urls = str(allow_media_urls).lower() in ("1", "true", "yes", "on")
        self.vision_ids = {i for i in (getattr(config, k, None) for k in ("image_token_id", "video_token_id",
                           "vision_start_token_id", "vision_end_token_id", "boi_token_id", "eoi_token_id",
                           "audio_token_id")) if i is not None}
        self.has_vision = getattr(config, "vision_config", None) is not None
        rc = readout_config(model_dir) or {"attention": "causal", "readout": "slot_lm"}
        if rc["readout"] != "slot_lm":
            raise ValueError(f"{model_dir} reads its answers with a learned {rc['readout']!r} readout; Flide reads "
                             "the slot letters' output-head logits only (slot_lm)")
        if rc["attention"] not in ("causal", "noncausal"):
            raise ValueError(f"unknown attention {rc['attention']!r} in {model_dir}")
        self.attention = "blocks" if rc["attention"] == "noncausal" else "causal"
        self._marker_checks = 0     # plans whose first branch was also rendered whole (MARKER_CHECKS of them)
        self._marker_ok = True
        self._pictures = Pictures()   # shared by the planner threads' twins (`for_thread` copies)
        self._qwen: QwenPictures | None = None

    def for_thread(self):
        own = super().for_thread()
        own._qwen = None
        return own

    def flush_caches(self) -> None:
        """Forget the pictures kept between requests (/flush_cache)."""
        self._pictures.clear()

    processor = checkpoint_processor

    @property
    def _rgb_fast(self) -> bool | None:
        """Whether RGB images are read without the image processor (QwenPictures.same)."""
        return None if self._qwen is None else self._qwen.same

    # ---- tokens -----------------------------------------------------------------------------

    def _verify_slots(self) -> list[int]:
        """Slot token ids for every label the tokenizer holds as one round-trip token. A..Z are required. The
        two-letter labels are all-or-nothing: a tokenizer that splits any of them keeps 26 slots, and choices
        with more options go through the chunked path."""
        def one(label):
            enc = self.tokenizer.encode(label, add_special_tokens=False)
            return enc[0] if len(enc) == 1 and self.tokenizer.decode(enc) == label else None

        ids = [one(l) for l in LETTERS]
        if any(i is None for i in ids):
            bad = [l for l, i in zip(LETTERS, ids) if i is None]
            raise ValueError(f"answer slots {bad} are not single round-trip tokens")
        extra = [one(l) for l in SLOT_LABELS[len(LETTERS):]]
        if all(i is not None for i in extra):
            ids += extra
        else:
            log.warning("tokenizer splits some two-letter labels; %d slots, larger choices are chunked", len(ids))
        if len(set(ids)) != len(ids):
            raise ValueError("answer slot tokens collide")
        self.max_slots = len(ids)
        return ids

    def _render_prompt(self, state: Any, suffix: str) -> str:
        return self.tokenizer.apply_chat_template(build_messages(state, suffix, self.style), tokenize=False,
                                                  add_generation_prompt=True, **self.template_kwargs)

    def _encode_offsets(self, text: str) -> tuple[list[int], list[tuple[int, int]]]:
        """Token ids and character offsets of a whole prompt, through the shared token cache (formats.tokens)."""
        return encode_offsets(self.tokenizer, self._splitter, self.token_cache, text)

    BACKOFF = 16
    MARKER_CHECKS = 32

    def _branch_prompts(self, render, suffixes: list[str]) -> tuple[list[str], str, int]:
        """Every branch's chat prompt from one rendering with PREFIX_MARK where the branch text goes, plus that
        rendering and the marker's offset. The template trims the user turn, so a branch enters without trailing
        whitespace. The first MARKER_CHECKS plans also render their first branch whole and compare; one mismatch
        turns the shortcut off for this instance (every branch rendered whole, as before)."""
        marked = render(PREFIX_MARK)
        cut = marked.index(PREFIX_MARK)
        if not self._marker_ok:
            return [render(x) for x in suffixes], marked, cut
        head, tail = marked[:cut], marked[cut + len(PREFIX_MARK):]
        prompts = [head + x.rstrip() + tail for x in suffixes]
        if self._marker_checks < self.MARKER_CHECKS:
            self._marker_checks += 1
            if render(suffixes[0]) != prompts[0]:
                self._marker_ok = False
                log.info("prompt marker shortcut off: the template does not place the branch text verbatim")
                return [render(x) for x in suffixes], marked, cut
        return prompts, marked, cut

    def _encode_shared(self, prompts: list[str], cut: int) -> list[list[int]]:
        """Whole-prompt token ids of prompts that agree on their first `cut` characters, tokenizing the shared part
        once. Falls back to tokenizing each prompt whole when the shortcut does not reproduce the first one."""
        if any(p[:cut] != prompts[0][:cut] for p in prompts[1:]):
            return encode_many(self.tokenizer, prompts)
        ids0, offs = self._encode_offsets(prompts[0])
        if len(prompts) == 1:
            return [ids0]
        inside = 0
        while inside < len(ids0) and offs[inside][1] <= cut:
            inside += 1
        n0 = inside - self.BACKOFF
        if n0 <= 0:
            return encode_many(self.tokenizer, prompts)
        off = offs[n0][0]
        head = ids0[:n0]
        tails = encode_many(self.tokenizer, [p[off:] for p in prompts])
        if head + tails[0] != ids0:
            return encode_many(self.tokenizer, prompts)
        return [ids0] + [head + t for t in tails[1:]]

    def _split_branches(self, render, suffixes: list[str]) -> tuple[list[int], int, list[list[int]], str]:
        """(the ids of the chat prompt up to the branch text; how many of them every branch starts with; every branch's
        ids, as if tokenized whole; the first prompt).

        Tokenizing every branch whole costs (branches x state) tokens, the bulk of planning for long states with many
        questions. The branches share their text up to the end of the state block, so the first branch is tokenized
        whole and the others only from a token boundary 16 tokens before that point: tokens never merge across that
        far, and the first branch, rebuilt the same way, is checked against its whole tokenization."""
        prompts, prefix_text, cut = self._branch_prompts(render, suffixes)
        full = self._encode_shared(prompts, cut)
        prefix_ids = self._encode_offsets(prefix_text[:cut])[0]
        n = len(prefix_ids)
        while n > 0 and not all(ids[:n] == prefix_ids[:n] for ids in full):
            n -= 1
        if self.attention == "blocks" and n < len(prefix_ids):
            # the prefix block ends where the question text starts: tokens that end there, in every branch
            for p in prompts:
                ends = [e for _, e in self._encode_offsets(p)[1]]
                k = bisect.bisect_right(ends, cut)
                if k != n:
                    raise ValueError(f"prefix block ends at token {k} but the shared cache at {n}")
        if any(len(ids) <= n for ids in full):
            raise ValueError("a branch has an empty suffix; state block boundary mismatch")
        return prefix_ids, n, full, prompts[0]

    def _prefix_and_suffix_ids(self, state: Any, rendered: list[RenderedQuestion]):
        """The longest common token prefix of all branches that ends at or before the end of the state block, each
        branch's tokens after it, and the first prompt."""
        prefix_ids, n, full, first = self._split_branches(lambda x: self._render_prompt(state, x),
                                                          [r.suffix for r in rendered])
        return prefix_ids[:n], [ids[n:] for ids in full], first

    def _prefix_and_suffix_media(self, state: Any, rendered: list[RenderedQuestion], items: list[dict],
                                 start_vision=None):
        """Multimodal preparation without the model: tokenize every branch with its vision blocks
        unexpanded, take the longest common prefix that ends at or before the end of the state block (all media
        sit inside it), then expand the vision blocks of the prefix and build the pixel tensors. Images on Qwen: the
        image processor alone (`QwenPictures`), each placeholder repeated once per merged patch (what the processor's
        text expansion gives, without tokenizing the expanded prompt again). Otherwise (videos, whose timestamps go
        between frames; Gemma's begin / end tokens around each image): the processor on the first branch, whose tokens
        after the expanded prefix must equal its unexpanded suffix. `start_vision(vision)`, when given, gets the
        images' inputs before the prompts are tokenized (the engine queues the vision tower on the device then).
        Returns the prefix, the suffixes, the first prompt, the vision inputs and each item's digest."""
        proc = self.processor
        qwen_images = all(m["type"] == "image" for m in items) and QwenPictures.takes(proc)
        if qwen_images:   # decoded here, resized and reshuffled into patches on the GPU
            if self._qwen is None:
                self._qwen = QwenPictures(proc, self._pictures)
            vision, digests = self._qwen(mmedia.read_image(m, self.media_root, self.allow_local_paths,
                                                           allow_urls=self.allow_media_urls) for m in items)
            if "pixel_images_u8" in vision and start_vision is not None:
                start_vision(vision)
        else:
            digests = []
            images, videos, metas = mmedia.load(items, self.media_root, self.allow_local_paths,
                                                self.allow_media_urls, digests)
        render = lambda suffix: mmedia.render_prompt(proc, self.template_kwargs, build_messages(state, suffix, self.style),
                                                     items)
        _, n, full, first = self._split_branches(render, [r.suffix for r in rendered])
        suffixes = [ids[n:] for ids in full]
        if any(t in self.vision_ids for s in suffixes for t in s):
            raise ValueError("media placeholders belong in the state, not in a question")
        if qwen_images:
            pad = proc.image_token_id
            counts = (vision["image_grid_thw"].prod(-1) // proc.image_processor.merge_size ** 2).tolist()
            expanded = expand(full[0][:n], pad, counts)
            vision["mm_token_type_ids"] = (torch.tensor(expanded) == pad).long()[None]
            return expanded, suffixes, first, vision, digests
        proc.tokenizer.padding_side = "right"
        out = proc(text=[first], return_tensors="pt", **mmedia.processor_kwargs(proc, images, videos, metas))
        expanded = out["input_ids"][0].tolist()
        P = n + len(expanded) - len(full[0])
        if expanded[P:] != suffixes[0]:
            raise RuntimeError("expanded prompt does not end with the branch suffix; vision block outside the prefix")
        vision = {k: out[k] for k in ("pixel_values", "image_grid_thw", "pixel_values_videos", "video_grid_thw",
                                      "image_position_ids", "video_position_ids") if k in out}
        if "mm_token_type_ids" in out:
            vision["mm_token_type_ids"] = out["mm_token_type_ids"][:, :P]
        return expanded[:P], suffixes, first, vision, digests

    @staticmethod
    def _media_spans(vision: dict, items: list[dict], digests: list) -> list[tuple[int, int, int]] | None:
        """What the session cache tells this request's media apart by (`media_spans`), or None when an item did not come
        as bytes. A clip's frames are as many runs of its tokens as its grid is long, or as it has frames."""
        types = vision.get("mm_token_type_ids")
        if types is None or not all(digests):
            return None
        grids = iter(vision["video_grid_thw"][:, 0].tolist() if "video_grid_thw" in vision else [])
        runs = [1 if m["type"] == "image" else next(grids, len(m["frames"])) for m in items]
        return media_spans(types[0].numpy(), digests, runs)

    def _plan_chunks(self, q: ChoiceQuestion) -> list[list[str]]:
        """Split a many-option choice into chunks of at most max_slots - 1 options (plus one shared
        "none of the options listed here" slot per chunk), balanced in size."""
        names = list(q.criteria.keys())
        n_chunks = -(-len(names) // (self.max_slots - 1))
        size = -(-len(names) // n_chunks)
        return [names[i:i + size] for i in range(0, len(names), size)]

    # ---- format interface -------------------------------------------------------------------

    def load_heads(self, backbone) -> dict[str, Any]:
        weight, bias = backbone.output_head()
        return {"slots": TokenRows(weight, self.slot_ids, bias, softcap=getattr(backbone, "logit_softcap", None))}

    def plan(self, request: SystemOneRequest, debias: int = 1, start_vision=None, **_) -> Plan:
        rendered: list[RenderedQuestion] = []
        owners: list[tuple[str, list[int], int | None]] = []
        for qid, q in request.questions.items():
            if isinstance(q, ChoiceQuestion) and len(q.criteria) > self.max_slots:
                for ci, names in enumerate(self._plan_chunks(q)):
                    sub = ChoiceQuestion(type="choice", instructions=q.instructions,
                                         criteria={**{n: q.criteria[n] for n in names}, NONE_OPTION: NONE_DESCRIPTION})
                    rendered.append(render_question(qid, sub, style=self.style))
                    owners.append((qid, list(range(len(names) + 1)), ci))
                continue
            base = render_question(qid, q, style=self.style)
            k = base.n_slots
            shifts = range(min(max(debias, 1), k)) if k > 1 else range(1)
            for s in shifts:
                order = [(i + s) % k for i in range(k)]
                rendered.append(render_question(qid, q, order=order if s else None, style=self.style))
                owners.append((qid, order, None))

        items = mmedia.check_items(getattr(request, "media", None))
        vision = None
        media_keys = None
        if items:
            if not self.has_vision:
                raise ValueError("this checkpoint has no vision tower; the request carries media")
            text = json.dumps(request.state, ensure_ascii=False)
            spelled = [t for t in self.tokenizer.convert_ids_to_tokens(sorted(self.vision_ids)) if t and t in text]
            if spelled:   # the processor would pair the placeholders and the media wrongly
                raise ValueError(f"the state spells the media token {spelled[0]} in its text")
            prefix_ids, suffixes, first_prompt, vision, digests = self._prefix_and_suffix_media(
                request.state, rendered, items, start_vision)
            media_keys = self._media_spans(vision, items, digests)
        else:
            prefix_ids, suffixes, first_prompt = self._prefix_and_suffix_ids(request.state, rendered)
        longest = len(prefix_ids) + max(len(s) for s in suffixes)
        total = len(prefix_ids) + sum(len(s) for s in suffixes)
        if longest > self.max_branch_tokens:
            raise ValueError(f"state plus longest question is {longest} tokens, limit is {self.max_branch_tokens}")
        if total > self.max_request_tokens:
            raise ValueError(f"request is {total} tokens, limit is {self.max_request_tokens}")
        data = {"rendered": rendered, "owners": owners,
                "prompt_sha256": hashlib.sha256(first_prompt.encode()).hexdigest()}
        return Plan(prefix_ids, suffixes, (SLOTS,), data, vision=vision, attention=self.attention,
                    media_keys=media_keys)

    def finish(self, request: SystemOneRequest, plan: Plan, outputs: list[list[Any]], debug: bool = False, **_):
        rendered: list[RenderedQuestion] = plan.data["rendered"]
        owners = plan.data["owners"]
        if len(outputs) != len(rendered):
            raise RuntimeError(f"{len(outputs)} branch outputs for {len(rendered)} branches")

        acc: dict[str, dict[str, Any]] = {}
        chunked: dict[str, dict[str, Any]] = {}
        for r, out, (qid, order, ci) in zip(rendered, outputs, owners):
            logits = list(out[0][0][: r.n_slots])
            temp = self.calibration.temperature(r.kind, len(r.labels))
            probs = softmax([float(x) / temp for x in logits])
            if ci is not None:
                c = chunked.setdefault(qid, {"scores": {}, "weights": [], "n": 0, "logits": []})
                none_p = probs[r.labels.index(NONE_OPTION)]
                keep = max(1.0 - none_p, 1e-9)
                for lab, p in zip(r.labels, probs):
                    if lab != NONE_OPTION:
                        c["scores"][lab] = (p / keep, keep)
                c["weights"].append(keep)
                c["n"] += 1
                c["logits"].append(logits)
                continue
            slot = acc.setdefault(qid, {"kind": r.kind, "probs": None, "labels": None, "descriptions": None,
                                        "n": 0, "logits": []})
            if slot["probs"] is None:
                k = len(r.labels)
                slot["probs"] = [0.0] * k
                slot["labels"] = [None] * k
                slot["descriptions"] = [None] * k
            for pos_i, orig_i in enumerate(order):
                slot["probs"][orig_i] += probs[pos_i]
                slot["labels"][orig_i] = r.labels[pos_i]
                slot["descriptions"][orig_i] = r.descriptions[pos_i]
            slot["n"] += 1
            slot["logits"].append(logits)

        answers: dict[str, Answer] = {}
        diag: dict[str, Any] = {}
        for qid, c in chunked.items():
            total_w = sum(c["weights"]) or 1.0
            names = list(request.questions[qid].criteria.keys())
            probs = [c["scores"][n][0] * (c["scores"][n][1] / total_w) for n in names]
            answers[qid] = make_choice(names, probs)
            diag[qid] = {"slot_logits": c["logits"], "chunks": c["n"],
                         "temperature": self.calibration.temperature("choice", self.max_slots)}
        for qid, slot in acc.items():
            probs = [p / slot["n"] for p in slot["probs"]]
            if slot["kind"] == "noul":
                answers[qid] = make_noul(probs[0])
            elif slot["kind"] == "choice":
                answers[qid] = make_choice(slot["labels"], probs)
            else:
                answers[qid] = make_score(slot["descriptions"], probs)
            diag[qid] = {"slot_logits": slot["logits"],
                         "temperature": self.calibration.temperature(slot["kind"], len(probs))}

        usage = Usage(input_tokens=plan.tokens, output_tokens=len(request.questions))
        response = SystemOneResponse(model="", answers=answers, usage=usage)
        meta = {"prompt_version": self.style.name or PROMPT_VERSION, "prompt_sha256": plan.data["prompt_sha256"],
                "prefix_tokens": len(plan.prefix), "branches": len(rendered)}
        if debug:
            meta["diagnostics"] = diag
        return response, meta

# SPDX-License-Identifier: Apache-2.0
