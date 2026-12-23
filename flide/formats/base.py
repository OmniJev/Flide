"""What a model family hands the runtime, and what it gets back.

A family turns a request into a plan: one shared prefix, one suffix per branch, and for each branch
the reads to take. The runtime runs the backbone over packed plans, takes the hidden states each read
names, passes them through the named head and returns every branch's head outputs. The family turns
those into the response. The runtime knows nothing about prompts, answer slots or calibration.
"""
from __future__ import annotations

import base64
import binascii
import copy
import dataclasses
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any, ClassVar, Sequence

from .schema import INPUTS, MISNAMED
from .tokens import twin

log = logging.getLogger("flide.formats")

FINAL = None
PROCESSOR_FILES = ("preprocessor_config.json", "processor_config.json")   # a checkpoint that reads pictures has one
# where pictures go, by the field a family reads them from: what check_limits tells a request that has them elsewhere
PICTURES_GO = {"images": "in `images`", "media": "in `media`, each named in the state (<image:1>)"}


@dataclass(frozen=True)
class Read:
    """Hidden states of one branch, fed to one head.

    head: name of a head the family loaded; None returns the hidden states themselves.
    layer: FINAL (None) reads the output of the last layer after the final norm; an integer k reads the
        raw residual stream after decoder layer k (1-based; 0 is the input embeddings), and the backbone
        stops after the highest layer any read of the micro-batch needs.
    positions: negative, from the branch's end (-1 is its last token); else from the start of its sequence, which is the
        plan's prefix and then the branch.
    """

    head: str | None
    layer: int | None = FINAL
    positions: tuple[int, ...] = (-1,)

    def places(self, tokens: int) -> tuple[int, ...]:
        """Its positions as indices into the sequence of `tokens` tokens it reads; ValueError for one outside."""
        at = tuple(tokens + p if p < 0 else p for p in self.positions)
        if not all(0 <= a < tokens for a in at):
            raise ValueError(f"a read at {self.positions} falls outside its sequence of {tokens} tokens")
        return at


@dataclass(frozen=True)
class Stream:
    """A live stream that a plan continues (`Plan.stream`), fed a part at a time.

    key: the stream's name; the runtime holds one state per key.
    end: the last part; the runtime lets the stream go after it.
    limit: the most tokens the stream may hold (0: no limit).
    """

    key: str
    end: bool = False
    limit: int = 0


@dataclass
class Plan:
    """`reads` is one tuple of reads shared by every branch, or a list with one tuple per branch.
    `data` is the family's own bookkeeping for `finish`; the runtime only carries it.

    Media: `vision` holds the backbone's vision inputs for media inside the prefix (for qwen3_5 the
    processor's pixel tensors and grids); the prefix ids carry the placeholder tokens the features replace.
    `positions` are the prefix's rotary positions [3, P] when they are not 0..P-1, and suffix tokens start
    at position P + `offset`. The backbone fills both from `vision` when the family leaves them empty.

    An empty `prefix` makes every suffix a sequence of its own (nothing shared); with attention "blocks" each such
    sequence is one block, read bidirectionally whole in the full-attention layers. Such sequences may hold media under
    attention "blocks" or "set": the same media in each, inside the head every sequence starts with, which `vision`'s
    token types (when it has them) cover; `positions` and `offset` are then lists, one per sequence. Under "set",
    `vision` may instead be a list of each sequence's own media inputs (None for a sequence without any), for media
    that sit in one sequence only, such as a question spoken as a clip.

    `attention` "blocks": in the full-attention layers the prefix sees all of itself and each suffix sees the prefix
    and all of itself (the block-bidirectional mask some checkpoints are trained with); recurrent layers stay causal,
    and the prefix still never sees a suffix, so it is shared exactly. Such a plan needs a backbone with
    `block_attention`, and takes no session states.

    `attention` "prefix": in the full-attention layers the prefix sees all of itself, as under "blocks", and each suffix
    sees the prefix and itself one way (a request read both ways, then a question's tail read one way). It needs a
    prefix and a backbone with `prefix_attention`, and takes no session states.

    `attention` "set": no prefix; each suffix is one sequence, a state and the questions packed after it, cut by
    `segments` (one tuple per suffix: the state's end, then each question's end, the last the sequence's length). In
    the full-attention layers a state token sees the whole sequence and a question's token the state and its own
    question; every other layer reads the sequence causally, so a question still hears the ones before it there. It
    needs a backbone with `set_attention`, and takes no session states.

    Media inside the branches: `branch_media` is None, or one entry per branch, None for a branch of text, else (spans,
    value): `spans` are (start, rows) pairs inside the branch's own tokens, start counted from its first token, and the
    backbone's `embed_media` turns `value` into the embeddings of all those rows, written over the spans in order (the
    branch's ids there are placeholders). A shared question then forks into one branch per clip or picture. It needs a
    causal plan with a text prefix and a backbone with `branch_media`, and takes no session states.

    A live stream (`stream`, a Stream): the plan holds the stream's next part, one branch of its new tokens with their
    media and reads (positions negative from the branch's end), and as `prefix` the stream's start, the same in every
    part. The runtime runs the branch after the tokens the stream holds (after the prefix, for a new key), from the
    state the stream's last part left, and keeps the state after it for the next part. The outputs `finish` gets end
    with one more item: the tokens the stream held before this part.

    What tells two prefixes with pictures apart: `media_keys`, (start, end, key) for every picture and clip in the
    prefix, the key a number made from what it holds (formats/pictures.media_spans), since the placeholder tokens are the
    same for any picture. A plan with media and no keys shares its prefix with no other request and
    resumes no saved state. `chain`, the prefix's block hashes, is filled in by the runtime (runtime/session.chain).

    `adapter` names the LoRA adapter the plan runs with, one of those the family brings (`Format.adapters`); None, the
    checkpoint without any. `also` holds the parts of the request that run with other adapters, plans of their own in the
    same round: the outputs are this plan's branches, then theirs in order. `finish` gets this plan alone, with its
    `data`."""

    prefix: list[int]
    suffixes: list[list[int]]
    reads: tuple[Read, ...] | list[tuple[Read, ...]]
    data: Any = None
    vision: Any = None
    positions: Any = None
    offset: int = 0
    attention: str = "causal"
    segments: Any = None
    branch_media: Any = None
    stream: Any = None
    media_keys: list[tuple[int, int, int]] | None = None
    chain: list[int] | None = None
    adapter: str | None = None
    also: Sequence["Plan"] = ()

    @property
    def tokens(self) -> int:
        """The tokens the plan computes: the prefix once and every suffix, and those of the parts it brings along."""
        return len(self.prefix) + sum(len(s) for s in self.suffixes) + sum(p.tokens for p in self.also)

    def branch_reads(self, b: int) -> tuple[Read, ...]:
        """The reads of branch b."""
        return self.reads if isinstance(self.reads, tuple) else self.reads[b]


def rooted(plan: Plan) -> Plan:
    """A causal text plan without a prefix as the same computation with one: the start its sequences share (each keeps
    at least the tokens its reads look at, and one token) becomes the prefix, so the flat graphs and the session cache
    take it (a family whose prompt is one stream read at several positions). Other plans as they are."""
    if (plan is None or plan.prefix or plan.attention != "causal" or plan.vision is not None or plan.positions is not None
            or plan.offset or not plan.suffixes or plan.branch_media is not None
            or plan.stream is not None):
        return plan
    need = 1
    for b in range(len(plan.suffixes)):
        for r in plan.branch_reads(b):
            for pos in r.positions:
                if pos >= 0:   # counted from the branch's start: a cut would move it
                    return plan
                need = max(need, -pos)
    s0 = plan.suffixes[0]
    cut = min(len(s) for s in plan.suffixes) - need
    n = 0
    while n < cut and all(s[n] == s0[n] for s in plan.suffixes[1:]):
        n += 1
    if n < 1:
        return plan

    # hashes made before it had this prefix hold nothing of it
    return dataclasses.replace(plan, prefix=list(s0[:n]), suffixes=[s[n:] for s in plan.suffixes], chain=None)


def check_branch_media(plan: Plan) -> None:
    """ValueError for media inside branches (`Plan.branch_media`) that no engine runs: a plan that is not causal with a
    text prefix, an entry missing for a branch, or rows outside their branch."""
    if (not plan.prefix or plan.attention != "causal" or plan.vision is not None or plan.positions is not None
            or plan.offset or len(plan.branch_media) != len(plan.suffixes)):
        raise ValueError("media inside branches needs a causal plan with a text prefix and one entry per branch")
    for s, entry in zip(plan.suffixes, plan.branch_media):
        for a, rows in (entry[0] if entry is not None else ()):
            if a < 0 or rows < 1 or a + rows > len(s):
                raise ValueError(f"media rows {a} to {a + rows} outside a branch of {len(s)} tokens")


class Format:
    """A model family: how its checkpoints are asked and read. Subclasses register with
    `flide.formats.register` and are published to other installs through the `flide.formats`
    entry point group."""

    name: ClassVar[str] = ""
    backbones: ClassVar[tuple[str, ...]] = ()
    # Key of the per-request metadata in HTTP responses; a family keeps the key its older clients read.
    meta_key: ClassVar[str] = "meta"
    # Model names the server also answers to, besides the served name.
    aliases: ClassVar[tuple[str, ...]] = ()
    # The most options of a choice and levels of a score the family reads; requests past them are refused.
    max_choice_options: ClassVar[int] = 255
    max_score_levels: ClassVar[int] = 10
    # The question types the family answers ("multiple": a choice with `multiple` true); the others are refused before
    # planning. Every family answers noul, choice and score (schema.BASIC_TYPES).
    question_types: ClassVar[frozenset] = frozenset({"noul", "choice", "score"})
    # The fields of schema.INPUTS the family reads: a request with something in another is refused before planning. None:
    # the family does not say, and answers as if a field it does not read were not there.
    inputs: ClassVar[frozenset | None] = None
    # A LoRA adapter merged into the weights as they are read, as the family's release serves it; else it runs beside
    # them (flide/lora.py).
    merge_lora: ClassVar[bool] = False
    # Options the family's checkpoints load their backbone with (the backbone's own keywords); the caller's
    # backbone_options win over them.
    backbone_options: ClassVar[dict] = {}
    # The dtype the family's checkpoints run in on a GPU when the caller names none (its release's); None is bfloat16.
    dtype: ClassVar[str | None] = None
    # Whether `follow_up` and `finish` read head outputs left on the device (a head with `on_device`, load_heads): behind
    # several front ends they run in the GPU process, on the plan with its `data`.
    on_device: ClassVar[bool] = False
    # Whether the family reads sequences of its own at many of their tokens (a span question at every word): rounds with
    # more reads than the flat graphs have slots then run in graphs too, captured at start with the flat ones.
    read_rows: ClassVar[bool] = False
    # The longest request, in tokens, the family reads past the flat graphs' read slots (a stream read every step):
    # the whole-stream graphs up to it are captured at start (as the flat ones); None, they are captured on first use.
    whole_stream: int | None = None

    @classmethod
    def detect(cls, model_dir: str, config: Any, decision_config: dict | None) -> bool:
        """Whether this family claims a checkpoint that does not name its format in decision_config.json."""
        return False

    @classmethod
    def run_dir(cls, model_dir: str) -> str:
        """The directory the engine loads the checkpoint from: its own, unless the family's release keeps the weights'
        LoRA adapter where the loader does not look (the family then links it under lora/ of a directory it makes)."""
        return model_dir

    def for_thread(self) -> "Format":
        """This family for another thread, to plan and finish there. It shares everything except the tokenizer
        (tokens.twin) and the picture processor, which holds one: a thread takes its own with its first picture."""
        own = copy.copy(self)
        if getattr(self, "tokenizer", None) is not None:
            own.tokenizer = twin(self.tokenizer)
        own._processor = None
        return own

    def prepare(self) -> None:
        """Read now what the first request with a picture would wait for: the checkpoint's processor, from its files once
        for every thread (pictures.load_processor). A server's planner threads call it as they start. A processor that
        does not load fails the requests with pictures, not the server."""
        if hasattr(type(self), "processor") and any((Path(self.model_dir) / f).is_file() for f in PROCESSOR_FILES):
            try:
                self.processor
            except Exception as e:
                log.info("requests with pictures will fail: %s", e)

    def adapters(self, device) -> dict[str, Any]:
        """LoRA adapters (lora.Adapter) by name that the checkpoint switches on for some plans (`Plan.adapter`), read on
        `device`; none for most families."""
        return {}

    def load_heads(self, backbone) -> dict[str, Any]:
        """Heads by name; each maps hidden states [rows, hidden] to outputs [rows, ...]. A head with `on_device` true
        keeps its outputs on the device, for a family that reads them there again in `finish` (its class says so too:
        `on_device`)."""
        raise NotImplementedError

    def plan(self, request, **options) -> Plan:
        """The request as a Plan: the state's tokens as the prefix, one suffix per question and the reads of each.
        Runs on a CPU thread, often several at once (`for_thread`); raise ValueError to refuse the request (the
        server answers 422 with the message)."""
        raise NotImplementedError

    def follow_up(self, request, plan: Plan, outputs: Sequence[Sequence[Any]], **options) -> Plan | None:
        """A further plan that depends on this plan's outputs (a second read of the questions the model is unsure
        about), or None. The runtime runs it and asks again; `finish` gets the last plan and its outputs, so a family
        carries what it needs from earlier rounds in that plan's `data`."""
        return None

    def finish(self, request, plan: Plan, outputs: Sequence[Sequence[Any]], **options):
        """`outputs[b][r]` is the head output of read r of branch b: one row per position, as lists (a tensor of
        those rows on the device for a head with `on_device`)."""
        raise NotImplementedError


def media_bytes(ref: str, what: str = "image") -> bytes:
    """The bytes of a base64 data URL or bare base64 string; ValueError (a 422) when it is not base64 or is larger than
    `settings.max_media_bytes`."""
    from .. import settings

    s = ref.split(",", 1)[1] if ref.startswith("data:") else ref
    if len(s) // 4 * 3 > settings.max_media_bytes:
        raise ValueError(f"{what} is larger than {settings.max_media_bytes / 2 ** 20:g} MiB")
    try:
        return base64.b64decode(s)
    except (binascii.Error, ValueError):
        raise ValueError(f"{what} is not valid base64") from None


def check_limits(family: Format, request) -> None:
    """Refuses a request with a question of a type the family does not answer, a choice or a score larger than it reads,
    or something in a field the family does not read, when it says which it does (`Format.inputs`): a picture under
    another name would be left out, and the answer given without it."""
    served = getattr(family, "question_types", Format.question_types)   # a family written before typed questions
    for name, q in request.questions.items():
        kind = "multiple" if q.type == "choice" and getattr(q, "multiple", False) else q.type
        if kind not in served:
            what = 'a choice with "multiple": true' if kind == "multiple" else f"{kind!r} questions"
            raise ValueError(f"question {name!r}: the {getattr(family, 'name', '')} family does not answer {what}")
    for q in request.questions.values():
        if q.type == "choice" and len(q.criteria) > family.max_choice_options:
            raise ValueError(f"choice question has {len(q.criteria)} options, maximum is {family.max_choice_options}")
        if q.type == "score" and len(q.criteria) > family.max_score_levels:
            raise ValueError(f"score question has {len(q.criteria)} levels, maximum is {family.max_score_levels}")
    reads = getattr(family, "inputs", None)
    for field, value in request.model_extra.items() if reads is not None else ():
        if value and field not in reads and field in (*INPUTS, *MISNAMED):   # an empty one gives nothing
            shown = field.startswith(("media", "image", "video"))   # a picture or a clip: where this family takes them
            place = next((f", pictures go {p}" for f, p in PICTURES_GO.items() if shown and f in reads), "")
            raise ValueError(f"{field}: {family.name} does not read it{place}")

# SPDX-License-Identifier: Apache-2.0
