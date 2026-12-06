"""Media inside branches (formats.base.Plan.branch_media) on the CPU: a shared text prefix, one branch per clip whose
placeholder rows the backbone's embed_media fills. The stream rows pack and the flat staging find for the spans, the
media following their branches through scheduling and merging, and the answers equal to a hand-computed fold with the
media in place, merged or not."""
import pytest
import torch

from flide import backbones, formats, settings
from flide.backbones.base import Backbone
from flide.backbones.pack import Job, pack
from flide.formats.base import Format, Plan, Read, rooted
from flide.formats.schema import SystemOneRequest
from flide.runtime import merge, schedule
from flide.runtime.engine import Engine

PLACEHOLDER = 0


@backbones.register
class MediaFold(Backbone):
    """A token's input is its id, or for a media row the value embed_media gives it; a prefix token's state is the
    one before it times 1.0001 plus its input, a branch token's folds on from its prefix's last state."""

    model_types = ("media_fold",)
    branch_media = True
    embedded: list = []

    @classmethod
    def load(cls, model_dir, device="cuda:0", dtype="bfloat16", **options):
        b = cls()
        b.device, b.dtype, b.num_layers = torch.device(device), torch.float32, 2
        return b

    def embed_media(self, values):
        type(self).embedded.append(len(values))
        return torch.tensor([x for v in values for x in v["clip"]], dtype=torch.float32)[:, None]

    def forward(self, batch, pad_to=None):
        e = batch.input_ids.to(torch.float32)[:, None].clone()
        if batch.media_rows is not None:
            e.index_copy_(0, batch.media_rows, self.embed_media(batch.media))
        e = e[:, 0].tolist()
        job, br = batch.job.tolist(), batch.branch.tolist()
        state, last, h = {}, {}, [0.0] * len(e)
        for r in range(len(e)):
            key = job[r] if br[r] == -1 else ("branch", br[r])
            prev = state.get(key, last.get(job[r], 0.0) if br[r] != -1 else 0.0)
            h[r] = state[key] = prev * 1.0001 + e[r]
            if br[r] == -1:
                last[job[r]] = h[r]
        return {layer: torch.tensor([[h[r]] for r in rows.tolist()]) for layer, rows in batch.reads.items()}


@backbones.register
class TextFold(MediaFold):
    model_types = ("text_fold",)
    branch_media = False


@formats.register("media_family")
class MediaFamily(Format):
    """The state's tokens as the prefix; each question a branch of its clip's placeholders and its own tokens, read at
    its last token."""

    name = "media_family"

    def __init__(self, model_dir, **options):
        pass

    def load_heads(self, backbone):
        return {"h": lambda h: h}

    def plan(self, request, **options):
        suffixes, media = [], []
        for q in request.questions.values():
            clip = [float(x) for x in q.clip]
            tail = [int(t) for t in q.instructions.split()]
            suffixes.append([5] + [PLACEHOLDER] * len(clip) + tail)
            media.append(((((1, len(clip)),), {"clip": clip})) if clip else None)
        return Plan(list(request.state), suffixes, (Read("h"),), branch_media=media)

    def finish(self, request, plan, outputs, **options):
        return {}, {}


def fold(prefix, branch, clip):
    """The hidden state at a branch's last token, by hand."""
    s = 0.0
    for t in prefix:
        s = s * 1.0001 + t
    inputs = [5] + list(clip) + branch[1 + len(clip):]
    for x in inputs:
        s = s * 1.0001 + x
    return s


def request(state, *questions):
    return SystemOneRequest.model_validate(
        {"state": state, "questions": {f"q{i}": {"type": "noul", "instructions": " ".join(map(str, tail)), "clip": clip}
                                       for i, (clip, tail) in enumerate(questions)}})


@pytest.fixture(scope="module")
def models(tmp_path_factory):
    out = {}
    for kind in ("media_fold", "text_fold"):
        d = tmp_path_factory.mktemp(kind)
        (d / "config.json").write_text(f'{{"model_type": "{kind}", "hidden_size": 1, "num_hidden_layers": 2}}')
        out[kind] = str(d)
    return out


def test_pack_puts_media_rows_where_the_spans_are():
    clip = {"clip": [0.5, 0.25]}
    jobs = [Job([1, 2, 3], [[7, 0, 0, 8], [9]], [(Read("h"),), (Read("h"),)], media=[(((1, 2),), clip), None]),
            Job([4], [[0, 6]], [(Read("h"),)], media=[(((0, 1),), {"clip": [2.0]})])]
    b = pack(jobs, "cpu")
    # stream: prefixes 0-2, 3; branch 0 of job 0 at 4-7, branch 1 at 8, branch 0 of job 1 at 9 and 10
    assert b.media_rows.tolist() == [5, 6, 9]
    assert b.media == [clip, {"clip": [2.0]}]
    assert pack([Job([1], [[2]], [(Read("h"),)])], "cpu").media_rows is None


@pytest.mark.parametrize("spans", [((3, 2),), ((-1, 1),), ((0, 0),)])
def test_pack_refuses_spans_outside_their_branch(spans):
    with pytest.raises(ValueError, match="outside a branch"):
        pack([Job([1], [[0, 0, 0, 0]], [(Read("h"),)], media=[(spans, {"clip": [1.0]})])], "cpu")


def test_schedule_keeps_media_with_their_branches():
    media = [(((0, 1),), {"clip": [float(b)]}) if b % 2 else None for b in range(6)]
    plan = Plan([1, 2], [[0, 3]] * 6, (Read("h"),), branch_media=media)
    pieces = schedule.split_plan(0, plan, budget=6)
    assert len(pieces) > 1
    for piece in pieces:
        assert piece.job.media == [media[b] for b in piece.branches]
    with pytest.raises(ValueError, match="needs a prefix"):
        schedule.split_plan(0, Plan([], [[0, 3]], (Read("h"),), branch_media=media[:1]), budget=6)


def test_merge_carries_media_along():
    a = Plan([1, 2], [[0, 3], [4]], (Read("h"),), branch_media=[(((0, 1),), {"clip": [1.0]}), None])
    b = Plan([1, 2], [[7]], (Read("h"),))
    c = Plan([1, 2], [[0, 9]], (Read("h"),), branch_media=[(((0, 1),), {"clip": [3.0]})])
    groups = merge.group([a, b, c])
    assert len(groups) == 1
    merged, parts = groups[0]
    assert merged.suffixes == [[0, 3], [4], [7], [0, 9]]
    assert merged.branch_media == [a.branch_media[0], None, None, c.branch_media[0]]
    assert parts == [(0, 2), (1, 1), (2, 1)]
    assert merge.group([b, Plan([1, 2], [[8]], (Read("h"),))])[0][0].branch_media is None


def test_rooted_leaves_branch_media_alone():
    plan = Plan([], [[1, 2, 0], [1, 2, 0]], (Read("h"),), branch_media=[(((2, 1),), {"clip": [1.0]})] * 2)
    assert rooted(plan) is plan


@pytest.mark.parametrize("invariant", [False, True])
def test_engine_answers_with_media_in_place(models, invariant, monkeypatch):
    monkeypatch.setattr(settings, "batch_invariant", invariant)
    eng = Engine(models["media_fold"], format="media_family", device="cpu", capture=False)
    state = [3, 1, 4, 1, 5]
    reqs = [request(state, ([0.5, -1.5], [8, 9]), ([], [2])), request(state, ([7.0], [6])),
            request([2, 7], ([1.25, 2.5, 3.75], [1]))]
    plans = [eng.format.plan(r) for r in reqs]
    want = [[fold(p.prefix, s, (m or [None, {"clip": []}])[1]["clip"]) for s, m in zip(p.suffixes, p.branch_media)]
            for p in plans]
    out, _ = eng.run_plans(plans)
    got = [[pytest.approx(b[0][0][0], rel=1e-6) for b in o] for o in out]
    assert got == want
    alone = [eng.run_plans([eng.format.plan(r)])[0][0] for r in reqs]
    assert alone == out   # merged (batch-invariant) or not, every plan's branches get the same numbers


def test_backbone_without_branch_media_refuses(models):
    eng = Engine(models["text_fold"], format="media_family", device="cpu", capture=False)
    with pytest.raises(ValueError, match="does not take media inside branches"):
        eng.run_plans([eng.format.plan(request([1, 2], ([0.5], [3])))])
    assert Backbone.branch_media is False

# SPDX-License-Identifier: Apache-2.0
