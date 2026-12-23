"""The Nemotron Decision family (plugins/nemotron): the checkpoint goes to this family and not to the causal decision
family, both layouts read the same ids (the state once and each question after it, or each question with the state),
a request picks its layout as vLLM's read_kwargs do, the answers are the softmax of the codes' logits rounded to
bfloat16, and the release's refusals hold. CPU only; the release's small files come from the local Hub cache."""
import json
import shutil
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")
pytest.importorskip("flide_nemotron")   # registers the family where it is installed

REPO = "nvidia/NVIDIA-Nemotron-3.5-Decision-8B-BF16"
FILES = ["config.json", "decision.json", "decision_template.jinja", "tokenizer.json", "tokenizer_config.json",
         "special_tokens_map.json"]
SHARED, OWN = "state_sees_no_questions", "state_sees_own_question"
REQUEST = {"state": {"ticket": "My order arrived broken, I want my money back.", "tier": "gold"},
           "questions": {"refund": {"type": "noul", "instructions": "Does the customer ask for a refund?"},
                         "tone": {"type": "choice", "instructions": "What is the tone?",
                                  "criteria": {"calm": "Polite", "angry": "Upset", "sad": None}},
                         "urgency": {"type": "score", "instructions": "How urgent is it?",
                                     "criteria": ["Can wait", "Today", "Now"]}}}


@pytest.fixture(scope="module")
def model_dir(tmp_path_factory):
    from huggingface_hub import snapshot_download

    try:
        snap = Path(snapshot_download(REPO, local_files_only=True, allow_patterns=FILES))
    except Exception:
        snap = None
    if snap is None or not all((snap / f).is_file() for f in FILES):
        pytest.skip(f"{REPO}'s small files are not in the local Hub cache")
    d = tmp_path_factory.mktemp("nemotron")
    for f in FILES:
        shutil.copy(snap / f, d / f)
    return d


def family(model_dir, **options):
    from flide_nemotron import Nemotron

    return Nemotron(str(model_dir), **options)


def request(base=REQUEST, **fields):
    from flide.formats.schema import SystemOneRequest

    return SystemOneRequest.model_validate({**base, **fields})


@pytest.mark.parametrize("config, nemotron, decision", [
    ({"architectures": ["NemotronForDecision"], "model_type": "ministral3", "is_causal": False}, True, False),
    ({"architectures": ["Qwen3ForCausalLM"], "model_type": "qwen3"}, False, True),
    ({"architectures": ["Other"], "text_config": {"model_type": "x", "is_causal": False}}, False, False),
])
def test_who_claims_a_decision_checkpoint(tmp_path, config, nemotron, decision):
    from flide.formats.decision import Decision
    from flide_nemotron import Nemotron

    (tmp_path / "decision.json").write_text("{}")
    (tmp_path / "config.json").write_text(json.dumps(config))
    assert Nemotron.detect(str(tmp_path), None, None) is nemotron
    assert Decision.detect(str(tmp_path), None, None) is decision


def test_the_release_is_served_by_this_family(model_dir):
    from flide import formats
    from flide.formats.checkpoint import model_config

    assert formats.detect(str(model_dir), model_config(str(model_dir))).name == "nemotron"


def test_both_layouts_read_the_same_ids(model_dir):
    fam = family(model_dir)
    shared, own = fam.plan(request()), family(model_dir, layout=OWN).plan(request())
    assert shared.prefix[-1] == fam.state_end and fam.state_end not in shared.prefix[:-1]
    assert all(s[-1] == fam.readout and s.count(fam.readout) == 1 for s in shared.suffixes)
    assert list(own.prefix) == [] and own.suffixes == [list(shared.prefix) + s for s in shared.suffixes]
    assert shared.attention == own.attention == "blocks"
    assert [d[0] for d in shared.data] == list(REQUEST["questions"]) and own.data == shared.data
    text = fam.tokenizer.decode(shared.prefix + shared.suffixes[0])
    assert '{"state": {"ticket": "My order arrived broken, I want my money back.", "tier": "gold"}' in text
    assert '"question": "Does the customer ask for a refund?"' in text


@pytest.mark.parametrize("name, shared", [(SHARED, True), ("throughput", True), (OWN, False), ("accuracy", False)])
def test_a_request_picks_its_layout(model_dir, name, shared):
    for default in (SHARED, OWN):
        plan = family(model_dir, layout=default).plan(request(read_kwargs={"decision_attention_layout": name}))
        assert bool(plan.prefix) is shared


@pytest.mark.parametrize("options, fields", [
    ({"layout": "state_sees_all_questions"}, {}),
    ({}, {"read_kwargs": {"decision_attention_layout": "state_sees_all_questions"}}),
    ({}, {"read_kwargs": {"decision_attention_layout": SHARED, "temperature": 2}}),
    ({}, {"read_kwargs": "accuracy"}),
])
def test_unknown_layouts_are_refused(model_dir, options, fields):
    with pytest.raises(ValueError):
        family(model_dir, **options).plan(request(**fields))


def test_answers_are_the_codes_bfloat16_softmax(model_dir):
    fam = family(model_dir)
    plan = fam.plan(request())
    g = torch.Generator().manual_seed(0)
    rows = [torch.randn(1, len(fam.row_ids), generator=g) * 3 for _ in plan.suffixes]
    resp, meta = fam.finish(request(), plan, [[r] for r in rows])
    assert meta["layout"] == SHARED and meta["branches"] == 3 and meta["prefix_tokens"] == len(plan.prefix)
    for (name, kind, options), r in zip(plan.data, rows):
        z = r[0, fam.rows[kind][:len(options)]].to(torch.bfloat16).float() / fam.temperature[kind]
        want = torch.softmax(z, -1).tolist()
        a = resp.answers[name].model_dump()
        got = [1 - a["noul"], a["noul"]] if kind == "noul" else list(a["probabilities"].values())
        assert got == pytest.approx(want, abs=2e-6), name
    assert resp.answers["tone"].choice in ("calm", "angry", "sad")
    assert resp.answers["urgency"].legend == {"0": "Can wait", "1": "Today", "2": "Now"}


def _question(**q):
    return {"state": "s", "questions": {"q": {"type": "noul", "instructions": "Is it?", **q}}}


@pytest.mark.parametrize("body", [
    {"state": "s", "questions": {}},
    {"questions": {"q": {"type": "noul", "instructions": "Is it?"}}},
    _question(type="choice", criteria={"only": "one"}),
    _question(type="score", criteria=["one level"]),
    _question(criteria={"maybe": "?"}),
    _question(extra=1),
    {"state": "s", "questions": {"q": {"type": "noul"}}},
    {**_question(), "assets": {"a": 1}},
    {**_question(), "other": 1},
    {**_question(), "images": ["data:image/png;base64,AAAA"]},
    {"state": {"x": float("nan")}, "questions": {"q": {"type": "noul", "instructions": "Is it?"}}},
    {"state": "s", "questions": {f"q{i}": {"type": "noul", "instructions": "?"} for i in range(513)}},
])
def test_the_release_refusals_hold(model_dir, body):
    from pydantic import ValidationError

    with pytest.raises((ValueError, ValidationError)):
        family(model_dir).plan(request(body))


def test_empty_media_and_assets_are_none(model_dir):
    fam = family(model_dir)
    plain = fam.plan(request())
    assert fam.plan(request(images=[], assets={})).suffixes == plain.suffixes

# SPDX-License-Identifier: Apache-2.0
