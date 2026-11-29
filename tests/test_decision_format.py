"""The decision family (formats/decision.py) on transformers' own decision config: its prompts are transformers'
tokens (prepare_inputs) read at transformers' positions, and its answers are what transformers' logits give, with the
config's labels and temperatures, for the generic prompt and for a template that reads every question in one prompt
at its marks. The engine runs where MLX installs (its CPU backend off a Mac); a small random Qwen3.5 with the real
Qwen3.5 tokenizer from the local Hub cache."""
import json
import math
import shutil
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")
pytest.importorskip("transformers.decision")

REQUEST = {"state": {"customer": "Lena", "message": "I was charged twice for my order and want my money back today."},
           "questions": {"refund": {"type": "noul", "instructions": "Does the customer ask for a refund?"},
                         "spam": {"type": "noul", "instructions": "Is this spam?",
                                  "criteria": {"true": "Unsolicited ads", "false": "A real message"}},
                         "tone": {"type": "choice", "instructions": "What is the tone?",
                                  "criteria": {"calm": "Polite", "angry": None, "sad": "Upset, not angry"}},
                         "urgency": {"type": "score", "instructions": "How urgent is it?",
                                     "criteria": ["Can wait", "This week", "Today", "Now"]}}}

ONE_PROMPT = ("{{- '<|im_start|>user\\n' ~ (state|tojson) ~ '<|im_end|>\\n<|im_start|>assistant\\n' -}}"
              "{%- for q in questions -%}{{- q.instructions ~ ' ' ~ q.labels|join('/') ~ ': ' -}}<|mark|>{{- '\\n' -}}"
              "{%- endfor -%}")


@pytest.fixture(scope="module")
def checkpoint(tmp_path_factory):
    from huggingface_hub import snapshot_download
    from transformers import Qwen3_5ForCausalLM, Qwen3_5TextConfig

    try:
        tok = snapshot_download("Qwen/Qwen3.5-0.8B", local_files_only=True,
                                allow_patterns=["tokenizer*", "chat_template.jinja", "vocab.json", "merges.txt"])
    except Exception:
        pytest.skip("Qwen/Qwen3.5-0.8B's tokenizer is not in the local Hub cache")
    cfg = Qwen3_5TextConfig(
        vocab_size=248320, hidden_size=64, intermediate_size=128, num_hidden_layers=4, num_attention_heads=2,
        num_key_value_heads=1, head_dim=32, linear_num_key_heads=1, linear_num_value_heads=2, linear_key_head_dim=32,
        linear_value_head_dim=32, linear_conv_kernel_dim=4,
        layer_types=["linear_attention", "linear_attention", "linear_attention", "full_attention"],
        rope_parameters={"rope_type": "default", "rope_theta": 10000000.0, "partial_rotary_factor": 0.25,
                         "mrope_section": [2, 1, 1]},
        tie_word_embeddings=True)
    torch.manual_seed(2)
    model = Qwen3_5ForCausalLM(cfg).float().eval()
    with torch.no_grad():
        for p in model.parameters():
            p.add_(0.05 * torch.randn_like(p))
    d = tmp_path_factory.mktemp("decision")
    model.save_pretrained(d)
    for f in Path(tok).iterdir():   # the tokenizer's files only
        if f.name.startswith("tokenizer") or f.name in ("chat_template.jinja", "vocab.json", "merges.txt"):
            shutil.copy(f, d / f.name)
    return d, model


def _with(d: Path, config: dict, template: str | None):
    (d / "decision.json").write_text(json.dumps(config))
    t = d / "decision_template.jinja"
    if template is None:
        t.unlink(missing_ok=True)
    else:
        t.write_text(template)
    return str(d)


def _reference(model_dir, model):
    """transformers' answers' probabilities: its prompts, its logits at its marks, the config's labels and temperature."""
    from transformers import AutoTokenizer
    from transformers.decision import DecisionConfig, label_token_ids, prepare_inputs

    cfg = DecisionConfig.from_pretrained(model_dir)
    tok = AutoTokenizer.from_pretrained(model_dir)
    out = {}
    for inputs, group in prepare_inputs(cfg, REQUEST, tok):
        with torch.no_grad():
            logits = model(input_ids=inputs["input_ids"]).logits[0]
        for m, q in zip(inputs["marks"].tolist(), group):
            ids = label_token_ids(tok, tuple(q.labels))
            z = [logits[m - 1, i].item() / cfg.temperature.get(q.type, 1.0) for i in ids]
            top = max(z)
            w = [math.exp(x - top) for x in z]
            out[q.name] = dict(zip(q.options, [x / sum(w) for x in w]))
    return out


@pytest.mark.parametrize("template", [None, ONE_PROMPT])
def test_plans_are_transformers_tokens(checkpoint, template):
    from transformers import AutoTokenizer
    from transformers.decision import DecisionConfig, prepare_inputs

    from flide import formats
    from flide.formats.checkpoint import model_config
    from flide.formats.schema import SystemOneRequest

    d, _ = checkpoint
    md = _with(d, {"labels": {"noul": ["Yes", "No"]}, "temperature": {"choice": 1.5}}, template)
    fam = formats.detect(md, model_config(md))
    assert fam.name == "decision"
    plan = fam(md).plan(SystemOneRequest.model_validate(REQUEST))
    want = prepare_inputs(DecisionConfig.from_pretrained(md), REQUEST, AutoTokenizer.from_pretrained(md))
    assert [s for s in plan.suffixes] == [p[0]["input_ids"][0].tolist() for p in want]
    for b, (inputs, _) in enumerate(want):
        n = len(plan.suffixes[b])
        assert [n + p for p in plan.branch_reads(b)[0].positions] == [m - 1 for m in inputs["marks"].tolist()]


@pytest.mark.parametrize("template", [None, ONE_PROMPT])
def test_answers_are_transformers_answers(checkpoint, template):
    pytest.importorskip("mlx.core")
    from flide.formats.schema import SystemOneRequest
    from flide.runtime.engine import Engine

    d, model = checkpoint
    md = _with(d, {"temperature": {"noul": 0.7, "choice": 1.5, "score": 2.0}}, template)
    eng = Engine(md, device="mlx", dtype="float32")
    assert eng.format.name == "decision"
    resp, _ = eng.decide(SystemOneRequest.model_validate(REQUEST))
    want = _reference(md, model)
    for name, a in resp.answers.items():
        a = a.model_dump()
        got = {"true": a["noul"], "false": 1 - a["noul"]} if a["type"] == "noul" else a["probabilities"]
        for k, p in want[name].items():
            assert abs(got[k] - p) < 2e-5, (name, k, got[k], p)


def test_a_decision_head_is_not_this_family(checkpoint):
    from flide.formats.decision import Decision

    d, _ = checkpoint
    md = _with(d, {}, None)
    assert Decision.detect(md, None, None)
    (d / "head.safetensors").write_bytes(b"")
    try:
        assert not Decision.detect(md, None, None)
    finally:
        (d / "head.safetensors").unlink()

# SPDX-License-Identifier: Apache-2.0
