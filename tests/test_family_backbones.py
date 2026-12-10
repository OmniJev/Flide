"""The OneJev format runs every Qwen3.5, Qwen4 and Gemma 4 model type the template format runs, and leaves a checkpoint
whose attention overrides it cannot read to the other families."""
import json
from types import SimpleNamespace

import pytest

from flide import formats

pytest.importorskip("flide_onejev")   # registers the family where it is installed


def test_onejev_runs_what_the_template_runs():
    template = formats.get("template")
    family = formats.get("onejev")
    kinds = [t for t in template.backbones if t.startswith(("qwen3_5", "qwen4", "gemma4"))]
    assert set(kinds) <= set(family.backbones), sorted(set(kinds) - set(family.backbones))


def test_other_overrides_are_not_claimed(tmp_path):
    # T-Decision-1-9B's and -27B's config.json: full attention both ways in a vocabulary of its own
    overrides = {"attention": {"full_attention": "full_bidirectional", "linear_attention": "causal"}}
    (tmp_path / "config.json").write_text(json.dumps({"model_type": "qwen3_5_text", "modeling_overrides": overrides}))
    family = formats.get("onejev")
    assert family.detect(str(tmp_path), SimpleNamespace(model_type="qwen3_5_text"), None) is False


@pytest.mark.parametrize("parts, claimed", [
    (("models--OmniJev--OneJev1.6-0.8B", "snapshots", "abc"), True),   # the repository's own name
    (("omnijev_08b_v2",), True),                                         # a local folder named for it
    (("onejev", "ckpt", "final"), True),
    (("models--OmniJev--PlayJev-0.8B", "snapshots", "abc"), False),     # another model of the same organization
])
def test_name_hint_is_the_checkpoint_not_the_organization(tmp_path, parts, claimed):
    d = tmp_path.joinpath(*parts)
    d.mkdir(parents=True)
    (d / "config.json").write_text(json.dumps({"model_type": "qwen3_5"}))
    family = formats.get("onejev")
    assert family.detect(str(d), SimpleNamespace(model_type="qwen3_5"), None) is claimed

# SPDX-License-Identifier: Apache-2.0
