"""A checkpoint that no family claims is read as a chat model, unless its files mark a decision model (a readout head,
its own decision configuration, decision keys in config.json): that one is refused with what marks it, and
--format next_token still reads it as a chat model. Of a family and one made from it that both claim a checkpoint, the
latter reads it."""
import json
from pathlib import Path
from unittest.mock import patch

import pytest

from flide import formats
from flide.formats.base import Format
from flide.formats.checkpoint import model_config
from flide.formats.template import Template

CHAT = {"model_type": "qwen3", "hidden_size": 64, "num_hidden_layers": 2, "num_attention_heads": 4,
        "num_key_value_heads": 2, "intermediate_size": 128, "vocab_size": 256}


def _dir(tmp_path, name, config=CHAT, files=()):
    d = tmp_path / name
    d.mkdir()
    (d / "config.json").write_text(json.dumps(config))
    for f in files:
        (d / f).write_bytes(b"")
    return str(d)


def test_a_chat_model_falls_back_to_next_token(tmp_path):
    d = _dir(tmp_path, "chat")
    assert formats.decision_marks(d) == []
    assert formats.detect(d, model_config(d)).name == "next_token"


@pytest.mark.parametrize("files, config, mark", [
    (("head.pt",), CHAT, "head.pt"),
    (("readout.safetensors",), CHAT, "readout.safetensors"),
    (("decider_config.json",), CHAT, "decider_config.json"),
    ((), {**CHAT, "jev_soft_choice": True}, "config.json jev_soft_choice"),
    ((), {**CHAT, "text_config": {"decision_attention_direction": "both"}}, "config.json decision_attention_direction"),
])
def test_a_decision_model_no_family_reads_is_refused(tmp_path, files, config, mark):
    d = _dir(tmp_path, "dm", config, files)
    assert mark in formats.decision_marks(d)
    with pytest.raises(ValueError, match="mark a decision model") as e:
        formats.detect(d, model_config(d))
    assert mark in str(e.value) and "--format next_token" in str(e.value) and "flide-contrib" in str(e.value)
    assert formats.detect(d, model_config(d), "next_token").name == "next_token"


def test_a_decision_config_no_family_reads_names_the_contrib_package(tmp_path):
    d = _dir(tmp_path, "dc", files=("readout.safetensors",))
    (tmp_path / "dc" / "decision_config.json").write_text(json.dumps({"attention_mode": "noncausal_full_attention"}))
    with pytest.raises(ValueError, match="no installed format serves") as e:
        formats.detect(d, model_config(d))
    assert "pip install flide-contrib" in str(e.value)


def test_a_decision_file_in_a_subdirectory_does_not_count(tmp_path):
    d = _dir(tmp_path, "sub")
    (tmp_path / "sub" / "eval").mkdir()
    (tmp_path / "sub" / "eval" / "head.pt").write_bytes(b"")
    assert formats.decision_marks(d) == []


def test_a_family_made_from_another_reads_what_both_claim(tmp_path):
    """Whatever stands between them; one that does not claim the checkpoint is passed over. A shipped configuration's
    checkpoint stays with it (template), as other families are written with that one."""
    def claims(*kinds):
        return classmethod(lambda cls, model_dir, config, dc: (Path(model_dir) / "kind").is_file()
                           and (Path(model_dir) / "kind").read_text() in kinds)

    class First(Format):
        detect = claims("first", "second", "third")

    class Apart(First):
        detect = claims("apart")

    class Second(First):
        detect = claims("second", "third")

    class Third(Second):
        detect = claims("third")

    class Shipped(Template):
        detect = claims("shipped")

    for cls in (First, Apart, Second, Third, Shipped):
        formats.register(f"test_{cls.__name__.lower()}")(cls)
    for kind, name in (("first", "test_first"), ("second", "test_second"), ("third", "test_third"), ("apart", "test_apart"),
                       ("shipped", "template")):
        d = _dir(tmp_path, kind)
        (Path(d) / "kind").write_text(kind)
        with patch("flide.formats.template.known", lambda model_dir, dc: {} if kind == "shipped" else None):
            assert formats.detect(d, model_config(d)).name == name

# SPDX-License-Identifier: Apache-2.0
