"""`flide run` and `flide verify` from their command lines to their results, on the CPU, with a family made as
Vela 3 is: it runs from a folder it lays out from two (Format.run_dir), and LoRA adapters answer some of its questions, a
part of the plan for each (Plan.also)."""
import argparse
import dataclasses
import json
import re
import time
from pathlib import Path

import pytest
import torch
from test_plan_adapters import LORA, PROJ, SCALE, OneProjection, want

from flide import backbones, formats, lora, settings, verify
from flide.formats.answers import make_noul
from flide.formats.base import Format, Plan, Read
from flide.formats.schema import SystemOneResponse, Usage
from flide.runtime import offline


@backbones.register
class AnyToken(OneProjection):
    model_types = ("any_token",)

    def forward(self, batch, pad_to=None):
        batch.input_ids %= 32   # its table's rows: an engine warms up on tokens of its own
        return {k: h.round(decimals=4) for k, h in super().forward(batch, pad_to).items()}   # the same bits in any round


@formats.register("two_folders")
class TwoFolders(Format):
    """A question is a letter, and its instructions name its adapter. `way`: how those of a request are read, "apart" (each a
    branch), "leaks" (each hears the last one's letter too) or "together" (one branch for those of an adapter)."""

    name = "two_folders"
    way = "apart"

    @classmethod
    def run_dir(cls, model_dir):
        src = Path(model_dir)

        def also(folder):
            time.sleep(1)   # as a copy of an adapter takes: whoever comes meanwhile would make a folder too
            with (src / "laid_out").open("a") as f:
                f.write("once.")

        files = {"config.json": src / "config.json", "scale": src.parent / "base" / "scale"}
        return str(settings.linked("two_folders", files=files, also=also))

    def __init__(self, model_dir, **options):
        self.scale = float((Path(model_dir) / "scale").read_text())

    def adapters(self, device):
        return {n: lora.Adapter.of({PROJ: pair}, SCALE) for n, pair in LORA.items()}

    def load_heads(self, backbone):
        return {}

    def plan(self, request, **options):
        """`data`: the letters each branch answers, the branches in the order of their adapters."""
        by_adapter = {}
        for name, q in request.questions.items():
            by_adapter.setdefault(q.instructions, []).append(name)
        if self.way == "together":
            by_adapter = {a: ["".join(names)] for a, names in by_adapter.items()}
        heard = list(request.questions)[-1] if self.way == "leaks" else ""
        first, *also = [Plan([1, 2], [[ord(c) for c in names + heard] for names in branches], (Read(None),), adapter=a)
                        for a, branches in by_adapter.items()]
        return dataclasses.replace(first, data=[names for branches in by_adapter.values() for names in branches], also=also)

    def finish(self, request, plan, outputs, **options):
        p = {n: torch.tensor(out[0][0][0] * self.scale).sigmoid().item()
             for names, out in zip(plan.data, outputs) for n in names}
        return SystemOneResponse(model="", answers={n: make_noul(p[n]) for n in request.questions},
                                 usage=Usage(input_tokens=plan.tokens, output_tokens=len(p))), {}


ONE = {"a": "one", "d": "one"}                # one adapter for both
PARTS = {"c": "one", "m": None, "e": "one"}   # in two parts, their branches c, e, m


@pytest.fixture
def files(tmp_path, monkeypatch):
    """A checkpoint, its base beside it, and a file of two requests."""
    monkeypatch.setenv("FLIDE_CACHE", str(tmp_path / "cache"))
    (tmp_path / "model").mkdir()
    (tmp_path / "model" / "config.json").write_text('{"model_type": "any_token", "hidden_size": 4, "num_hidden_layers": 1}')
    (tmp_path / "base").mkdir()
    (tmp_path / "base" / "scale").write_text("2")
    (tmp_path / "rows").write_text("".join(json.dumps({"state": "s", "questions": {
        n: {"type": "noul", "instructions": a} for n, a in asked.items()}}) + "\n" for asked in (ONE, PARTS)))
    return tmp_path


def command(module, *args):
    parser = argparse.ArgumentParser()
    module.add_parser(parser.add_subparsers())
    ns = parser.parse_args([*map(str, args), "--format", "two_folders", "--device", "cpu"])
    ns.func(ns)


@pytest.mark.parametrize("block", [20000, 0])
def test_a_run_plans_from_the_folder_the_family_lays_out(files, block):
    """Its rows planned as they are read, and all at once; the folder is made once, not by each planning worker."""
    command(offline, "run", "--model", files / "model", "--rows", files / "rows", "--out", files / "out", "--workers", 2,
            "--stream-block", block)
    rows = [json.loads(line) for line in (files / "out" / "results.jsonl").read_text().splitlines()]
    assert [r["status"] for r in rows] == ["ok", "ok"], rows
    for row, asked in zip(rows, (ONE, PARTS)):
        for n, a in asked.items():
            p = torch.sigmoid(2 * want(ord(n) % 32, a)[0]).item()
            assert row["response"]["answers"][n]["noul"] == pytest.approx(p, abs=1e-3)
    assert (files / "model" / "laid_out").read_text() == "once."


@pytest.mark.parametrize("way, line", [
    ("apart", r"PASS  5 questions against each asked alone: largest probability gap 0\.00e\+00, 5/5 top answers kept, "
              r"2/2 the same bits"),
    ("leaks", r"FAIL  5 questions against each asked alone: largest probability gap 9\.\d+e-01, 3/5 top answers kept, "
              r"1/2 the same bits"),
    ("together", "skip  this family reads the questions of a request together")])
def test_verify_compares_the_questions_of_a_plan_in_parts(files, monkeypatch, capsys, way, line):
    """By their answers, which have names; by bits only where the plan is one part, its branches the questions in order."""
    monkeypatch.setattr(TwoFolders, "way", way)
    try:
        command(verify, "verify", "--model", files / "model", "--requests", files / "rows")
        ended = 0
    except SystemExit as stop:
        ended = stop.code
    fork, = [x for x in capsys.readouterr().out.splitlines() if x.startswith("fork")]
    assert re.fullmatch(r"fork     " + line, fork), fork
    assert ended == ("FAIL" in line)


@pytest.mark.parametrize("block", [20000, 0])
def test_a_text_cut_inside_a_character_is_its_rows_error(files, block):
    """Half of an emoji in a row's request is that row's error, in its id it is written back; the run goes on."""
    asked = {"a": {"type": "noul", "instructions": "one"}}
    rows = [{"id": "cut \ud83d", "state": "s", "questions": asked}, {"id": 1, "state": "cut \ud83d", "questions": asked},
            {"id": 2, "state": "s", "questions": {"cut \ud83d": asked["a"]}}, {"id": 3, "state": "s", "questions": asked}]
    (files / "rows").write_text("".join(json.dumps(r) + "\n" for r in rows))
    command(offline, "run", "--model", files / "model", "--rows", files / "rows", "--out", files / "out", "--workers", 1,
            "--stream-block", block)
    got = [json.loads(line) for line in (files / "out" / "results.jsonl").read_text().splitlines()]
    assert [(r["id"], r["status"]) for r in got] == [("cut \ud83d", "ok"), (1, "error"), (2, "error"), (3, "ok")]
    assert all("half of a character" in r["error"] for r in got[1:3])

# SPDX-License-Identifier: Apache-2.0
