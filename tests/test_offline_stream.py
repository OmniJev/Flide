"""flide run reads its rows as it goes and plans at most --max-pending of them ahead, in input order, on the CPU."""
import gzip
import json
import threading

import pytest

from flide.runtime import offline


def _write(path, rows, blanks=False):
    lines = []
    for r in rows:
        lines.append(json.dumps(r))
        if blanks:
            lines.append("")
    data = "\n".join(lines) + "\n"
    if str(path).endswith(".gz"):
        with gzip.open(path, "wt") as f:
            f.write(data)
    else:
        path.write_text(data)


@pytest.mark.parametrize("every,limit", [(1, None), (3, None), (1, 7), (2, 5), (4, 100)])
def test_counts_match_rows(tmp_path, every, limit):
    a, b = tmp_path / "a.jsonl", tmp_path / "b.jsonl.gz"
    _write(a, [{"state": f"a{i}", "questions": []} for i in range(10)], blanks=True)
    _write(b, [{"payload": {"state": f"b{i}", "questions": []}, "id": i} for i in range(13)])
    rows = offline.read_rows([a, b], every, limit)
    assert offline.count_rows([a, b], every, limit) == len(rows)
    assert [r["state"] for r in offline.iter_rows([a, b], every, limit)] == [r["state"] for r in rows]
    assert all("_evaluation" in r for r in rows if r["state"].startswith("b"))


class _Pool:
    """apply_async run on a thread, counting rows sent and not yet taken."""

    def __init__(self):
        self.out = 0
        self.most = 0
        self.lock = threading.Lock()

    def apply_async(self, fn, args):
        with self.lock:
            self.out += len(args[0])
            self.most = max(self.most, self.out)
        pool = self

        class Res:
            def get(self):
                with pool.lock:
                    pool.out -= len(args[0])
                return [("ok", r * 10, None) for r in args[0]]
        return Res()


@pytest.mark.parametrize("ahead", [1, 3, 8, 64, None])
def test_planning_ahead_is_bounded_and_ordered(ahead):
    pool = _Pool()
    got = list(offline._ahead(pool, iter(range(100)), ahead))
    assert got == [(r, ("ok", r * 10, None)) for r in range(100)]
    assert pool.most <= (ahead or 100)


def test_reading_waits_for_the_consumer():
    read = []

    def rows():
        for i in range(1000):
            read.append(i)
            yield i

    it = offline._ahead(_Pool(), rows(), 16)
    for _ in range(10):
        next(it)
    assert len(read) <= 10 + 16


def test_report_and_summary():
    rep = offline.row_report([float(x) for x in range(1, 101)], "cpu")
    assert rep["row_ms_p50"] == 51.0 and rep["row_ms_p99"] == 100.0
    assert rep["peak_memory_gib"] is None and rep["peak_host_gib"] > 0
    line = offline.summary(100, 10.0, 5000, 2.0, 1.0, rep)
    assert "10.0 rows/s" in line and "51.00 ms (p50)" in line and "100.00 ms (p99)" in line
    assert offline.row_report([], "cpu")["row_ms_p50"] is None
    assert "p50" not in offline.summary(0, 1.0, 0, 1.0, 1.0, offline.row_report([], "cpu"))


def test_max_pending_is_positive():
    assert offline._positive("1") == 1
    with pytest.raises(ValueError):
        offline._positive("0")


def test_dtype_is_the_engines():
    import types

    import torch

    eng = types.SimpleNamespace(backbone=types.SimpleNamespace(dtype=torch.bfloat16))
    assert offline._dtype(eng) == "bfloat16"
    assert offline._dtype(types.SimpleNamespace(backbone=types.SimpleNamespace())) is None

# SPDX-License-Identifier: Apache-2.0
