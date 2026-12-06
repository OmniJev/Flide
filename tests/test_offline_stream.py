"""flide run reads its rows as it goes and plans at most --max-pending of them ahead, in input order, on the CPU;
its summary gives the session cache's hits."""
import gzip
import json
import pickle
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
                return pickle.dumps([("ok", r * 10, None) for r in args[0]])   # as _plan_rows_sent sends them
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


def test_summary_gives_session_hits():
    rep = {"sessions": {"hits": 3, "misses": 1, "saved_tokens": 4096}}
    assert "session cache hits 75% of lookups (4096 tokens not recomputed)" in offline.summary(4, 1.0, 10, 1.0, 1.0, rep)
    for none in (None, {"hits": 0, "misses": 0, "saved_tokens": 0}):
        assert "session" not in offline.summary(4, 1.0, 10, 1.0, 1.0, {"sessions": none})


def test_merge_shards_interleaves_a_line_at_a_time(tmp_path):
    rows = [json.dumps({"i": i, "text": "a\u2028b"}, ensure_ascii=False) + "\n" for i in range(7)]
    files = [tmp_path / f"shard_{k}.jsonl" for k in range(3)]
    for k, f in enumerate(files):
        f.write_text("".join(rows[k::3]), encoding="utf-8")
    offline.merge_shards(files, 7, tmp_path / "all.jsonl")
    assert (tmp_path / "all.jsonl").read_text(encoding="utf-8") == "".join(rows)
    files[2].write_text("".join(rows[2::3][:1]), encoding="utf-8")   # one row short
    with pytest.raises(SystemExit, match="6 results for 7 rows"):
        offline.merge_shards(files, 7, tmp_path / "all.jsonl")


def test_merge_shards_with_an_empty_shard(tmp_path):
    files = [tmp_path / "shard_0.jsonl", tmp_path / "shard_1.jsonl"]
    files[0].write_text('{"i": 0}\n')
    offline.merge_shards(files, 1, tmp_path / "all.jsonl")
    assert (tmp_path / "all.jsonl").read_text() == '{"i": 0}\n'


def test_complete_rows_drops_a_cut_last_row(tmp_path):
    f = tmp_path / "results.jsonl"
    f.write_bytes(b'{"i": 0}\n{"i": 1}\n{"i": 2, "te')
    assert offline.complete_rows(f) == 2
    assert f.read_bytes() == b'{"i": 0}\n{"i": 1}\n'
    assert offline.complete_rows(f) == 2 and offline.complete_rows(tmp_path / "none.jsonl") == 0

# SPDX-License-Identifier: Apache-2.0
