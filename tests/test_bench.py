"""benchmarks/bench.py without a GPU: client processes against a stub server answer every row as its own, start
together, and give a wall time that covers the requests and not the processes' start; `compare` keeps the first run
as the baseline when its answers are missing, and stops on runs whose client levels differ; the request fields a script
that runs without the package passes on, and the misspelled ones it stops at, are the ones the package lists.

    python tests/test_bench.py
"""
import ast
import contextlib
import inspect
import io
import json
import re
import runpy
import sys
import tempfile
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "benchmarks"), str(ROOT)]

import bench  # noqa: E402
from flide.formats.schema import INPUTS, MISNAMED  # noqa: E402

DELAY = 0.2
fails = 0


def check(name, ok, detail=""):
    global fails
    fails += not ok
    print(f"{'PASS' if ok else 'FAIL'} {name}{'' if ok else f' ({detail})'}")


class Stub(BaseHTTPRequestHandler):
    """Answers each question after DELAY seconds with the row's own question names; `got` holds every body it was sent."""

    got: list = []

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.got.append(body)
        time.sleep(DELAY)
        out = json.dumps({"answers": {q: {"noul": 0.75} for q in body["questions"]}}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(out)))
        self.end_headers()
        self.wfile.write(out)

    def log_message(self, *args):
        pass


def run_file(d, name, levels, answers):
    """A run's OUT.json with these levels and its OUT_c<first level>.jsonl with these answers by row."""
    p = Path(d) / f"{name}.json"
    p.write_text(json.dumps({"levels": levels}))
    with open(Path(d) / f"{name}_c{levels[0]['clients']}.jsonl", "w") as f:
        for i, a in enumerate(answers):
            f.write(json.dumps({"i": i, **({"answers": a} if a else {"error": "500: down"})}) + "\n")
    return str(p)


def level(c, ok, n=4, ms=10.0, rps=100.0):
    return {"clients": c, "requests": n, "ok": ok, "errors": n - ok, "median_ms": ms if ok else None,
            "req_per_s": rps if ok else None}


def compared(paths):
    out, err = io.StringIO(), io.StringIO()
    code = 0
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        try:
            bench.compare(paths)
        except SystemExit as e:
            code = e.code
    return code, out.getvalue(), err.getvalue()


def stopped(load_rows, row) -> str:
    """What stops a script that reads a file of this row, "" when nothing does. `load_rows` takes the file, then as many
    arguments as it has no defaults for, all 0 (no limit)."""
    need = sum(p.default is p.empty for p in inspect.signature(load_rows).parameters.values())
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "rows.jsonl"
        path.write_text(json.dumps({"id": "plain", "state": "s", "questions": {}}) + "\n" + json.dumps(row) + "\n")
        try:
            load_rows(str(path), *[0] * (need - 1))
        except SystemExit as e:
            return str(e)
    return ""


def main():
    server = ThreadingHTTPServer(("127.0.0.1", 0), Stub)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{server.server_address[1]}"
    rows = [{"id": i, "body": {"state": f"row {i}", "questions": {f"r{i}": {"type": "noul", "instructions": "?"}}}}
            for i in range(8)]
    out, wall = bench.send_procs(url, rows, clients=4, model=None, timeout=30, procs=2)
    check("two client processes: every row answered as its own",
          all(o and o["i"] == i and list(o.get("answers") or {}) == [f"r{i}"] for i, o in enumerate(out)), out)
    check("two client processes: the wall time covers two rounds of requests and not the processes' start",
          2 * DELAY <= wall < 2 * DELAY + 0.5, f"{wall:.3f} s")
    out1, wall1 = bench.send_procs(url, rows, clients=4, model=None, timeout=30, procs=1)
    check("one process: the same answers, two rounds", [o["answers"] for o in out1] == [o["answers"] for o in out]
          and 2 * DELAY <= wall1 < 2 * DELAY + 0.5, f"{wall1:.3f} s")
    server.shutdown()

    scripts = [f for f in sorted(ROOT.glob("bench*/*.py")) if re.search(r"^(INPUTS|MISNAMED) = ", f.read_text(), re.M)]
    check("benchmarks/bench.py holds a copy of the request's fields", "bench.py" in [f.name for f in scripts], scripts)
    for f in scripts:
        for name, want in (("INPUTS", INPUTS), ("MISNAMED", MISNAMED)):
            copy = re.search(rf"^{name} = (\([^)]*\))", f.read_text(), re.M)
            check(f"{f.name}: its {name} is the package's", copy and ast.literal_eval(copy[1]) == want, copy and copy[1])
        load_rows = runpy.run_path(str(f))["load_rows"]
        row = {"id": "r7", "state": "s", "questions": {}}
        why = {field: stopped(load_rows, {**row, field: "x"}) for field in MISNAMED}
        check(f"{f.name}: a row with a misspelled field stops the run, with its id and where pictures go",
              all("row r7" in w and field in w and "`images`" in w and "`media`" in w for field, w in why.items()), why)
        others = [(k, x) for k in MISNAMED for x in (None, "", [], False)] + [(k, ["x"]) for k in (*INPUTS, "image_id")]
        why = {str(x): stopped(load_rows, {**row, x[0]: x[1]}) for x in others}
        check(f"{f.name}: an empty one does not, nor any other field", not any(why.values()), why)

    with tempfile.TemporaryDirectory() as d:
        good = [{"q": {"noul": 0.75}}] * 4
        a = run_file(d, "a", [level(1, 4), level(8, 4)], good)
        b = run_file(d, "b", [level(1, 4, ms=20.0), level(8, 4, rps=50.0)], good)
        code, text, err = compared([a, b])
        check("same levels: speedups and agreement, exit 0",
              code == 0 and "| 1 | 10.0 ms | 20.0 ms | 2.00x |" in text and "same top answer as a on 4 of 4" in text,
              f"{code} {text} {err}")
        c = run_file(d, "c", [level(1, 4, ms=20.0)], good)
        code, text, err = compared([a, c])
        check("a run without one of the first run's levels: exit 1, named",
              code == 1 and "c has client levels [1]" in err, f"{code} {err}")
        e = run_file(d, "e", [level(1, 4), level(8, 4), level(64, 4)], good)
        code, text, err = compared([a, e])
        check("a run with a level the first run lacks: exit 1, named", code == 1 and "e has client levels" in err,
              f"{code} {err}")
        dead = run_file(d, "dead", [level(1, 0), level(8, 0)], [None] * 4)
        other = run_file(d, "other", [level(1, 4), level(8, 4)], [{"q": {"noul": 0.25}}] * 4)
        code, text, err = compared([dead, a, other])
        check("a first run whose requests all failed stays the baseline: no answers in common, exit 1",
              code == 1 and "a: same top answer as dead on 0 of 0" in text
              and "other: same top answer as dead on 0 of 0" in text, f"{code} {text} {err}")

    print("ALL PASS" if not fails else f"{fails} FAILED")
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()

# SPDX-License-Identifier: Apache-2.0
