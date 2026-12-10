"""Every test of this directory, each in its own process: a module of test functions (it imports pytest, or it has no
`__main__` block) under pytest, a script as a script. A test
that cannot run here (a GPU test on a machine without one) prints a line starting SKIP and exits 0; a check that needs
arguments (a model, rows: one run by hand on a GPU) is skipped too. With --coverage,
the line coverage of flide and its plugins over all of them, combined (needs the coverage package).

    python tests/run.py [--coverage] [--only PATTERN] [--timeout 1800] [--json OUT]

Exits 1 when a test fails.
"""
from __future__ import annotations

import argparse
import fnmatch
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent


def packages() -> list[str]:
    """flide and the plugin modules it loads model families from."""
    from importlib.metadata import entry_points

    mods = {e.value.split(":")[0].split(".")[0] for e in entry_points(group="flide.formats")}
    return ["flide", *sorted(mods - {"flide"})]


def command(test: Path, rcfile: Path | None) -> list[str]:
    cmd = [sys.executable]
    if rcfile:
        cmd += ["-m", "coverage", "run", f"--rcfile={rcfile}"]
    text = test.read_text()
    if re.search(r"^(import|from) pytest", text, re.M) or "__main__" not in text:   # test functions for pytest
        return cmd + ["-m", "pytest", "-q", "-p", "no:cacheprovider", str(test)]
    return cmd + [str(test)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--coverage", action="store_true")
    ap.add_argument("--only", default="test_*.py", help="a glob over the test file names")
    ap.add_argument("--timeout", type=int, default=1800, help="seconds a test may take")
    ap.add_argument("--json", help="write each test's status and time here")
    a = ap.parse_args()
    data = Path(tempfile.mkdtemp(prefix="coverage-")) if a.coverage else None
    # tests import one another (test_qwen3 from test_qwen2), and coverage on Python 3.10 leaves a script's folder off sys.path
    path = os.pathsep.join(filter(None, [str(HERE), os.environ.get("PYTHONPATH")]))
    env = {**os.environ, "PYTHONPATH": path, **({"COVERAGE_FILE": str(data / ".coverage")} if data else {})}
    rcfile = None
    if data:   # quiet about the plugins a test never imports, so a test's own last line is what it printed
        rcfile = data / "coveragerc"
        rcfile.write_text(f"[run]\nparallel = True\nsource = {', '.join(packages())}\n"
                      "disable_warnings = module-not-imported, no-data-collected\n")
    tests = [t for t in sorted(HERE.glob("test_*.py")) if fnmatch.fnmatch(t.name, a.only)]
    results = []
    for t in tests:
        t0 = time.perf_counter()
        try:
            p = subprocess.run(command(t, rcfile), cwd=HERE.parent, env=env, capture_output=True, text=True,
                               timeout=a.timeout)
            out, rc, said = (p.stdout + p.stderr).strip(), p.returncode, p.stdout.strip()
        except subprocess.TimeoutExpired:
            out, rc, said = f"timed out after {a.timeout} s", -1, ""
        last = out.splitlines()[-1] if out else ""
        if said.splitlines() and said.splitlines()[-1].startswith("SKIP"):   # what follows on stderr (Triton 3.9's
            last = said.splitlines()[-1]                                     # nanobind notes at exit) is not the test's
        if rc == 5 and last.split(" in ")[0].endswith("skipped"):   # pytest: the module skipped itself at collection
            rc, last = 0, f"SKIP: {last}"
        if rc == 2 and "the following arguments are required" in last:   # a check run by hand on a GPU with a model
            rc, last = 0, f"SKIP: needs {last.split('required: ')[-1]}"
        status = "FAIL" if rc else "SKIP" if last.startswith("SKIP") else "PASS"
        results.append({"test": t.name, "status": status, "seconds": round(time.perf_counter() - t0, 1), "last": last})
        print(f"{status} {t.name} ({results[-1]['seconds']} s): {last[:160]}", flush=True)
        if status == "FAIL":
            print("\n".join("    " + line for line in out.splitlines()[-25:]), flush=True)
    counts = {s: sum(r["status"] == s for r in results) for s in ("PASS", "SKIP", "FAIL")}
    print(f"{len(results)} tests: {counts['PASS']} passed, {counts['SKIP']} skipped, {counts['FAIL']} failed", flush=True)
    if data:
        subprocess.run([sys.executable, "-m", "coverage", "combine", "-q", f"--rcfile={rcfile}", str(data)], env=env)
        subprocess.run([sys.executable, "-m", "coverage", "report", "--skip-empty", f"--rcfile={rcfile}"], env=env)
        if os.environ.get("GITHUB_STEP_SUMMARY"):   # the table on the CI run's page
            with open(os.environ["GITHUB_STEP_SUMMARY"], "a") as f:
                f.write(f"{len(results)} tests: {counts['PASS']} passed, {counts['SKIP']} skipped (a GPU's), "
                        f"{counts['FAIL']} failed\n\n")
                f.flush()
                subprocess.run([sys.executable, "-m", "coverage", "report", "--skip-empty", "--format=markdown",
                                f"--rcfile={rcfile}"], env=env, stdout=f)
    if a.json:
        Path(a.json).write_text(json.dumps({"counts": counts, "tests": results}, indent=1))
    sys.exit(1 if counts["FAIL"] else 0)


if __name__ == "__main__":
    main()

# SPDX-License-Identifier: Apache-2.0
