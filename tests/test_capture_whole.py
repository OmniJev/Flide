"""The whole-stream graphs a family declares (Format.whole_stream) captured at start, without a GPU: Qwen3.5's
capture_whole takes every whole-stream rung up to the one a request of that many tokens runs in, and no other graph;
the engine calls it only for a family that declares whole_stream, capped by the start's capture limit; every family
without a declaration keeps None.

    python tests/test_capture_whole.py
"""
import ast
import sys
from importlib.metadata import entry_points
from importlib.util import find_spec
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from flide.backbones.qwen35.graphs import BLOCK, FLAT_LADDER, RequestGraphs  # noqa: E402
from flide.formats.base import Format  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
fails = 0


def plugin_sources() -> dict[str, list[Path]]:
    """Each plugin's name and its Python files, a package's or a single module's: those of the source tree beside the
    tests (plugins/), else those installed (entry points)."""
    found = {}
    if (ROOT / "plugins").is_dir():
        for p in sorted((ROOT / "plugins").rglob("flide_*")):
            inner = any(q.name.startswith("flide_") for q in p.relative_to(ROOT / "plugins").parents if q.name)
            if inner or p.suffix not in (".py", "") or (p.is_dir() and not (p / "__init__.py").is_file()):
                continue
            found[p.stem] = sorted(p.rglob("*.py")) if p.is_dir() else [p]
        return found
    for n in sorted({ep.value.split(":")[0].split(".")[0] for ep in entry_points(group="flide.formats")}):
        spec = find_spec(n)
        if spec is not None and spec.origin:
            origin = Path(spec.origin)   # a package's __init__.py, or a module that is the whole plugin
            found[n] = sorted(origin.parent.rglob("*.py")) if origin.name == "__init__.py" else [origin]
    return found


def check(name, ok, detail=""):
    global fails
    fails += not ok
    print(f"{'PASS' if ok else 'FAIL'} {name}{'' if ok else f' ({detail})'}")


def captured(max_tokens):
    g = object.__new__(RequestGraphs)
    shapes = []
    g.capture = lambda s: shapes.append(s) or True
    g.capture_whole(log_fn=lambda *_: None, max_tokens=max_tokens)
    return shapes


def main():
    rung_of = object.__new__(RequestGraphs).flat_rung
    for n in (500, 2048, 4096):
        shapes = captured(n)
        need = rung_of(1, n, 0, -(-n // BLOCK), 0)
        check(f"{n} tokens: whole-stream graphs only, largest first", all(s[0] == "flatw" for s in shapes)
              and [s[1] for s in shapes] == sorted((s[1] for s in shapes), reverse=True), shapes[:3])
        check(f"{n} tokens: up to the rung a request of {n} tokens runs in ({need})",
              need is not None and max(s[1] for s in shapes) == need
              and {s[1] for s in shapes} == {T for T in FLAT_LADDER if T <= need}, (need, shapes[:2]))
        for m in (1, n // 2, n):
            rung = rung_of(1, m, 0, -(-m // BLOCK), 0)
            if rung is not None and ("flatw", rung) not in shapes:
                check(f"{n} tokens: a request of {m} tokens finds its graph", False, rung)
    check("no limit: every whole-stream rung", [s[1] for s in captured(None)] == sorted(FLAT_LADDER, reverse=True))

    check("Format declares no whole stream by default", Format.whole_stream is None)
    tree = ast.parse(Path(find_spec("flide.runtime.engine").origin).read_text())
    calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call) and getattr(n.func, "attr", None) == "capture_whole"]
    guard = [n for n in ast.walk(tree) if isinstance(n, ast.If) and "whole_stream" in ast.unparse(n.test)
             and any(c in list(ast.walk(n)) for c in calls)]
    check("the engine calls capture_whole once, under the format's whole_stream", len(calls) == 1 and len(guard) == 1,
          (len(calls), len(guard)))
    sources = plugin_sources()
    declared = sorted(n for n, files in sources.items() if any("whole_stream" in f.read_text() for f in files))
    check("the scan finds every plugin, packages and single modules", len(sources) >= 20, sorted(sources))
    check("among the plugins only Qwen-Audio-Jev declares a whole stream", declared == ["flide_qwen_audio_jev"],
          declared)

    print("ALL PASS" if not fails else f"{fails} FAILED")
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()

# SPDX-License-Identifier: Apache-2.0
