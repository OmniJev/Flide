"""The layer order of "Where things live" (https://docs.flide.org/develop/architecture/#where-things-live), read from
the source alone (no import, no GPU). The table's rows go top first and each row uses only the rows above it: every
module of flide sits in a row of ROWS and imports only its own row and the rows above it (imports inside functions
count too), and the modules of one row import one another without a cycle. The plugins come after the last row: they
import flide, and flide never imports them. A new module at the top of the package goes into the table and
into ROWS first.

    python tests/test_layers.py
"""
from __future__ import annotations

import ast
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PKG = "flide"
ROWS = (("settings", "states", "ranges"), ("kernels",), ("lora",), ("integrations",), ("formats",), ("backbones",),
        ("apple",), ("runtime",), ("api",), ("cli", "verify"))
PLUGINS = len(ROWS)   # the plugins' row, after the table's last
NOWHERE = -1          # a module of the package in no row


def modules(root: Path = ROOT, pkg: str = PKG) -> dict[str, Path]:
    """Module name to file, for the package and the plugin packages under plugins/ (`{pkg}_x`, a file or a folder,
    right in plugins/ or one folder down)."""
    tops = [root / pkg]
    if (root / "plugins").is_dir():
        tops += sorted({*(root / "plugins").glob(f"{pkg}_*"), *(root / "plugins").glob(f"*/{pkg}_*")})
    mods = {}
    for top in tops:
        for f in [top] if top.suffix == ".py" else sorted(top.rglob("*.py")):
            parts = list(f.relative_to(top.parent).with_suffix("").parts)
            if parts[-1] == "__init__":
                parts.pop()
            mods[".".join(parts)] = f
    return mods


def row(m: str, pkg: str = PKG) -> int | None:
    """The row of module `m`: None for the package's own __init__ (its names load lazily)."""
    parts = m.split(".")
    if parts[0] != pkg:
        return PLUGINS
    if len(parts) == 1:
        return None
    return next((i for i, names in enumerate(ROWS) if parts[1] in names), NOWHERE)


def imports(m: str, f: Path, mods: dict[str, Path]):
    """(module, line) for every import of `f` that lands in `mods`, at any depth."""
    for n in ast.walk(ast.parse(f.read_text(encoding="utf-8"))):
        if isinstance(n, ast.Import):
            names = [a.name for a in n.names]
        elif isinstance(n, ast.ImportFrom):
            base = n.module or ""
            if n.level:
                here = m.split(".") if f.name == "__init__.py" else m.split(".")[:-1]
                base = ".".join(here[: len(here) - n.level + 1] + ([n.module] if n.module else []))
            names = [f"{base}.{a.name}" for a in n.names]
        else:
            continue
        for t in names:
            while t and t not in mods:   # a name inside a module, or a module from elsewhere
                t = t.rpartition(".")[0]
            if t:
                yield t, n.lineno


def problems(root: Path = ROOT, pkg: str = PKG) -> list[str]:
    mods = modules(root, pkg)
    rows = {m: row(m, pkg) for m in mods}
    bad = sorted({f"{pkg}.{m.split('.')[1]} is in no row: add it to the table and to ROWS"
                  for m, r in rows.items() if r == NOWHERE})
    same = {}
    for m, f in mods.items():
        if rows[m] is None or rows[m] == NOWHERE:
            continue
        same[m] = set()
        for t, line in imports(m, f, mods):
            if rows[t] is None or rows[t] == NOWHERE or t == m:
                continue
            if rows[t] > rows[m]:
                bad.append(f"{f.relative_to(root)}:{line} {m} imports {t}, a row below it")
            elif rows[t] == rows[m]:
                same[m].add(t)
    index, low, stack, on = {}, {}, [], set()

    def visit(v):   # Tarjan: the strongly connected parts of one row's imports are its cycles
        index[v] = low[v] = len(index)
        stack.append(v)
        on.add(v)
        for w in sorted(same[v]):
            if w not in index:
                visit(w)
                low[v] = min(low[v], low[w])
            elif w in on:
                low[v] = min(low[v], index[w])
        if low[v] == index[v]:
            part = []
            while not part or part[-1] != v:
                part.append(stack.pop())
                on.discard(part[-1])
            if len(part) > 1:
                bad.append(f"an import cycle inside one row: {', '.join(sorted(part))}")

    sys.setrecursionlimit(max(sys.getrecursionlimit(), 4 * len(same) + 100))
    for v in sorted(same):
        if v not in index:
            visit(v)
    return bad


def test_layers():
    bad = problems()
    assert not bad, "\n".join(bad)


if __name__ == "__main__":
    bad = problems()
    print("\n".join(bad) if bad else f"layers in order ({len(modules())} modules)")
    sys.exit(1 if bad else 0)

# SPDX-License-Identifier: Apache-2.0
