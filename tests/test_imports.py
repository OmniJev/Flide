"""Imports sit at the top of each module. A function imports for itself only what must load late: what the command
line's start must not load (PyTorch, Triton and the like, for `flide --help`), Triton in the modules a Mac or a
non-CUDA backbone loads, optional packages, and modules picked at run time (a GPU's own kernels, a backbone's graphs)."""
import ast
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STD = set(sys.stdlib_module_names)


def _run(code: str) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=ROOT)


def test_command_line_starts_without_heavy_packages():
    code = ("import sys\n"
            "for m in ('torch', 'triton', 'transformers', 'numpy', 'safetensors', 'fastapi'):\n"
            "    sys.modules[m] = None\n"
            "from flide.cli import main\n"
            "try:\n"
            "    main(['--help'])\n"
            "except SystemExit as e:\n"
            "    assert e.code in (0, None), e.code\n")
    out = _run(code)
    assert out.returncode == 0, out.stderr


def test_mac_and_non_cuda_modules_load_without_triton():
    code = ("import sys; sys.modules['triton'] = None\n"
            "import flide.runtime.engine, flide.runtime.online, flide.runtime.tp\n"
            "import flide.backbones.load, flide.backbones.pack, flide.lora\n"
            "import flide.formats.next_token, flide.formats.template, flide.formats.decision\n")
    out = _run(code)
    assert out.returncode == 0, out.stderr


def _function_imports(tree):   # every import of a function's own scope, inside an if, a try or a loop as well
    for fn in ast.walk(tree):
        if isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
            for node in _own(fn):
                if isinstance(node, (ast.Import, ast.ImportFrom)):
                    yield fn, node


def _bound(node):
    if isinstance(node, ast.Import):
        return {(a.asname or a.name.split(".")[0], a.name if a.asname else a.name.split(".")[0]) for a in node.names}
    return {(a.asname or a.name, f"{'.' * node.level}{node.module or ''}:{a.name}") for a in node.names}


def test_functions_import_no_standard_library_nor_what_the_module_has():
    """Not one name a function imports may be one the module imports: the function's import makes the name local in all
    of it, so a branch that reads it without passing the import fails (UnboundLocalError: Qwen3.5's load did, its `none`
    branch importing `blank, build` after the `direct` branch's import of `build` had moved to the top)."""
    bad = []
    for f in sorted((ROOT / "flide").rglob("*.py")) + sorted((ROOT / "plugins").rglob("*.py")):
        if "fla" in f.parts:   # vendored as published
            continue
        tree = ast.parse(f.read_text())
        top = set()
        for node in tree.body:
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                top |= {name for name, _ in _bound(node)}
        for fn, node in _function_imports(tree):
            mod = node.names[0].name if isinstance(node, ast.Import) else node.module or ""
            std = not (isinstance(node, ast.ImportFrom) and node.level) and mod.split(".")[0] in STD
            if std or {name for name, _ in _bound(node)} & top:
                bad.append(f"{f.relative_to(ROOT)}:{node.lineno} {fn.name}: {ast.unparse(node)}")
    assert not bad, "\n".join(bad)


def _own(fn):   # the nodes of a function's own scope
    stack = list(fn.body)
    while stack:
        n = stack.pop()
        yield n
        if not isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda, ast.ListComp,
                              ast.SetComp, ast.DictComp, ast.GeneratorExp)):
            stack.extend(ast.iter_child_nodes(n))


def test_no_function_reads_a_module_import_it_binds_later():
    """A name a function binds anywhere is local in all of it: a module import of that name read before the function's
    own binding fails (UnboundLocalError), as Qwen3.5's load did when its `quant` import moved to the top."""
    bad = []
    for f in sorted((ROOT / "flide").rglob("*.py")) + sorted((ROOT / "plugins").rglob("*.py")):
        if "fla" in f.parts:
            continue
        tree = ast.parse(f.read_text())
        top = {name for node in tree.body if isinstance(node, (ast.Import, ast.ImportFrom)) for name, _ in _bound(node)}
        for fn in ast.walk(tree):
            if not isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            args = fn.args
            params = {a.arg for a in args.posonlyargs + args.args + args.kwonlyargs + [args.vararg, args.kwarg] if a}
            nodes = list(_own(fn))
            declared = {x for n in nodes if isinstance(n, (ast.Global, ast.Nonlocal)) for x in n.names}
            first = {}
            for n in nodes:
                names = []
                if isinstance(n, ast.Name) and isinstance(n.ctx, (ast.Store, ast.Del)):
                    names = [n.id]
                elif isinstance(n, (ast.Import, ast.ImportFrom)):
                    names = [name for name, _ in _bound(n)]
                elif isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                    names = [n.name]
                elif isinstance(n, ast.ExceptHandler) and n.name:
                    names = [n.name]
                for x in names:
                    first[x] = min(first.get(x, n.lineno), n.lineno)
            for n in nodes:
                if (isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load) and n.id in top and n.id in first
                        and n.id not in params | declared and n.lineno < first[n.id]):
                    bad.append(f"{f.relative_to(ROOT)}:{n.lineno} {fn.name}: {n.id} (bound at {first[n.id]})")
    assert not bad, "\n".join(bad)


if __name__ == "__main__":
    test_command_line_starts_without_heavy_packages()
    test_mac_and_non_cuda_modules_load_without_triton()
    test_functions_import_no_standard_library_nor_what_the_module_has()
    test_no_function_reads_a_module_import_it_binds_later()
    print("PASS imports")

# SPDX-License-Identifier: Apache-2.0
