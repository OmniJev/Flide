"""The engine on a Mac names every option of the GPU engine, to run or refuse it: `flide serve` builds either from
one call, and an option the Mac engine left unnamed went on to the model's family as one of the family's own, which
stopped the server at its start. Read from the sources, so it runs on any machine, where the Mac's own tests need MLX."""
import ast
from pathlib import Path

PKG = Path(__file__).resolve().parents[1] / "flide"


def _options(path: Path) -> set[str]:
    """The named parameters of the Engine class's __init__ in a module (its **options aside)."""
    tree = ast.parse(path.read_text())
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "Engine")
    init = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "__init__")
    a = init.args
    return {x.arg for x in a.posonlyargs + a.args + a.kwonlyargs} - {"self"}


def test_the_mac_engine_names_every_option_of_the_gpu_engine():
    gpu = _options(PKG / "runtime" / "engine.py")
    mac = _options(PKG / "apple" / "engine.py")
    assert "session_cache_gb" in gpu   # the parser found the signature
    assert gpu - mac == set()

# SPDX-License-Identifier: Apache-2.0
