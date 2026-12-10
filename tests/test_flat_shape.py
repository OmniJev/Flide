"""Every backbone's flat graphs answer `flat_shape`, which the engine asks before merging requests that start alike
(`Engine._worth_merging`), and Qwen2's answers what its `run_flat` would run, without a GPU.

    python tests/test_flat_shape.py
"""
import importlib
import inspect
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from flide.backbones.qwen2.graphs import LADDER, Qwen2Graphs  # noqa: E402


def main():
    fails = 0

    def check(name, ok, detail=""):
        nonlocal fails
        fails += not ok
        print(f"{'PASS' if ok else 'FAIL'} {name}{'' if ok else f' ({detail})'}")

    root = Path(__file__).resolve().parents[1] / "flide" / "backbones"
    for path in sorted(root.glob("*/graphs.py")):
        module = importlib.import_module(f"flide.backbones.{path.parent.name}.graphs")
        for name, cls in inspect.getmembers(module, inspect.isclass):
            if cls.__module__ == module.__name__ and hasattr(cls, "run_flat"):
                check(f"{path.parent.name}.{name} answers flat_shape", callable(getattr(cls, "flat_shape", None)))

    g = Qwen2Graphs.__new__(Qwen2Graphs)
    item = ([1] * 40, [[2, 3], [4]], None)
    want = g._rung(1, 43, 2, branches=2)
    check("Qwen2: one request gets the rung run_flat runs", g.flat_shape([item]) == want and want is not None,
          (g.flat_shape([item]), want))
    check("Qwen2: a request with media gets none", g.flat_shape([([1] * 40, [[2]], "pixels")]) is None)
    check("Qwen2: a request past the largest graph gets none", g.flat_shape([([1] * (LADDER[-1] + 1), [[2]], None)]) is None)
    print("ALL PASS" if fails == 0 else f"{fails} FAILED")
    return fails


if __name__ == "__main__":
    sys.exit(main())

# SPDX-License-Identifier: Apache-2.0
