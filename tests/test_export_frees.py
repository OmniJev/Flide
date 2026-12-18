"""`kernels export` lets each model go before it builds the next, and leaves no cache directory behind, without a GPU:
a backbone with its own warm_counts (Qwen4) stayed referenced through the next model's load, which ran an A40 out of
memory on the model after it; and each export's Triton cache stayed in the temporary directory, which a job of 70
exports filled.

    python tests/test_export_frees.py
"""
import gc
import sys
import tarfile
import tempfile
import weakref
from argparse import Namespace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from flide.runtime import engine, kernels_cli  # noqa: E402

held = []


class Backbone:
    def warm_counts(self):
        pass


class Plain:
    pass


class FakeEngine:
    def __init__(self, model, **kw):
        if model == "broken":
            raise RuntimeError("a model that fails to load")
        gc.collect()
        left = [name for name, r in held if r() is not None]
        assert not left, f"building {model}: {left} still held"
        self.backbone = Backbone() if model.startswith("own") else Plain()
        self.budget = 65536
        held.append((model, weakref.ref(self.backbone)))


def main():
    def pack(rec, path):
        with tarfile.open(path, "w:xz"):
            pass
        return 0, 0

    engine.Engine = FakeEngine
    kernels_cli.warm_blocks = kernels_cli.warm_requests = kernels_cli.warm_counts = lambda *a: None
    kernels_cli._pack = pack
    with tempfile.TemporaryDirectory() as d:
        tempfile.tempdir = d   # the export's own cache directory goes here
        try:
            args = Namespace(model=["own_a", "plain_b", "own_c", "own_d"], out=f"{d}/out/k.tar.xz", format=None,
                             device="cpu", dtype=None, sessions=False, prefix_tree=False, no_weights=True, quantize=None,
                             tuning=None)
            Path(d, "out").mkdir()
            kernels_cli.export(args)
            gc.collect()
            assert [name for name, _ in held] == args.model, held
            assert all(r() is None for _, r in held), [name for name, r in held if r() is not None]
            assert sorted(p.name for p in Path(d).iterdir()) == ["out"], list(Path(d).iterdir())
            args.model = ["plain_e", "broken"]
            try:
                kernels_cli.export(args)
            except RuntimeError:
                pass
            else:
                raise AssertionError("the broken model did not stop the export")
            assert sorted(p.name for p in Path(d).iterdir()) == ["out"], list(Path(d).iterdir())
        finally:
            tempfile.tempdir = None
    print("ok: each model's backbone is freed before the next model is built; no cache directory is left, also when an "
          "export stops")


if __name__ == "__main__":
    main()

# SPDX-License-Identifier: Apache-2.0
