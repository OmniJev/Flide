"""Kernel bundles without a GPU: a kernel compiled for a target is filed by `kcache.seed` under the very key
Triton's compile() looks up, so compiling it again in a fresh cache directory is a cache hit.

    python tests/test_kcache.py
"""
import json
import os
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import triton
import triton.language as tl
from triton import knobs
from triton.backends.compiler import GPUTarget
from triton.compiler.compiler import ASTSource, make_backend

from flide.runtime import kcache


@triton.jit
def _axpy(x, y, n, a: tl.constexpr, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = i < n
    tl.store(y + i, tl.load(x + i, mask=m) * a + tl.load(y + i, mask=m), mask=m)


@triton.autotune(configs=[triton.Config({"BLOCK": b}, num_warps=w) for b in (64, 128) for w in (2, 4)], key=["n"])
@triton.jit
def _tuned(x, y, n, a: tl.constexpr, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    tl.store(y + i, tl.load(x + i, mask=i < n) * a, mask=i < n)


class _Launch:   # a launch wrapper over a kernel, as kernels/fla.py puts over fla's
    def __init__(self, kernel):
        self.kernel = kernel


_wrapped = _Launch(_tuned)


def compile_once(target, launch):
    src = ASTSource(_axpy, {"x": "*fp32", "y": "*fp32", "n": "i32", "a": "constexpr", "BLOCK": "constexpr"},
                    {"a": 2.0, "BLOCK": 128}, {(0,): [["tt.divisibility", 16]], (1,): [["tt.divisibility", 16]]})
    opts = make_backend(target).parse_options(dict(launch)).__dict__   # what the JIT hands compile()
    hits = []
    knobs.compilation.listener = lambda **kw: hits.append(kw["cache_hit"])
    k = triton.compile(src, target=target, options=opts)
    knobs.compilation.listener = None
    return src, opts, k, hits[-1]


def main():
    target = GPUTarget("cuda", 90, 32)
    tdict = {"backend": "cuda", "arch": 90, "warp_size": 32}
    fails = 0
    with tempfile.TemporaryDirectory() as a, tempfile.TemporaryDirectory() as b:
        kcache.SHIPPED = Path(b) / "shipped"   # the test's bundle alone, whatever the installed package ships
        os.environ["TRITON_CACHE_DIR"] = a
        launch = {"num_warps": 4, "num_stages": 2}
        src, opts, k, hit = compile_once(target, launch)
        options = json.loads(json.dumps(kcache._portable(opts)))
        h = kcache._hash(src.hash(), options, make_backend(target), kcache._env_vars())
        ok = h == k.hash and not hit
        fails += not ok
        print(f"{'PASS' if ok else 'FAIL'} portable recipe gives compile()'s key ({h[:12]} vs {k.hash[:12]})")

        from triton.runtime.cache import get_cache_manager

        group = get_cache_manager(h).get_group("_axpy.json")
        meta = json.loads(Path(group["_axpy.json"]).read_text())
        meta.pop("extern_libs", None)
        man = {"format": kcache.FORMAT, "triton": triton.__version__, "target": tdict, "tuning": {},
               "kernels": [{"fn": "t:_axpy", "src": src.hash(), "options": options, "meta": "_axpy.json",
                            "dir": "k00000", "files": ["_axpy.cubin", "_axpy.json"]}]}
        bundle = Path(b) / "k.tar.xz"
        kcache._write(bundle, man, {"k00000/_axpy.cubin": Path(group["_axpy.cubin"]).read_bytes(),
                                    "k00000/_axpy.json": json.dumps(meta).encode()})
        stored = json.loads(json.dumps(man))
        leaked = [k for k in ("extern_libs",) if k in json.dumps(stored["kernels"][0]["options"])]
        ok = not leaked
        fails += not ok
        print(f"{'PASS' if ok else 'FAIL'} no library paths in the bundle")

        fresh = Path(b) / "cache"
        os.environ["TRITON_CACHE_DIR"] = str(fresh)
        n = kcache.seed(str(bundle), target=tdict)
        again = kcache.seed(str(bundle), target=tdict)
        _, _, k2, hit = compile_once(target, launch)
        ok = n == 1 and again == 0 and hit and k2.hash == h and k2.asm["cubin"] == k.asm["cubin"]
        fails += not ok
        print(f"{'PASS' if ok else 'FAIL'} seeded cache hits ({n} seeded, {again} on the second seed, hit {hit})")

        # an archive of two targets: a start files its own kernels and reads past the other's
        t80 = {**tdict, "arch": 80}
        man80 = {**man, "target": t80, "kernels": [{**man["kernels"][0], "dir": "k00001"}]}
        kcache._write(Path(b) / "k80.tar.xz", man80, {"k00001/_axpy.cubin": b"eighty", "k00001/_axpy.json": json.dumps(meta).encode()})
        solid = Path(b) / "solid.tar.xz"
        packed = kcache.pack(solid, [bundle, Path(b) / "k80.tar.xz"])
        with_index = kcache._index(solid)
        own, others = kcache._files(solid, f"sm90-triton{triton.__version__}"), kcache._files(solid, f"sm80-triton{triton.__version__}")
        ok = packed == 2 and sorted(with_index) == sorted([f"sm90-triton{triton.__version__}", f"sm80-triton{triton.__version__}"]) \
            and own == {"k00000/_axpy.cubin": Path(group["_axpy.cubin"]).read_bytes(), "k00000/_axpy.json": json.dumps(meta).encode()} \
            and others["k00001/_axpy.cubin"] == b"eighty"
        fails += not ok
        print(f"{'PASS' if ok else 'FAIL'} an archive of two targets keeps each bundle's files apart")
        fresh2 = Path(b) / "cache2"
        os.environ["TRITON_CACHE_DIR"] = str(fresh2)
        n = kcache.seed(str(solid), target=tdict)
        again = kcache.seed(str(solid), target=tdict)
        _, _, k3, hit = compile_once(target, launch)
        other80 = kcache.seed(str(solid), target=t80)
        none = kcache.seed(str(solid), target={**tdict, "arch": 100})
        ok = n == 1 and again == 0 and hit and k3.hash == h and k3.asm["cubin"] == k.asm["cubin"] and other80 == 1 and none == 0
        fails += not ok
        print(f"{'PASS' if ok else 'FAIL'} seeding an archive files this GPU's kernels alone ({n}, {again}, {other80}, {none})")
        try:
            kcache.pack(Path(b) / "twice.tar.xz", [bundle, bundle])
            ok = False
        except SystemExit:
            ok = True
        fails += not ok
        print(f"{'PASS' if ok else 'FAIL'} two bundles for one target are refused")
        (Path(b) / "solid2.tar.xz").write_bytes(b"not an archive")
        n = kcache.seed(str(Path(b) / "solid2.tar.xz"), target=tdict)
        ok = n == 0
        fails += not ok
        print(f"{'PASS' if ok else 'FAIL'} a broken file is passed over")

        other = Path(b) / "other"
        os.environ["TRITON_CACHE_DIR"] = str(other)
        n = kcache.seed(str(bundle), target={**tdict, "arch": 80})
        ok = n == 0 and not other.exists()
        fails += not ok
        print(f"{'PASS' if ok else 'FAIL'} a bundle for another GPU is skipped")
    pick = {"BLOCK": 128, "num_warps": 2, "num_ctas": 1, "num_stages": 3}
    kcache._picks[f"{__name__}:_wrapped"] = [[[4096, "torch.float32", "torch.float32"], pick]]
    n = kcache.tune()
    got = _tuned.cache.get((4096, "torch.float32", "torch.float32"))
    ok = n == 1 and got is not None and kcache._config(got) == pick and got in _tuned.configs and not kcache._picks
    fails += not ok
    print(f"{'PASS' if ok else 'FAIL'} an autotuner pick reaches the autotuner through a launch wrapper")

    with tempfile.TemporaryDirectory() as c:   # an export started from an earlier release's picks
        import io
        import tarfile

        old = {"BLOCK": 64, "num_warps": 4, "num_ctas": 1, "num_stages": 3}
        man = {"format": kcache.FORMAT, "triton": triton.__version__, "target": tdict, "kernels": [],
               "tuning": {f"{__name__}:_wrapped": [[[2048, "torch.float32", "torch.float32"], pick]]}}
        kcache._write(Path(c) / "prev.tar.xz", man, {})
        gz = json.dumps({**man, "tuning": {f"{__name__}:_wrapped": [[[1024, "torch.float32", "torch.float32"], old]]}})
        with tarfile.open(Path(c) / "older.tgz", "w:gz") as tar:   # a bundle from before xz
            info = tarfile.TarInfo(kcache.MANIFEST)
            info.size = len(gz)
            tar.addfile(info, io.BytesIO(gz.encode()))
        held = kcache.hold_picks(c, target=tdict)
        a = _tuned.cache.get((2048, "torch.float32", "torch.float32"))
        b = _tuned.cache.get((1024, "torch.float32", "torch.float32"))
        none = kcache.hold_picks(c, target={**tdict, "arch": 80})
        ok = held == 2 and none == 0 and a is not None and kcache._config(a) == pick and b is not None \
            and kcache._config(b) == old
        fails += not ok
        print(f"{'PASS' if ok else 'FAIL'} an earlier bundle's picks are held for an export, xz or gzip")
    with tempfile.TemporaryDirectory() as c:   # the first export for a new Triton: another Triton's picks
        other = old
        man = {"format": kcache.FORMAT, "triton": "0.0.1", "target": tdict, "kernels": [],
               "tuning": {f"{__name__}:_wrapped": [[[3072, "torch.float32", "torch.float32"], other]]}}
        kcache._write(Path(c) / "old_triton.tar.xz", man, {})
        held = kcache.hold_picks(c, target=tdict)
        got = _tuned.cache.get((3072, "torch.float32", "torch.float32"))
        same = {**man, "triton": triton.__version__,
                "tuning": {f"{__name__}:_wrapped": [[[6144, "torch.float32", "torch.float32"], pick]]}}
        kcache._write(Path(c) / "this_triton.tar.xz", same, {})
        held2 = kcache.hold_picks(c, target=tdict)   # both there: this Triton's only
        mine = _tuned.cache.get((6144, "torch.float32", "torch.float32"))
        ok = held == 1 and got is not None and kcache._config(got) == other and held2 == 1 and mine is not None \
            and kcache._config(mine) == pick
        fails += not ok
        print(f"{'PASS' if ok else 'FAIL'} another Triton's picks when none for this one; this Triton's first")
    print("ALL PASS" if not fails else f"{fails} FAILED")
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()

# SPDX-License-Identifier: Apache-2.0
