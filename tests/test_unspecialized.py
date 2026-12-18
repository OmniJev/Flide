"""Kernel arguments that follow a round (its length, group count, a range table's row stride, where a long prompt's
second path starts) are left unspecialized, without a GPU: Triton compiles a kernel apart for an integer that is one or
a multiple of 16, so such an argument would pick a form the kernel bundles lack on a round the export never ran (a
compile while answering, a failure where no C compiler is).

    python tests/test_unspecialized.py
"""
import ast
import sys
from importlib.util import find_spec
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

WANT = {   # module: {kernel: the arguments that follow the round}
    "flide.backbones.qwen4.qsa": {"_scores_kernel": {"NB", "ss_t"}, "_attn_kernel": {"skeep", "far_hi"},
                                       "_rows_kernel": {"from_pos"}},
    "flide.backbones.qwen4.hc": {"_gdn_out_kernel": {"T"}},
    "flide.kernels.attention": {"_attention_fwd": {"Tq", "sqr_c"}},
    "flide.kernels.attention_gl": {"_attention_gl": {"sqr_c"}},
    "flide.kernels.attention_gl120": {"_attention_gl120": {"sqr_c"}},
    "flide.backbones.qwen2.ops": {"_cached_kv": {"C"}},
    # the SM count follows the card: one bundle serves every card of an architecture, whatever its SM count
    "flide.kernels.invariant": {"_mm_tma_kernel": {"M", "NUM_SMS"}},
    "flide.kernels.fp8_invariant": {"_mm_tma_kernel": {"M", "NUM_SMS"}},
    "flide.kernels.int8": {"_mm_tma_kernel": {"M", "NUM_SMS"}},
}


def unspecialized(module: str) -> dict[str, set]:
    tree = ast.parse(Path(find_spec(module).origin).read_text())
    out = {}
    for f in ast.walk(tree):
        if isinstance(f, ast.FunctionDef):
            for d in f.decorator_list:
                if isinstance(d, ast.Call) and getattr(d.func, "attr", None) == "jit":
                    out[f.name] = {ast.literal_eval(e) for kw in d.keywords if kw.arg == "do_not_specialize"
                                   for e in kw.value.elts}
                elif getattr(d, "attr", None) == "jit":
                    out[f.name] = set()
    return out


def main():
    fails = 0
    for module, kernels in WANT.items():
        have = unspecialized(module)
        for name, args in kernels.items():
            ok = name in have and args <= have[name]
            fails += not ok
            print(f"{'PASS' if ok else 'FAIL'} {module}.{name} leaves {sorted(args)} unspecialized"
                  + ("" if ok else f" (has {sorted(have.get(name, set()))})"))
    print("ALL PASS" if not fails else f"{fails} FAILED")
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()

# SPDX-License-Identifier: Apache-2.0
