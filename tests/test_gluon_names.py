"""The Gluon kernels' copy calls resolve to the copies the installed Triton has, under the names the kernels use (no GPU
needed): Triton 3.9 renamed them, and the kernels keep the old names (Triton 3.7 and earlier have those only)."""
from types import ModuleType

from flide.kernels.gluon_names import with_old_names


def test_a_module_with_both_names_is_kept():
    mod = ModuleType("m")
    mod.async_load = object()
    mod.async_copy_global_to_shared = mod.async_load
    assert with_old_names(mod) is mod


def test_a_module_without_the_old_name_gets_it():
    mod = ModuleType("m")
    mod.async_load, mod.async_store, mod.wait = object(), object(), object()
    mod.async_copy_global_to_shared = object()   # as Triton 3.9 has it, a function that raises
    out = with_old_names(mod)
    assert out is not mod and type(out) is ModuleType
    assert out.async_copy_global_to_shared is mod.async_load
    assert out.async_copy_shared_to_global is mod.async_store
    assert out.wait is mod.wait


def test_the_kernels_use_the_installed_copies():
    try:
        from flide.kernels import attention_gl, attention_gl120, gdn_sm90, moe_sm90
    except ImportError as e:   # a Triton without Gluon
        print("SKIP:", e)
        return
    for mod in (attention_gl.cp, attention_gl120.cp, gdn_sm90.async_copy, moe_sm90.async_copy, moe_sm90.tma):
        new = getattr(mod, "async_load", None)   # Triton 3.7 and earlier have the old name only
        assert new is None or mod.async_copy_global_to_shared is new, mod.__name__

# SPDX-License-Identifier: Apache-2.0
