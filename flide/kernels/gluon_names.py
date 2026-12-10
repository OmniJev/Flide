"""Gluon's old copy names on a Triton that dropped them. Triton 3.9 renamed async_copy_global_to_shared to async_load
and the TMA async_copy_shared_to_global to async_store; Triton 3.8 has both names for one function. The Gluon kernels
keep the old names, so their source, and with it their keys in the Triton 3.8 bundles, stays as it is; under 3.9 each
kernel module swaps its copy modules for ones that carry the old names as well, at the end of the module. Each such
module goes into sys.modules, so the interpreter clears it at exit before Triton's bindings check for leaks (a module
outside it kept their objects alive past that check: nanobind printed a leak report at every exit under Triton 3.9)."""
import sys
from types import ModuleType

_RENAMED = {"async_copy_global_to_shared": "async_load", "async_copy_shared_to_global": "async_store"}


def with_old_names(mod):
    """mod itself when its old names still are its new ones, else a module of the same contents with the old names
    pointing at the new functions."""
    missing = {old: new for old, new in _RENAMED.items()
               if hasattr(mod, new) and getattr(mod, old, None) is not getattr(mod, new)}
    if not missing:
        return mod
    key = mod.__name__ + ".with_old_names"
    if key in sys.modules:
        return sys.modules[key]
    out = ModuleType(mod.__name__, mod.__doc__)
    out.__dict__.update(mod.__dict__)
    for old, new in missing.items():
        setattr(out, old, getattr(mod, new))
    sys.modules[key] = out
    return out

# SPDX-License-Identifier: Apache-2.0
