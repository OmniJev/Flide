"""Platforms other packages add. A device flide does not run itself comes from the package that registers its name
in the `flide.platforms` entry point group: the name is the part of --device before the colon (`--device demo:0`
asks for the platform registered as `demo`), and the platform is loaded only when its device is chosen. The entry
point names a module with four functions:

    check_device(device)         the runtime and the device usable, before a model is downloaded
    set_device(device)           the device of the calling thread: the thread that builds the engine, then the
                                 server's batch thread
    validate_runtime(*, batch_invariant, adapters, prefill_chunk, session_cache_gb, share)
                                 ValueError for a setting the platform does not run
    load_backbone(model_dir, *, config, family, device, dtype, tp_size, options)
                                 the model's weights on the device, as a backbones.base.Backbone

Planning requests, batching them and reading the answers stay flide's: the backbone's forward takes the packed
micro-batches every backbone takes (backbones/pack.py). The platform quantizes in load_backbone, from `quantize` in
its options. cuda and mlx are built in; a device no package registers runs as a torch device, on the backbones the
`flide.backbones` group adds."""
from __future__ import annotations

from importlib import metadata

GROUP = "flide.platforms"
BUILTIN = ("cuda", "mlx")
HOOKS = ("check_device", "set_device", "validate_runtime", "load_backbone")
_loaded: dict = {}


def name(device) -> str:
    """The platform name of a device: what --device holds before its colon."""
    return str(device).partition(":")[0]


def get(device):
    """The platform module of `device`, or None for a device flide runs itself or one no package registers."""
    n = name(device)
    if n in BUILTIN:
        return None
    if n not in _loaded:
        eps = [ep for ep in metadata.entry_points(group=GROUP) if ep.name == n]
        if len(eps) > 1:
            raise RuntimeError(f"several packages register the platform {n!r}: "
                               f"{', '.join(ep.value for ep in eps)}; uninstall all but one")
        mod = eps[0].load() if eps else None
        missing = [h for h in HOOKS if mod is not None and not callable(getattr(mod, h, None))]
        if missing:
            raise RuntimeError(f"the platform {n!r} ({eps[0].value}) has no {', '.join(missing)}")
        _loaded[n] = mod
    return _loaded[n]

# SPDX-License-Identifier: Apache-2.0
