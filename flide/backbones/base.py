from __future__ import annotations

import time
from typing import Any, ClassVar


class Backbone:
    model_types: ClassVar[tuple[str, ...]] = ()
    # runs plans with block attention (formats.base.Plan.attention "blocks")
    block_attention: ClassVar[bool] = False
    # runs plans whose prefix alone is read both ways (formats.base.Plan.attention "prefix")
    prefix_attention: ClassVar[bool] = False
    # saves and resumes prefix states (the session cache); without, the cache stays empty
    session_states: ClassVar[bool] = True
    # a long prefix may run in chunks (Engine prefill_chunk), each resuming from the state the one before saved, with
    # the same bits as a whole prefill under the batch-invariant products; off unless a backbone says so
    chunked_prefill: ClassVar[bool] = False
    # embeds media inside the branches (formats.base.Plan.branch_media) with `embed_media`
    branch_media: ClassVar[bool] = False

    device: Any
    dtype: Any
    num_layers: int

    @classmethod
    def load(cls, model_dir: str, device: str = "cuda:0", dtype: str = "bfloat16", **options) -> "Backbone":
        raise NotImplementedError

    def output_head(self) -> tuple[Any, Any]:
        """(weight [vocab, hidden], bias or None) of the output head, for families that read it."""
        raise NotImplementedError

    def embed_media(self, values: list) -> Any:
        """The embeddings [rows, hidden] of branch media values (formats.base.Plan.branch_media), each value's rows in
        order, the values one after another; a backbone with `branch_media` has it."""
        raise NotImplementedError

    def forward(self, batch, pad_to: int | None = None) -> dict:
        """Hidden states at `batch.reads`: {layer key: [rows, hidden]}, rows in the order of the index tensor."""
        raise NotImplementedError


def capture_progress(i: int, n: int, t0: float, what: str, log_fn) -> None:
    """A line at every quarter of a capture, so a first start that compiles its kernels shows that it moves."""
    step = max(1, n // 4)
    if i < n and i % step == 0:
        log_fn(f"captured {i} of {n} {what}, {time.perf_counter() - t0:.0f}s so far")


def stamp_eps(model, eps: float) -> None:
    """Every RMSNorm of `model` (a module whose class name ends in RMSNorm or RMSNormGated) takes `flide_eps`, which
    `norm_eps` reads: the module's own epsilon under either name transformers has given it (Gemma 4's `eps` became
    `variance_epsilon` in 5.25), else the model config's `eps`, which transformers builds them with. Read once at load,
    so a later rename of the attribute reaches no kernel."""
    for m in model.modules():
        if type(m).__name__.endswith(("RMSNorm", "RMSNormGated")):
            own = next((v for v in (getattr(m, "eps", None), getattr(m, "variance_epsilon", None))
                        if isinstance(v, (int, float))), None)
            m.flide_eps = float(eps if own is None else own)


def norm_eps(m) -> float:
    """A norm's epsilon: the config's, stamped at load (`stamp_eps`), else whichever name the module gives it."""
    v = getattr(m, "flide_eps", None)
    if v is None:
        v = getattr(m, "eps", None)
    return float(v if isinstance(v, (int, float)) else m.variance_epsilon)

# SPDX-License-Identifier: Apache-2.0
