"""Process-wide settings, fixed before an engine is built.

`batch_invariant`: matrix products, attention tiles and the final norm that keep each request's numbers the same
whatever else shares its round, so a request gets the same bits at any load (`Engine(batch_invariant=True)`,
`--batch-invariant`; slower).

`max_media_bytes`: the largest image or video a request may carry, once decoded (`--max-media-mb`, 64 by default); read
from FLIDE_MAX_MEDIA_MB, so the planning processes of `serve --frontends` hold the same."""
import os

batch_invariant = False
experimental_prefix_tree = False
session_mark_dtype = "fp32"
max_media_bytes = int(float(os.environ.get("FLIDE_MAX_MEDIA_MB", "64")) * 2 ** 20)

VALID_MARK_DTYPES = ("fp32", "bf16")


def validate_prefix_tree_options(
    experimental: bool,
    mark_dtype: str,
    invariant: bool,
) -> str:
    """Validate --experimental-prefix-tree and --session-mark-dtype against --batch-invariant.

    Bit-exact fp32 checkpoints are the default; bf16 halves GDN mark HBM at the cost of small rounding
    drift and is therefore refused when --batch-invariant is enabled or when --experimental-prefix-tree is off.
    """
    if mark_dtype not in VALID_MARK_DTYPES:
        raise ValueError(f"--session-mark-dtype must be one of {VALID_MARK_DTYPES}, got {mark_dtype!r}")
    if mark_dtype == "bf16" and not experimental:
        raise ValueError("--session-mark-dtype bf16 requires --experimental-prefix-tree")
    if invariant and mark_dtype == "bf16":
        raise ValueError(
            "--session-mark-dtype bf16 cannot be combined with --batch-invariant: bf16 state compression "
            "changes rounding bits relative to an isolated full prefill. Use --session-mark-dtype fp32 or "
            "drop --batch-invariant."
        )
    return mark_dtype

# SPDX-License-Identifier: Apache-2.0
