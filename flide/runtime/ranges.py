"""Host-side key-range helpers shared by packing and attention kernels (no Triton import)."""
from .. import settings


def runs(ranges, by_row: bool = False) -> int:
    """Runs of consecutive rows of one group (see `block_ranges`) in host key ranges: [4, T], or [T, 4] with `by_row`."""
    import numpy as np

    r = np.asarray(ranges)
    if by_row:
        r = r.T
    if settings.batch_invariant:
        g = np.where(r[0] < r[1], r[0].astype(np.int64) * 2 ** 32 + np.where(r[2] < r[3], r[2].astype(np.int64) + 1, 0), -1)
    else:
        g = np.where(r[0] < r[1], 2 * r[0].astype(np.int64) + (r[2] < r[3]), -1)
    return 1 + int(np.count_nonzero(g[1:] != g[:-1])) if g.size else 0

# SPDX-License-Identifier: Apache-2.0
