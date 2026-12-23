"""A readout's product (formats/next_token.readout) gives the same bits every time it runs: on AMD torch's own does not
(kernels/gpu.loose_sums), rocBLAS adds a small float32 product up with atomics. With the batch-invariant products each row
has the same bits whatever other rows are read with it. Both hold on any thread, as the answers are read. Needs a GPU.

    python tests/test_readout_repeats.py
"""
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

from flide import settings
from flide.formats.next_token import readout
from flide.kernels import gpu


def main():
    if not torch.cuda.is_available():
        print("SKIP needs a GPU")
        return
    gpu.choose_blas()
    bad = 0
    with ThreadPoolExecutor(4) as threads:
        for size in (1024, 2560):
            for labels in (1, 2, 8, 16, 62):
                torch.manual_seed(labels)
                w = torch.randn(labels, size, device="cuda")
                for rows in (1, 4, 16, 64):
                    x = torch.randn(rows, size, device="cuda")
                    settings.batch_invariant = False
                    first = readout(x, w)
                    same = sum(threads.map(lambda _: torch.equal(readout(x, w), first), range(40)))
                    gap = float((first - x @ w.T).abs().max() / first.abs().max())
                    settings.batch_invariant = True
                    whole = readout(x, w)
                    alone = sum(threads.map(lambda i: torch.equal(readout(x[i: i + 1], w)[0], whole[i]), range(rows)))
                    ok = same == 40 and gap < 1e-5 and alone == rows
                    bad += not ok
                    print(f"{'PASS' if ok else 'FAIL'} {rows} rows of {size}, {labels} labels: {same} of 40 runs the same bits, "
                          f"{gap:.1e} from torch's product; batch-invariant, {alone} of {rows} rows the same alone")
    print("ALL PASS" if not bad else f"{bad} FAILED")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()

# SPDX-License-Identifier: Apache-2.0
