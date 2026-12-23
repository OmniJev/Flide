"""Rows copied inside the context buffer (kernels/context.py) against the same copies in torch, on the GPU: runs of any
length up to ROWS, from and to any row, in the number types and head shapes the backbones have; an empty list leaves the
buffer as it is.

    python tests/test_context_rows.py
"""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main():
    if not torch.cuda.is_available():
        print("SKIP: needs a GPU")
        return
    from flide.kernels.context import ROWS, copy_rows

    gen = torch.Generator().manual_seed(0)
    fails = 0
    for dtype in (torch.bfloat16, torch.float16, torch.float32):
        for heads, dim in ((2, 256), (4, 256), (8, 128), (3, 72)):
            K, V = (torch.randn(8192, heads, dim, generator=gen).to("cuda", dtype) for _ in range(2))
            k, v = K.clone(), V.clone()
            runs = torch.zeros(3, 200, dtype=torch.int32)
            for i in range(60):   # sources in the first half of the buffer, a block of the second half for each target
                n = int(torch.randint(1, ROWS + 1, (), generator=gen)) if i % 3 else ROWS
                src = int(torch.randint(0, 4096 - n, (), generator=gen))
                dst = 4096 + 68 * i + int(torch.randint(0, 4, (), generator=gen))
                runs[:, i] = torch.tensor([src, dst, n])
                k[dst: dst + n], v[dst: dst + n] = K[src: src + n], V[src: src + n]
            copy_rows(K, V, torch.zeros_like(runs).cuda())
            still = bool((K[4096:] != k[4096:]).any())
            copy_rows(K, V, runs.cuda())
            ok = still and torch.equal(K, k) and torch.equal(V, v)
            fails += not ok
            print(f"{'PASS' if ok else 'FAIL'} {dtype} {heads} heads of {dim}")
    print("ALL PASS" if not fails else f"{fails} FAILED")
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()

# SPDX-License-Identifier: Apache-2.0
