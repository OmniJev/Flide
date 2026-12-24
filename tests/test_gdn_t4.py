"""Check the opt-in T4 split launch against the fused recurrence and the caller's split path.

    PYTHONPATH=. python tests/test_gdn_t4.py
"""
import os
from unittest.mock import patch

import torch

from flide.kernels import gdn


def check(tokens, prefix, enabled):
    def rand(*shape):
        return torch.randn(*shape, device="cuda")

    q, k = [torch.nn.functional.normalize(rand(1, tokens, 4, 128), dim=-1).half() for _ in range(2)]
    v = rand(1, tokens, 16, 128).half()
    cu = torch.tensor([0, prefix, tokens], device="cuda")
    chunks = torch.tensor([(i, j) for i, length in enumerate((prefix, tokens - prefix))
                           for j in range(length // 64)], device="cuda")
    args = (q, k, v, rand(1, tokens, 16).half(), rand(1, tokens, 16).sigmoid(), rand(16).abs(), rand(16),
            cu, chunks, (1,), torch.zeros(1, dtype=torch.int32, device="cuda"))
    with patch.dict(os.environ, FLIDE_GDN=""):
        expected = gdn.flat(*args)
    for split in (False, True):
        with patch.dict(os.environ, FLIDE_GDN="t4"), patch.object(gdn, "chunk_o", wraps=gdn.chunk_o) as output:
            actual = gdn.flat(*args, split=split)
            assert output.called == (enabled or split)
            if output.called:
                cfg = dict(BV=32, num_warps=8, num_stages=1) if enabled else None
                assert output.call_args.kwargs["cfg"] == cfg
        for x, y in zip(expected, actual):
            assert torch.isfinite(y).all() and torch.equal(x, y)


if __name__ == "__main__":
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (7, 5):
        print("SKIP: needs SM75")
    else:
        torch.manual_seed(42)
        for size in (512, 1024, 2048, 4096):
            check(size, size, True)
            check(size, size // 2, True)
        check(256, 128, False)
        print("PASS")

# SPDX-License-Identifier: Apache-2.0
