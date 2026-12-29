"""Opt-in SM75 exact attention against a two-source float32 reference."""
import os
import sys
from pathlib import Path
from unittest.mock import patch

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main():
    if not torch.cuda.is_available() or torch.version.hip or torch.cuda.get_device_capability() != (7, 5):
        print("SKIP: needs SM75")
        return

    from flide.kernels import attention as a

    torch.manual_seed(87)
    os.environ["FLIDE_ATTENTION"] = "sdpa"
    qr = torch.tensor([[0, 3, 1, 5], [1, 2, 0, 0], [0, 0, 2, 4], [0, 0, 0, 0]],
                      dtype=torch.int32, device="cuda").T
    cfg = dict(BLOCK_M=32, BLOCK_N=32, num_warps=8, num_stages=1)
    ranges = a.block_ranges(*qr, 32, 32, exact=True)
    meta = (qr[0],) * 3
    scale = torch.tensor([1., .5, .75, 2.], device="cuda", dtype=torch.float16)
    for d, heads in ((64, 4), (128, 2)):
        q, k1, v1, k2, v2 = (torch.randn(n, h, d, device="cuda", dtype=torch.float16)
                              for n, h in ((4, 4), (3, heads), (3, heads), (5, heads), (5, heads)))
        args = (q, k1, v1, k2, v2, meta, meta, meta, ranges, .07)
        out = torch.empty_like(q)
        with patch.object(a, "_sdpa", wraps=a._sdpa) as call:
            assert a.attention(*args, cfg=cfg, qranges=qr, q_scale=scale, out=out) is out
            call.assert_called_once()
        for i, (lo, hi, start, end) in enumerate(qr.T.tolist()):
            k, v = (torch.cat((x[lo:hi], y[start:end])).float().repeat_interleave(4 // heads, dim=1)
                    for x, y in ((k1, k2), (v1, v2)))
            scores = ((q[i] * scale[i]).float() * k).sum(-1) * .07
            ref = (scores.softmax(0)[..., None] * v).sum(0)
            torch.testing.assert_close(out[i].float(), ref, atol=.002, rtol=.002)
        assert not out[-1].count_nonzero()

    with patch.object(a, "_attention_fwd") as kernel:
        for exact, window in ((None, 0), (qr, 2)):
            a.attention(*args, cfg=cfg, qranges=exact, window=window)
        with patch.object(a.settings, "batch_invariant", True):
            a.attention(*args, cfg=cfg, qranges=qr)
        with patch.object(torch.cuda, "get_device_capability", return_value=(8, 0)):
            a.attention(*args, cfg=cfg, qranges=qr)
        os.environ["FLIDE_ATTENTION"] = "triton"
        a.attention(*args, cfg=cfg, qranges=qr)
        assert kernel.__getitem__.return_value.call_count == 5
    print("PASS")


if __name__ == "__main__":
    main()

# SPDX-License-Identifier: Apache-2.0
