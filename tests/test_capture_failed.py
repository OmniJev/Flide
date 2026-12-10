"""A CUDA graph capture that fails (a host sync inside it, through backbones/parallel.capturing) leaves what follows as
it was: the stream current before it, copies from the host, eager work, and later captures, which replay right.

    PYTHONPATH=. python tests/test_capture_failed.py
"""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from flide.backbones.parallel import capturing  # noqa: E402

fails = 0


def check(name, ok, detail=""):
    global fails
    fails += not ok
    print(f"{'PASS' if ok else 'FAIL'} {name}{'' if ok else f' ({detail})'}")


def main():
    if not torch.cuda.is_available():
        print("SKIP: needs a GPU")
        return 0
    x = torch.ones(64, device="cuda")
    before = torch.cuda.current_stream()
    for mode in ("global", "thread_local"):
        g = torch.cuda.CUDAGraph()
        try:
            with capturing(g, mode=mode):
                (x * 2).sum().item()   # a host sync: no graph holds it
            failed = None
        except RuntimeError as exc:
            failed = exc
        check(f"{mode}: the capture fails", failed is not None)
        check(f"{mode}: the stream current before it is current again, not capturing",
              torch.cuda.current_stream() == before and not torch.cuda.is_current_stream_capturing())
        check(f"{mode}: a copy from the host and eager work after it", torch.arange(4).to("cuda").sum().item() == 6
              and (x * 5).sum().item() == 5 * x.numel())
        g2 = torch.cuda.CUDAGraph()
        with capturing(g2, mode=mode):
            y = x * 3
        x.fill_(2)
        g2.replay()
        torch.cuda.synchronize()
        check(f"{mode}: a later capture replays right", torch.equal(y, torch.full_like(x, 6)))
        x.fill_(1)
    print("ALL PASS" if fails == 0 else f"{fails} FAILED")
    return fails


if __name__ == "__main__":
    sys.exit(main())

# SPDX-License-Identifier: Apache-2.0
