"""A CUDA graph capture that fails (a host sync inside it, or no memory, through backbones/parallel.capturing) leaves what
follows as it was: the stream current before it, copies from the host, eager work, and later captures, which replay
right.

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
    sync = lambda: (x * 2).sum().item()   # noqa: E731  (a host sync: no graph holds it)
    big = lambda: (x * 2, torch.empty(2 ** 50, dtype=torch.uint8, device="cuda"))   # noqa: E731
    for mode, bad in (("global", sync), ("thread_local", sync), ("global", big), ("thread_local", big)):
        g = torch.cuda.CUDAGraph()
        try:
            with capturing(g, mode=mode):
                bad()
            failed = None
        except RuntimeError as exc:
            failed = exc
        name = f"{mode}, {'a host sync' if bad is sync else 'out of memory'}"
        check(f"{name}: the capture fails", isinstance(failed, RuntimeError if bad is sync else torch.OutOfMemoryError))
        check(f"{name}: the stream current before it is current again, not capturing",
              torch.cuda.current_stream() == before and not torch.cuda.is_current_stream_capturing())
        check(f"{name}: a copy from the host and eager work after it", torch.arange(4).to("cuda").sum().item() == 6
              and (x * 5).sum().item() == 5 * x.numel())
        g2 = torch.cuda.CUDAGraph()
        with capturing(g2, mode=mode):
            y = x * 3
        x.fill_(2)
        g2.replay()
        torch.cuda.synchronize()
        check(f"{name}: a later capture replays right", torch.equal(y, torch.full_like(x, 6)))
        x.fill_(1)
    print("ALL PASS" if fails == 0 else f"{fails} FAILED")
    return fails


if __name__ == "__main__":
    sys.exit(main())

# SPDX-License-Identifier: Apache-2.0
