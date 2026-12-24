"""Run with python -m benchmarks.l4_accum on NVIDIA L4."""
import json
import statistics

import torch

from flide import settings
from flide.kernels.fp8 import Fp8Weight, quantize_rows


def run(seed, m, k, n):
    torch.manual_seed(seed)
    x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
    w = torch.randn(n, k, device="cuda", dtype=torch.bfloat16)
    ref = x.float() @ w.float().T
    q, s = quantize_rows(x)
    weights = []
    for enabled in (False, True):
        settings.l4_fast_accum = enabled
        weight = Fp8Weight.from_weight(w)
        assert weight.fast_accum == enabled
        weights.append(weight)
        for _ in range(10):
            weight.scaled(q, s)
    torch.cuda.synchronize()
    times = [[], []]
    answers = [None, None]
    metrics = []
    for r in range(10):
        for i in (r % 2, 1 - r % 2):
            start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
            start.record()
            for _ in range(50):
                y = weights[i].scaled(q, s)
            end.record()
            end.synchronize()
            times[i].append(start.elapsed_time(end) / 50)
            if not y.isfinite().all():
                raise ValueError("nonfinite output")
            answers[i] = y.argmax(1)
            delta = (y.float() - ref).abs()
            metrics.append(dict(round=r, fast=bool(i), mae=delta.mean().item(), max_abs=delta.max().item(),
                                flips_fp32=(answers[i] != ref.argmax(1)).sum().item()))
        metrics.append(dict(round=r, flips_ab=(answers[0] != answers[1]).sum().item(), rows=m))
    print(json.dumps(dict(seed=seed, shape=[m, k, n], ms=times, median_ms=list(map(statistics.median, times)),
                          metrics=metrics, errors=0)))


if __name__ == "__main__":
    if not torch.cuda.is_available() or torch.cuda.get_device_name() != "NVIDIA L4":
        raise SystemExit("Requires NVIDIA L4")
    torch.backends.cuda.matmul.allow_tf32 = False
    print(json.dumps(dict(gpu=torch.cuda.get_device_name(), torch=torch.__version__, cuda=torch.version.cuda)))
    errors = 0
    for seed in range(3):
        for m in (16, 512, 4096):
            try:
                run(seed, m, 2048, 1024)
            except Exception as exc:
                errors += 1
                print(json.dumps(dict(seed=seed, m=m, error=str(exc))))
    print(json.dumps(dict(errors=errors, cases=9)))
    raise SystemExit(bool(errors))
