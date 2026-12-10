"""Float8 experts with block scales (kernels/moe_block8.py, the official FP8 checkpoints' 128 x 128 blocks): the rows'
float8 scaling against the same arithmetic in torch, the experts' products against the dequantized weights in float32,
and the loader's assembly of one expert's split projections into the fused experts. Without a GPU the scales and the
assembly only, in Triton's interpreter. The references divide on the CPU: PyTorch on a GPU divides by a number through
its reciprocal, a bit off the quotient the kernel rounds to.

    PYTHONPATH=. python tests/test_moe_block8.py
"""
import math
import os
import sys
from pathlib import Path

import torch

FLOAT8 = torch.cuda.is_available() and not torch.version.hip and torch.cuda.get_device_capability() >= (8, 9)
if not FLOAT8:   # no GPU, or one without float8 products (A40, MI210): Triton's interpreter on the CPU
    os.environ.setdefault("TRITON_INTERPRET", "1")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from flide.backbones.load import _block_expert  # noqa: E402
from flide.kernels import moe  # noqa: E402
from flide.kernels.moe_block8 import GROUP, quantize_groups  # noqa: E402
from flide.kernels.pointwise import swiglu  # noqa: E402

FP8 = torch.float8_e4m3fn
fails = 0


def check(name, ok, detail=""):
    global fails
    fails += not ok
    print(f"{'PASS' if ok else 'FAIL'} {name}{'' if ok else f' ({detail})'}")


def blocks_of(w: torch.Tensor):
    """[N, K] -> float8 [N, K] and scales [N / 128, K / 128] (amax / 448 a block)."""
    N, K = w.shape
    b = w.float().reshape(N // GROUP, GROUP, K // GROUP, GROUP)
    s = b.abs().amax(dim=(1, 3)).clamp(min=1e-10) / 448
    q = (b / s[:, None, :, None]).clamp(-448, 448).to(FP8).reshape(N, K)
    return q, s


def dequant(q: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
    return q.float().cpu() * s.cpu().repeat_interleave(GROUP, 0).repeat_interleave(GROUP, 1)


def rows_ref(x: torch.Tensor) -> torch.Tensor:
    """x rounded through float8 per 128 columns, back in float32 (on the CPU)."""
    g = x.float().cpu().reshape(x.shape[0], -1, GROUP)
    s = g.abs().amax(-1, keepdim=True).clamp(min=1e-10) / 448
    return ((g / s).clamp(-448, 448).to(FP8).float() * s).reshape(x.shape)


def main():
    torch.manual_seed(0)
    gpu = FLOAT8
    if torch.cuda.is_available() and not gpu:
        print("SKIP the products on this GPU (no float8 products): the checks run in Triton's interpreter on the CPU")
    if not gpu:   # the interpreter: tiles as on a card of 99 KB shared memory
        from flide.kernels import gpu as part

        part.smem = lambda device=None: 99 * 1024
    dev, dt = ("cuda", torch.bfloat16) if gpu else ("cpu", torch.bfloat16)
    x = (torch.randn(5, 3 * GROUP) * torch.tensor([1e-3, 1.0, 30.0]).repeat_interleave(GROUP)).to(dev, dt)
    q, s = quantize_groups(x)
    g = x.float().cpu().reshape(5, 3, GROUP)
    s_ref = g.abs().amax(-1).clamp(min=1e-10) / 448
    q_ref = (g / s_ref[..., None]).clamp(-448, 448).to(FP8).reshape(5, -1)
    check("rows to float8 per 128 columns: scales", torch.equal(s.cpu(), s_ref))
    if gpu:   # Triton's interpreter rounds to float8 its own way (124 to 64): the values and products on a GPU only
        check("rows to float8 per 128 columns: values",
              torch.equal(q.cpu().view(torch.uint8), q_ref.view(torch.uint8)))

    E, H, I, T, K = 6, 2 * GROUP, GROUP, 9, 2
    wgu = torch.randn(E, 2 * I, H, device=dev) / 16
    wd = torch.randn(E, H, I, device=dev) / 16
    gq, gs = zip(*(blocks_of(wgu[e]) for e in range(E)))
    dq, ds = zip(*(blocks_of(wd[e]) for e in range(E)))
    w = {"experts": torch.stack(gq), "experts_scale": torch.stack(gs), "experts_down": torch.stack(dq),
         "experts_down_scale": torch.stack(ds), "inter": I}
    x = torch.randn(T, H, device=dev).to(dt)
    ids = torch.stack([torch.randperm(E, device=dev)[:K] for _ in range(T)]).to(torch.int32)
    top = torch.softmax(torch.randn(T, K, device=dev), -1).to(dt)
    seen = []   # the gate and up products the kernel hands its activation, so each product is checked on its own input

    def act(gu, inter):
        seen.append(gu.clone())
        return swiglu(gu, inter)

    y = moe.experts(x, w, top, ids, act) if gpu else None
    ref_gu, ref = torch.empty(T * K, 2 * I), torch.empty(T * K, H)
    for t in range(T if gpu else 0):
        for k in range(K):
            e = int(ids[t, k])
            ref_gu[t * K + k] = (rows_ref(x[t: t + 1]) @ dequant(gq[e], gs[e]).T)[0].to(dt).float()
            a = swiglu(seen[0][t * K + k: t * K + k + 1], I)
            ref[t * K + k] = ((rows_ref(a) @ dequant(dq[e], ds[e]).T) * top[t, k].float().cpu())[0].to(dt).float()
    if gpu:   # float32 sums in another order, rounded to bfloat16: at most one step apart, a step at the largest value
        for name, got, want in (("gate and up", seen[0], ref_gu), ("down, weighted", y, ref)):
            step = 2.0 ** (math.floor(math.log2(want.abs().max().item())) - 7)
            gap = (got.float().cpu() - want).abs().max().item()
            check(f"{name} products against the dequantized weights in float32, largest gap {gap / step:.2f} bfloat16 "
                  f"steps of the largest value (<= 1)", gap <= step)

    fused = {}
    for e in range(E):
        q_e, s_e = blocks_of(wgu[e])
        _block_expert(fused, "mlp.experts.gate_up_proj", (E, 2 * I, H), e, slice(0, I), q_e[:I], s_e[: I // GROUP], "g")
        _block_expert(fused, "mlp.experts.gate_up_proj", (E, 2 * I, H), e, slice(I, None), q_e[I:], s_e[I // GROUP:],
                      "u")
    fq, fs = fused["mlp.experts.gate_up_proj"]
    check("split gate and up projections into the fused experts",
          torch.equal(fq.view(torch.uint8), w["experts"].view(torch.uint8)) and torch.equal(fs, w["experts_scale"]))
    print("ALL PASS" if fails == 0 else f"{fails} FAILED")
    return fails


if __name__ == "__main__":
    sys.exit(main())

# SPDX-License-Identifier: Apache-2.0
