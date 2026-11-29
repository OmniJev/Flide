"""attention_gl120 against attention_gl on an SM12x GPU (RTX 50, RTX PRO 6000, DGX Spark): the same bits at head dims
256 and 128 on a prefix and a question stream, with the value rows contiguous and as a view of a wider projection
output, as the decoders hand them over.

    python tests/test_attention_gl120.py
"""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from flide.kernels import attention as ak, attention_gl, attention_gl120, gpu


def stream(prefix, branches, length, dev):
    """Per query (lo1, hi1, lo2, hi2): a prefix causal on itself, then branches that see the prefix and their own
    tokens."""
    T = prefix + branches * length
    pos = torch.arange(T, device=dev, dtype=torch.int32)
    zero = torch.zeros_like(pos)
    hi1 = torch.where(pos < prefix, pos + 1, torch.full_like(pos, prefix))
    start = prefix + (pos - prefix).clamp(min=0) // length * length
    lo2 = torch.where(pos < prefix, zero, start)
    hi2 = torch.where(pos < prefix, zero, pos + 1)
    return T, (zero, hi1, lo2, hi2)


def main():
    dev = torch.device("cuda:0")
    torch.manual_seed(0)
    fails = 0
    for D, H, Hk in ((256, 16, 2), (128, 16, 4)):
        cfg = ak.config(dev, torch.bfloat16, D)
        T, r = stream(1500, 12, 40, dev)
        q = torch.randn(T, H, D, device=dev, dtype=torch.bfloat16)
        k = torch.randn(T, Hk, D, device=dev, dtype=torch.bfloat16)
        wide = torch.randn(T, 3 * Hk * D, device=dev, dtype=torch.bfloat16)
        view = wide[:, Hk * D: 2 * Hk * D].view(T, Hk, D)   # rows strided as a fused projection's output
        R = ak.block_ranges(*r, cfg["BLOCK_M"], cfg["BLOCK_N"], exact=True)
        qr = torch.stack(r)
        for name, v in (("contiguous values", view.contiguous()), ("values a projection view", view)):
            a = attention_gl.attention(q, k, v, k, v, R, qr, D ** -0.5, cfg)[1]
            b = attention_gl120.attention(q, k, v, k, v, R, qr, D ** -0.5, cfg)[1]
            same = bool(torch.equal(a, b))
            fails += not same
            print(f"{'PASS' if same else 'FAIL'} d{D} {H}/{Hk} heads, {T} queries, {name}: "
                  f"{'same bits' if same else f'max diff {float((a.float() - b.float()).abs().max()):.2e}'}")
    print("ALL PASS" if not fails else f"{fails} FAILED")
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    if not torch.cuda.is_available() or not gpu.consumer_blackwell():   # the kernel is for SM12x parts
        print("SKIP: needs an SM12x GPU")
        raise SystemExit(0)
    main()

# SPDX-License-Identifier: Apache-2.0
