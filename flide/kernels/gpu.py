"""What the GPU this process runs on can do, asked in one place. Kernels and backbones ask these questions instead of
reading compute capabilities or the vendor's build of torch themselves, so supporting another part, or another
vendor's, is a change in this file.

NVIDIA parts answer as their compute capability says. AMD parts (a ROCm build of torch) answer from what they are:
ROCm reports an MI210 (gfx90a) as compute capability 9.0, which every NVIDIA test below would read as Hopper.
"""
from __future__ import annotations

import contextlib
import os

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

from .. import settings

AMD = torch.version.hip is not None

# compile options of the kernels whose masked and unmasked loops must give the same bits: ROCm's compiler contracts
# multiplies and adds into FMAs differently in the two, NVIDIA's the same way in both
SAME_BITS = {"enable_fp_fusion": False} if AMD else {}


def _cap(device=None) -> tuple[int, int]:
    return torch.cuda.get_device_capability(device)


def smem(device=None) -> int:
    """Shared memory (AMD: LDS) one block may ask for; the opt-in limit where the part has one."""
    p = torch.cuda.get_device_properties(device)
    n = getattr(p, "shared_memory_per_block_optin", None)
    return n if n is not None else getattr(p, "shared_memory_per_block", 0)


def sms(device=None) -> int:
    """Streaming multiprocessors (AMD: compute units), the count persistent kernels size their grids by."""
    return torch.cuda.get_device_properties(device).multi_processor_count


def memory(device=None) -> int:
    """The part's memory in bytes."""
    return torch.cuda.get_device_properties(device).total_memory


def big_smem(device=None) -> bool:
    """The shared memory of H100, H200 and B200 (about 227 KB), which the widest tiles need."""
    return smem(device) >= 160 * 1024


def fit_stages(stages: int, device=None) -> int:
    """A kernel's software-pipelining stages, at most two on a part with under 96 KB of shared memory (AMD's MI200 and
    MI300 have 64 KB; every NVIDIA part from Ampere on has 99 KB or more). The stages only overlap loads with
    products: a row's sums stay the same."""
    return min(stages, 2) if smem(device) < 96 * 1024 else stages


def tma(device=None) -> bool:
    """NVIDIA's tensor memory accelerator: Hopper and later."""
    return not AMD and _cap(device)[0] >= 9


def hopper_or_later(device=None) -> bool:
    return not AMD and _cap(device)[0] >= 9


def sm90(device=None) -> bool:
    """Hopper itself (H100, H200: sm_90), where wgmma and the Hopper Gluon kernels (kernels/moe_sm90.py) run."""
    return not AMD and _cap(device) == (9, 0)


def blackwell(device=None) -> bool:
    """B200-class and later (compute capability 10 and up)."""
    return torch.cuda.is_available() and not AMD and _cap(device)[0] >= 10


def consumer_blackwell(device=None) -> bool:
    """RTX 50, RTX PRO 6000 (sm_120 and up)."""
    return not AMD and _cap(device) >= (12, 0)


def mma_sync_small(device=None) -> bool:
    """An NVIDIA part whose tensor cores take mma.sync and whose blocks get about 100 KB of shared memory: RTX 30 and
    A40 (sm_86), RTX 40, L4 and L40S (sm_89), RTX 50 and RTX PRO 6000 (sm_120), DGX Spark (sm_121). Attention there
    runs the Gluon kernel (kernels/attention_gl.py)."""
    return not AMD and _cap(device) >= (8, 6) and not big_smem(device)


def a100(device=None) -> bool:
    return not AMD and _cap(device) == (8, 0)


def fp8(device=None) -> bool:
    """float8 (e4m3fn) products: NVIDIA Ada and later. MI210 has no float8, and MI300's is the fnuz format."""
    if _off(device):
        return _interpreted()
    return torch.cuda.is_available() and not AMD and _cap(device) >= (8, 9)


def sm75(device=None) -> bool:
    """Turing (Tesla T4, RTX 20: sm_75)."""
    return not AMD and _cap(device) == (7, 5)


def sm86(device=None) -> bool:
    """Ampere's sm_86 (A40, A10, A6000, RTX 30)."""
    return not AMD and _cap(device) == (8, 6)


def sm89(device=None) -> bool:
    """Ada itself (RTX 40, L4, L40S: sm_89)."""
    return not AMD and _cap(device) == (8, 9)


def int8(device=None) -> bool:
    """int8 products with int32 sums: NVIDIA Ampere and later, AMD CDNA."""
    if _off(device):
        return _interpreted()
    return torch.cuda.is_available() and (AMD or _cap(device) >= (8, 0))


def _off(device) -> bool:
    """A device given that is not a GPU of torch's (the CPU, a platform's)."""
    return device is not None and str(device).partition(":")[0] != "cuda"


def _interpreted() -> bool:
    """Triton's interpreter runs the kernels on the CPU (TRITON_INTERPRET=1, as the tests run them)."""
    return os.environ.get("TRITON_INTERPRET") == "1"


def choose_blas() -> None:
    """torch's library for the matmuls of this process. On ROCm rocBLAS: hipBLASLt (ROCm's default) sums a row's
    products in an order that depends on how many rows the product has, so a question answered in a graph and the same
    question packed with others differ, and on MI210 it lands further from a float32 referee (Qwen2.5-1.5B, 16 rows
    each of MultiRC, RACE and QuALITY: 199, 63 and 1 questions differing between the two, against 0, 30 and 0 with
    rocBLAS, at the same speed). NVIDIA builds are left as they are."""
    if AMD:
        torch.backends.cuda.preferred_blas_library("cublas")   # the name stands for rocBLAS on ROCm


def loose_sums(device) -> bool:
    """Whether torch's float32 product of a few rows, a readout's, sums in another order at every run here, so its last
    digits change: rocBLAS adds such a product up with atomics, which PyTorch lets it do unless all of torch is made
    deterministic (and then every index copy sorts)."""
    return AMD and device.type == "cuda"


def own_miopen() -> None:
    """MIOpen, AMD's convolutions, with its databases in this user's own folder, unless the environment names one.
    PyTorch's builds keep them in /tmp, where another user's files stop every convolution on a shared machine."""
    if not AMD:
        return
    own = settings.cache_home() / "miopen"
    try:
        own.mkdir(parents=True, exist_ok=True)
    except OSError:   # a home that cannot be written: as PyTorch has it
        return
    for name in ("MIOPEN_USER_DB_PATH", "MIOPEN_CUSTOM_CACHE_DIR"):
        os.environ.setdefault(name, str(own))


def tower_attention(device):
    """The attention kernels a transformers tower (an image or audio encoder) runs with on a GPU: memory-efficient,
    then math. cuDNN's, which PyTorch picks otherwise on Hopper, builds a plan for every new input length (about
    50 ms on an H200), and with another job on the GPU it gave other bits in another process (LFM2-VL's image
    tower, 72-wide heads, on H100 and H200)."""
    if _off(device):
        return contextlib.nullcontext()
    return sdpa_kernel([SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH])

# SPDX-License-Identifier: Apache-2.0
