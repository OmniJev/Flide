"""Startup checks that turn the usual CUDA setup failures into one line the user can act on."""
from __future__ import annotations

import ctypes
import os
import platform
import re
import sys
from importlib.metadata import PackageNotFoundError, requires
from pathlib import Path

from .. import platforms

TORCH_INDEX = "https://download.pytorch.org/whl/"

GIB = 2 ** 30
WORKER_BYTES = GIB   # memory one planner process may take (about 0.55 GiB resident, measured on Qwen3.5)


def _cgroup_dirs(cgroup_root: str = "/sys/fs/cgroup", proc: str = "/proc/self/cgroup") -> list[Path]:
    """This process's cgroup v2 directory and its parents up to the root, innermost first; [] without cgroup v2."""
    root = Path(cgroup_root)
    try:
        rel = next(line[3:].strip() for line in Path(proc).read_text().splitlines() if line.startswith("0::"))
    except (OSError, StopIteration):
        return []
    d = root / rel.lstrip("/")
    dirs = []
    while True:
        dirs.append(d)
        if d == root or root not in d.parents:
            break
        d = d.parent
    return [x for x in dirs if x.is_dir()]


def _read(p: Path) -> str | None:
    try:
        return p.read_text().strip()
    except OSError:
        return None


def usable_cpus(cgroup_root: str = "/sys/fs/cgroup", proc: str = "/proc/self/cgroup") -> int:
    """CPUs this process may run on: its affinity mask, cut to the tightest cgroup CPU quota (v2 cpu.max or v1
    cfs_quota_us), so a container that sees the host's cores counts only what it was given."""
    try:
        n = len(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        n = os.cpu_count() or 1
    quotas = []
    for d in _cgroup_dirs(cgroup_root, proc):
        parts = (_read(d / "cpu.max") or "").split()
        if len(parts) == 2 and parts[0] != "max":
            quotas.append(int(parts[0]) / int(parts[1]))
    v1 = Path(cgroup_root) / "cpu"
    q, period = _read(v1 / "cpu.cfs_quota_us"), _read(v1 / "cpu.cfs_period_us")
    if q and period and q.lstrip("-").isdigit() and int(q) > 0 and int(period) > 0:
        quotas.append(int(q) / int(period))
    if quotas:
        n = min(n, max(1, int(min(quotas))))
    return max(1, n)


def free_memory(cgroup_root: str = "/sys/fs/cgroup", proc: str = "/proc/self/cgroup",
                meminfo: str = "/proc/meminfo") -> int | None:
    """Bytes this process can still take: MemAvailable, cut to the room left under the tightest cgroup memory limit
    (v2 memory.max less memory.current, or v1 limit_in_bytes less usage_in_bytes); None when nothing says."""
    room = []
    for line in (_read(Path(meminfo)) or "").splitlines():
        if line.startswith("MemAvailable:"):
            room.append(int(line.split()[1]) * 1024)
    for d in _cgroup_dirs(cgroup_root, proc):
        limit, used = _read(d / "memory.max"), _read(d / "memory.current")
        if limit and limit.isdigit() and used and used.isdigit():
            room.append(int(limit) - int(used))
    v1 = Path(cgroup_root) / "memory"
    limit, used = _read(v1 / "memory.limit_in_bytes"), _read(v1 / "memory.usage_in_bytes")
    if limit and limit.isdigit() and used and used.isdigit() and int(limit) < 2 ** 60:
        room.append(int(limit) - int(used))
    return max(0, min(room)) if room else None


def default_workers(cpus: int | None = None, free: int | None = -1) -> int:
    """Planner processes for `run` when the caller names none: the usable CPUs less two (one for the GPU loop, one
    spare), and no more than the free memory holds at `WORKER_BYTES` each."""
    cpus = usable_cpus() if cpus is None else cpus
    free = free_memory() if free == -1 else free
    n = cpus - 2
    if free is not None:
        n = min(n, free // WORKER_BYTES)
    return max(1, int(n))


def driver_version() -> str | None:
    """The loaded NVIDIA kernel driver's version, or None when no driver is loaded."""
    p = Path("/proc/driver/nvidia/version")
    if not p.is_file():
        return None
    for word in p.read_text().split():
        parts = word.split(".")
        if len(parts) >= 2 and all(x.isdigit() for x in parts):
            return word
    return "unknown"


def driver_cuda() -> tuple[int, int] | None:
    """The newest CUDA version the loaded driver runs (cuDriverGetVersion: 12090 -> (12, 9)), or None."""
    try:
        v = ctypes.c_int()
        if ctypes.CDLL("libcuda.so.1").cuDriverGetVersion(ctypes.byref(v)) != 0:
            return None
    except (OSError, AttributeError):
        return None
    return v.value // 1000, v.value % 1000 // 10


def torch_install(have: tuple[int, int] | None) -> str:
    """The command that installs a CUDA build of PyTorch the driver runs (cu132 or cu130 on a CUDA 13 driver, else
    cu126), within the torch range this package requires, so the index's newest torch cannot fall outside it."""
    tag = "cu132" if have is not None and have >= (13, 2) else "cu130" if have is not None and have >= (13, 0) else "cu126"
    return f'pip install --force-reinstall "{torch_spec()}" --index-url {TORCH_INDEX}{tag}'


def torch_spec() -> str:
    """This package's PyTorch requirement ("torch>=2.14,<2.15"), or "torch" when the package is not installed."""
    try:
        deps = requires(__name__.split(".")[0]) or []
    except PackageNotFoundError:
        deps = []
    return next((d.split(";")[0].replace(" ", "") for d in deps if re.match(r"torch(?![\w.-])", d)), "torch")


def torch_outside(version: str, spec: str) -> bool:
    """Whether a PyTorch version falls outside a requirement such as "torch>=2.14,<2.15". A local tag (+cu126) and a
    pre-release (2.15.0a0, as NGC containers carry) count by their release."""
    try:
        from packaging.requirements import Requirement
        from packaging.version import InvalidVersion, Version
    except ImportError:
        return False
    try:
        return not Requirement(spec).specifier.contains(Version(version), prereleases=True)
    except InvalidVersion:
        return False


def check_torch() -> str | None:
    """One line when the installed PyTorch is outside the range this package requires, None inside it. pip and uv
    install another torch over it without a word, and its kernels ship only for the Triton of the torches inside it."""
    import torch

    spec = torch_spec()
    if spec == "torch" or not torch_outside(torch.__version__, spec):
        return None
    return (f"PyTorch {torch.__version__} is outside the range this release is built and tested for ({spec}): no "
            f"kernels ship for it, so they compile on first use, and some may not run. Install a supported build: "
            f"{torch_fix()}")


def torch_fix() -> str:
    """The command that installs a PyTorch this package supports on this machine (ROCm or the CUDA the driver runs)."""
    import torch

    if torch.version.hip:
        return f'pip install --force-reinstall "{torch_spec()}" --index-url {TORCH_INDEX}rocm7.2'
    return torch_install(driver_cuda())


def default_device() -> str:
    """The device an engine runs on when none is named: the GPU through MLX on a Mac with Apple silicon, else the first
    CUDA (or ROCm) GPU."""
    return "mlx" if sys.platform == "darwin" and platform.machine() == "arm64" else "cuda:0"


def _hip_mask() -> str | None:
    """HIP_VISIBLE_DEVICES where the runtime reads it: on ROCm a non-empty one is taken in place of CUDA_VISIBLE_DEVICES
    (the HIP runtime's device list, ROCm/clr rocdevice.cpp); CUDA does not read it."""
    value = os.environ.get("HIP_VISIBLE_DEVICES")
    if not value:
        return None
    import torch

    return value if torch.version.hip else None


def visible_devices() -> list[str] | None:
    """The GPU ids the device mask shows, in its order, or None when no mask is set: HIP_VISIBLE_DEVICES on ROCm when it
    is set, else CUDA_VISIBLE_DEVICES."""
    mask = _hip_mask()
    if mask is None:
        mask = os.environ.get("CUDA_VISIBLE_DEVICES")
    return None if mask is None else [d.strip() for d in mask.split(",") if d.strip()]


def device_mask(devices: str) -> dict[str, str]:
    """The environment that shows a child process only `devices` (ids from `visible_devices`): CUDA_VISIBLE_DEVICES, and
    HIP_VISIBLE_DEVICES too where it is set and read, since the runtime would take it instead."""
    mask = {"CUDA_VISIBLE_DEVICES": devices}
    if _hip_mask() is not None:
        mask["HIP_VISIBLE_DEVICES"] = devices
    return mask


def default_dtype(device: str, quantize: str | None = None) -> str | None:
    """The dtype a model runs in when none is named: on a Mac the MLX engine's (apple.default_dtype); on a GPU None, which
    the Engine reads as the family's (Format.dtype), else bfloat16."""
    if device == "mlx":
        from .. import apple

        return apple.default_dtype(quantize)
    return None


def check_device(device: str) -> None:
    """The startup check of the device named (CUDA, MLX on a Mac, or a platform a package adds), before anything is
    downloaded or loaded."""
    if str(device).startswith("cuda"):
        check_cuda()
    elif device == "mlx":
        from .. import apple

        apple.check()
    elif (plat := platforms.get(device)) is not None:
        plat.check_device(str(device))


def accelerator(device):
    """The torch module of a device's accelerator: torch.cuda on a GPU, or the module a backbone plugin registers for its
    device type; None on the CPU or for a type with none."""
    import torch

    kind = torch.device(device).type
    if kind == "cpu":
        return None
    try:
        return torch.get_device_module(kind)
    except (RuntimeError, AttributeError, ValueError):
        return None


def synchronize(device) -> None:
    """Wait for the work queued on the device's accelerator (on CUDA, the current device, as torch.cuda.synchronize())."""
    m = accelerator(device)
    if m is not None and hasattr(m, "synchronize"):
        m.synchronize()


def empty_cache(device) -> None:
    """Return the accelerator's cached free blocks, where it keeps any."""
    m = accelerator(device)
    if m is not None and hasattr(m, "empty_cache"):
        m.empty_cache()


def async_copies(device) -> bool:
    """Whether a copy from the device to the host may return before it is done, an event recorded after it marking
    the end (CUDA); on any other device the copy is done when it returns."""
    import torch

    return torch.device(device).type == "cuda"


def copies_done(device):
    """An event recorded after the copies queued so far, to wait on before the host reads them; None where copies are
    done when they return."""
    if not async_copies(device):
        return None
    import torch

    done = torch.cuda.Event()
    done.record()
    return done


def check_platform() -> None:
    """Refuse a system the package has no GPU path on, before anything is downloaded or loaded."""
    if sys.platform == "darwin":
        raise RuntimeError("On a Mac, flide runs on Apple silicon (M1 or later) through MLX with --device mlx, the "
                           "default there; macOS has no CUDA.")
    if sys.platform == "win32":
        raise RuntimeError("flide runs on Linux or WSL2 with an NVIDIA GPU. On Windows, install and run it "
                           "inside WSL2: https://learn.microsoft.com/windows/wsl/install")


def check_cuda() -> None:
    check_platform()
    import torch

    from ..kernels import gpu

    if torch.cuda.is_available():
        return
    if gpu.AMD:   # a ROCm build of PyTorch that sees no AMD GPU
        try:
            torch.cuda.init()
            reason = "no GPU is visible to this process"
        except Exception as e:
            reason = str(e).strip().splitlines()[0]
        raise RuntimeError(f"PyTorch {torch.__version__} (ROCm {torch.version.hip}) cannot use an AMD GPU: {reason}. "
                           "Check that the amdgpu driver is loaded and that HIP_VISIBLE_DEVICES names a card.")
    drv = driver_version()
    if drv is None:
        raise RuntimeError("No NVIDIA driver is loaded. flide runs on NVIDIA GPUs, and on AMD Instinct GPUs with "
                           f"a ROCm build of PyTorch: pip install torch --index-url {TORCH_INDEX}rocm7.2")
    if torch.version.cuda is None:
        raise RuntimeError(f"PyTorch {torch.__version__} is a CPU build. Install a CUDA build: "
                           f"{torch_install(driver_cuda())}")
    need = int(torch.version.cuda.split(".")[0])
    have = driver_cuda()
    if have is not None and have[0] < need:   # within a major version, newer builds run on older drivers
        fix = (f"Install the CUDA 12.6 build, which this driver runs: {torch_install(have)}" if have[0] == 12
               else "Update the NVIDIA driver to 525 or newer.")
        raise RuntimeError(f"PyTorch {torch.__version__} is built for CUDA {torch.version.cuda}, and this machine's "
                           f"NVIDIA driver ({drv}) runs CUDA up to {have[0]}.{have[1]}. {fix}")
    try:
        torch.cuda.init()
        reason = "no GPU is visible to this process"
    except Exception as e:
        reason = str(e).strip().splitlines()[0]
    runs = f" although the NVIDIA driver ({drv}) runs its CUDA {torch.version.cuda}" if have else ""
    raise RuntimeError(f"PyTorch {torch.__version__} cannot use the GPU{runs}: {reason}")

# SPDX-License-Identifier: Apache-2.0
