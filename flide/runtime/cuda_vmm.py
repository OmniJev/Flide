"""Pure-Python lazy CUDA Virtual Memory Management (VMM) wrapper for RadixKVArena.

Uses ctypes against libcuda.so.1 so `pip install .` never requires nvcc or a C++ compiler on CPU-only CI runners.
On CUDA hosts that support VMM (CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED == 1), VirtualPool reserves a
contiguous virtual address range up front so CUDA graphs keep static base pointers, then commits physical granules on
demand outside graph capture. On CPU-only hosts or drivers without VMM, LazyArenaBuffer falls back to standard
torch.zeros allocations so every unit test and non-VMM target works identically.
"""
from __future__ import annotations

import ctypes
import logging
import math
from typing import Any

log = logging.getLogger("flide.cuda_vmm")

GRANULE_BYTES = 2 * 1024 * 1024   # default physical CUDA VMM allocation granularity on modern NVIDIA GPUs

# CUDA driver enums (from cuda.h)
_CU_MEM_ALLOCATION_TYPE_PINNED = 1
_CU_MEM_LOCATION_TYPE_DEVICE = 1
_CU_MEM_ALLOC_GRANULARITY_MINIMUM = 0
_CU_MEM_ACCESS_FLAGS_PROT_READWRITE = 3
_CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED = 102


class _CUmemLocation(ctypes.Structure):
    _fields_ = [("type", ctypes.c_int), ("id", ctypes.c_int)]


class _CUmemAllocationProp(ctypes.Structure):
    _fields_ = [
        ("type", ctypes.c_int),
        ("requestedHandleTypes", ctypes.c_int),
        ("location", _CUmemLocation),
        ("win32HandleMetaData", ctypes.c_void_p),
        ("allocFlags", ctypes.c_ulonglong),
    ]


class _CUmemAccessDesc(ctypes.Structure):
    _fields_ = [("location", _CUmemLocation), ("flags", ctypes.c_int)]


_LIBCUDA_CACHE = None
_LIBCUDA_PROBED = False


def _configure_argtypes(lib) -> None:
    """Annotate every CUDA Driver API entry point so x86_64 64-bit pointer/size args never truncate to c_int."""
    c_devptr = ctypes.c_ulonglong
    c_handle = ctypes.c_ulonglong

    lib.cuMemGetAllocationGranularity.argtypes = [
        ctypes.POINTER(ctypes.c_size_t),
        ctypes.POINTER(_CUmemAllocationProp),
        ctypes.c_int,
    ]
    lib.cuMemGetAllocationGranularity.restype = ctypes.c_int

    lib.cuMemAddressReserve.argtypes = [
        ctypes.POINTER(c_devptr),
        ctypes.c_size_t,
        ctypes.c_size_t,
        c_devptr,
        ctypes.c_ulonglong,
    ]
    lib.cuMemAddressReserve.restype = ctypes.c_int

    lib.cuMemAddressFree.argtypes = [c_devptr, ctypes.c_size_t]
    lib.cuMemAddressFree.restype = ctypes.c_int

    lib.cuMemCreate.argtypes = [
        ctypes.POINTER(c_handle),
        ctypes.c_size_t,
        ctypes.POINTER(_CUmemAllocationProp),
        ctypes.c_ulonglong,
    ]
    lib.cuMemCreate.restype = ctypes.c_int

    lib.cuMemMap.argtypes = [c_devptr, ctypes.c_size_t, ctypes.c_size_t, c_handle, ctypes.c_ulonglong]
    lib.cuMemMap.restype = ctypes.c_int

    lib.cuMemUnmap.argtypes = [c_devptr, ctypes.c_size_t]
    lib.cuMemUnmap.restype = ctypes.c_int

    lib.cuMemRelease.argtypes = [c_handle]
    lib.cuMemRelease.restype = ctypes.c_int

    lib.cuMemSetAccess.argtypes = [c_devptr, ctypes.c_size_t, ctypes.POINTER(_CUmemAccessDesc), ctypes.c_size_t]
    lib.cuMemSetAccess.restype = ctypes.c_int

    if hasattr(lib, "cuDeviceGetAttribute"):
        lib.cuDeviceGetAttribute.argtypes = [ctypes.POINTER(ctypes.c_int), ctypes.c_int, ctypes.c_int]
        lib.cuDeviceGetAttribute.restype = ctypes.c_int


def _load_libcuda():
    """Load libcuda.so.1 lazily with explicit argtypes; returns None on CPU-only hosts."""
    global _LIBCUDA_CACHE, _LIBCUDA_PROBED
    if _LIBCUDA_PROBED:
        return _LIBCUDA_CACHE
    _LIBCUDA_PROBED = True
    required = (
        "cuMemAddressReserve",
        "cuMemAddressFree",
        "cuMemCreate",
        "cuMemMap",
        "cuMemUnmap",
        "cuMemRelease",
        "cuMemSetAccess",
        "cuMemGetAllocationGranularity",
    )
    for name in ("libcuda.so.1", "libcuda.so"):
        try:
            lib = ctypes.CDLL(name)
        except OSError:
            continue
        if all(hasattr(lib, fn) for fn in required):
            _configure_argtypes(lib)
            _LIBCUDA_CACHE = lib
            return lib
    return None


def vmm_available(device=None) -> bool:
    """True when CUDA is active on `device`, libcuda exposes VMM APIs, and the device supports VMM."""
    try:
        import torch
    except ImportError:
        return False
    if device is not None and torch.device(device).type != "cuda":
        return False
    if not torch.cuda.is_available():
        return False
    lib = _load_libcuda()
    if lib is None:
        return False
    try:
        dev_idx = (
            torch.device(device).index
            if device is not None and torch.device(device).index is not None
            else torch.cuda.current_device()
        )
        torch.cuda.init()
        if hasattr(lib, "cuDeviceGetAttribute"):
            supported = ctypes.c_int(0)
            rc = lib.cuDeviceGetAttribute(
                ctypes.byref(supported),
                _CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED,
                int(dev_idx),
            )
            if rc != 0 or supported.value == 0:
                return False
    except Exception:
        return False
    return True


def _check_cu(code: int, op: str) -> None:
    if code != 0:
        raise RuntimeError(f"CUDA driver call {op} failed with CUresult={code}")


class _CudaArrayView:
    """Minimal __cuda_array_interface__ holder so torch.as_tensor wraps a VMM VA range without copying."""

    def __init__(self, ptr: int, shape: tuple[int, ...], typestr: str, owner: Any):
        self._owner = owner
        self.__cuda_array_interface__ = {
            "shape": tuple(shape),
            "typestr": typestr,
            "data": (int(ptr), False),
            "version": 3,
        }


def _typestr_for_dtype(dtype) -> str:
    import torch

    table = {
        torch.float32: "<f4",
        torch.float16: "<f2",
        torch.int32: "<i4",
        torch.int64: "<i8",
        torch.uint8: "|u1",
        torch.int8: "|i1",
    }
    if dtype in table:
        return table[dtype]
    if dtype == torch.bfloat16:
        return "<u2"
    raise ValueError(f"unsupported VMM tensor dtype: {dtype}")


class VirtualPool:
    """Contiguous virtual address range backed by monotonically committed physical CUDA VMM granules."""

    def __init__(self, reserve_bytes: int, device_index: int = 0, min_granule: int = GRANULE_BYTES):
        if reserve_bytes <= 0:
            raise ValueError(f"reserve_bytes must be positive, got {reserve_bytes}")
        lib = _load_libcuda()
        if lib is None:
            raise RuntimeError("libcuda.so.1 VMM symbols are not available on this host")
        self._lib = lib
        self.device_index = int(device_index)
        self._prop = _CUmemAllocationProp()
        self._prop.type = _CU_MEM_ALLOCATION_TYPE_PINNED
        self._prop.requestedHandleTypes = 0
        self._prop.location = _CUmemLocation(_CU_MEM_LOCATION_TYPE_DEVICE, self.device_index)
        self._prop.win32HandleMetaData = None
        self._prop.allocFlags = 0

        gran = ctypes.c_size_t(0)
        rc = lib.cuMemGetAllocationGranularity(
            ctypes.byref(gran), ctypes.byref(self._prop), _CU_MEM_ALLOC_GRANULARITY_MINIMUM
        )
        _check_cu(rc, "cuMemGetAllocationGranularity")
        hw_gran = max(1, int(gran.value))
        # Always round requested granularity up to a multiple of the hardware minimum granularity.
        self.granularity = int(math.ceil(max(int(min_granule), hw_gran) / hw_gran) * hw_gran)
        self.reserved_bytes = int(math.ceil(reserve_bytes / self.granularity) * self.granularity)

        base = ctypes.c_ulonglong(0)
        rc = lib.cuMemAddressReserve(ctypes.byref(base), self.reserved_bytes, self.granularity, 0, 0)
        _check_cu(rc, "cuMemAddressReserve")
        self.base_ptr = int(base.value)
        self.committed_bytes = 0
        self._handles: list[tuple[int, int, int]] = []
        self._closed = False

    def commit_bytes(self, target_bytes: int) -> int:
        """Ensure at least `target_bytes` from `base_ptr` are physically mapped and read/write accessible.

        Must never be called during CUDA graph capture: cuMemCreate/cuMemMap mutate driver page tables on the host.
        """
        import torch

        if self._closed:
            raise RuntimeError("VirtualPool is closed")
        with torch.cuda.device(self.device_index):
            if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
                raise RuntimeError("cannot grow CUDA VMM backing during CUDA graph capture")
            if target_bytes <= self.committed_bytes:
                return self.committed_bytes
            if target_bytes > self.reserved_bytes:
                raise MemoryError(
                    f"requested {target_bytes} bytes exceeds VirtualPool reservation of {self.reserved_bytes} bytes"
                )
            new_end = int(math.ceil(target_bytes / self.granularity) * self.granularity)
            delta = new_end - self.committed_bytes
            map_addr = self.base_ptr + self.committed_bytes
            handle = ctypes.c_ulonglong(0)
            _check_cu(self._lib.cuMemCreate(ctypes.byref(handle), delta, ctypes.byref(self._prop), 0), "cuMemCreate")
            mapped = False
            try:
                _check_cu(self._lib.cuMemMap(map_addr, delta, 0, handle.value, 0), "cuMemMap")
                mapped = True
                access = _CUmemAccessDesc(
                    _CUmemLocation(_CU_MEM_LOCATION_TYPE_DEVICE, self.device_index),
                    _CU_MEM_ACCESS_FLAGS_PROT_READWRITE,
                )
                _check_cu(self._lib.cuMemSetAccess(map_addr, delta, ctypes.byref(access), 1), "cuMemSetAccess")
            except BaseException:
                if mapped:
                    self._lib.cuMemUnmap(map_addr, delta)
                self._lib.cuMemRelease(handle.value)
                raise
            self._handles.append((self.committed_bytes, delta, int(handle.value)))
            self.committed_bytes = new_end
            return self.committed_bytes

    def tensor_view(self, shape: tuple[int, ...], dtype):
        """Zero-copy torch.Tensor spanning the reserved VA range (caller commits pages before accessing them)."""
        import torch

        elem = torch.empty(0, dtype=dtype).element_size()
        need = math.prod(shape) * elem
        if need > self.reserved_bytes:
            raise ValueError(f"tensor shape {shape} ({need} bytes) exceeds reserved VA ({self.reserved_bytes} bytes)")
        ts = _typestr_for_dtype(dtype)
        view = torch.as_tensor(_CudaArrayView(self.base_ptr, shape, ts, owner=self), device=f"cuda:{self.device_index}")
        return view.view(dtype) if dtype == torch.bfloat16 else view

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        for offset, size, handle in reversed(self._handles):
            self._lib.cuMemUnmap(self.base_ptr + offset, size)
            self._lib.cuMemRelease(handle)
        self._handles.clear()
        self._lib.cuMemAddressFree(self.base_ptr, self.reserved_bytes)
        self.committed_bytes = 0

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass


class LazyArenaBuffer:
    """Backing tensor for one KV layer pool: CUDA VMM when available and requested, eager torch.zeros otherwise.

    Page 0 (the dump page) is committed immediately on creation so padding writes to index 0 can never fault even
    before any request allocates a physical page.
    """

    def __init__(self, shape: tuple[int, ...], device, dtype, page_bytes: int, use_vmm: bool = True):
        import torch

        self.shape = tuple(shape)
        self.device = torch.device(device)
        self.dtype = dtype
        self.page_bytes = int(page_bytes)
        elem = torch.empty(0, dtype=dtype).element_size()
        self.total_bytes = math.prod(self.shape) * elem
        self.pool: VirtualPool | None = None
        self.uses_vmm = False

        if use_vmm and self.device.type == "cuda" and vmm_available(self.device):
            pool = None
            try:
                dev_idx = self.device.index if self.device.index is not None else torch.cuda.current_device()
                with torch.cuda.device(dev_idx):
                    pool = VirtualPool(self.total_bytes, device_index=dev_idx)
                    # Eagerly commit page 0 (dump page) so static graph padding writes never fault.
                    pool.commit_bytes(max(self.page_bytes, 1))
                    self.tensor = pool.tensor_view(self.shape, dtype)
                    self.pool = pool
                    self.uses_vmm = True
                    row_bytes = max(1, math.prod(self.shape[1:]) * elem)
                    dump_rows = max(1, self.page_bytes // row_bytes)
                    self.tensor[:dump_rows].zero_()
                return
            except Exception as exc:
                if pool is not None:
                    try:
                        pool.close()
                    except Exception:
                        pass
                self.pool = None
                self.uses_vmm = False
                log.debug("CUDA VMM unavailable for LazyArenaBuffer (%s); falling back to eager allocation", exc)

        self.tensor = torch.zeros(self.shape, device=self.device, dtype=dtype)
        self._eager_committed = self.total_bytes

    @property
    def committed_bytes(self) -> int:
        return self.pool.committed_bytes if self.pool is not None else self._eager_committed

    def ensure_page(self, page_id: int) -> None:
        """Guarantee physical memory is mapped through `page_id` inclusive (page 0 is always committed)."""
        if self.pool is None:
            return
        need = (int(page_id) + 1) * self.page_bytes
        if need > self.pool.committed_bytes:
            self.pool.commit_bytes(need)

    def close(self) -> None:
        # Drop our own tensor view before releasing VA backing so Python GC does not keep stale views alive.
        self.tensor = None
        if self.pool is not None:
            self.pool.close()
            self.pool = None


# SPDX-License-Identifier: Apache-2.0
