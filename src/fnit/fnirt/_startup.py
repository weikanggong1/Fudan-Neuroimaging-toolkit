"""Overlap CUDA setup with Python imports in a fresh FNIRT CLI process."""

import ctypes as ct
import re
import sys


def _prepare(index):
    # Query the visible ordinal through the driver. Do not bind a context
    # on this worker thread. PyTorch attaches the primary on the main thread.
    from ._cuda import _compile, _check
    driver = ct.CDLL("libcuda.so.1")
    release = driver.cuDevicePrimaryCtxRelease_v2
    _check(driver.cuInit(0), "cuInit")
    device, major, minor = ct.c_int(), ct.c_int(), ct.c_int()
    _check(driver.cuDeviceGet(ct.byref(device), index), "cuDeviceGet")
    _check(driver.cuDeviceComputeCapability(ct.byref(major), ct.byref(minor), device),
           "cuDeviceComputeCapability")
    primary = ct.c_void_p()
    _check(driver.cuDevicePrimaryCtxRetain(ct.byref(primary), device), "primary retain")
    try:
        _compile(major.value, minor.value)
    except BaseException:
        release(device)
        raise
    return release, device


def prepare_cuda(device, execution):
    match = re.fullmatch(r"cuda(?::([0-9]{1,3}))?", device or "")
    if not match or execution != "optimized" or sys.platform != "linux" or "torch" in sys.modules:
        return

    from concurrent.futures import ThreadPoolExecutor
    index = int(match[1] or 0)
    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(_prepare, index)
        try:
            import torch
            try:
                torch.empty(1, device=device)
            except (RuntimeError, AssertionError, ValueError):
                # Leave input validation and device errors to run_fnirt.
                pass
        finally:
            try:
                release, ordinal = future.result()
            except (AttributeError, OSError, ImportError, RuntimeError):
                # The normal path retries through PyTorch or uses tensor ops.
                pass
            else:
                release(ordinal)
