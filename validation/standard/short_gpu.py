"""Capture short CUDA allocations in validation-only native subprocesses."""

import importlib
import subprocess
import time

from .gpu_reference import observe

POLL_SECONDS = 0.005
MIB = 1024**2


def observe_short(command, cwd, env, log, receipt, *, timeout=None):
    """Observe a single direct child. Never repeat a timed command on failure."""
    expected = receipt["gpu_uuid"]
    if not expected.startswith("GPU-") or env.get("CUDA_VISIBLE_DEVICES") != expected:
        raise ValueError("The selected UUID must match the reserved GPU")

    try:
        nvml = importlib.import_module("pynvml")
    except ImportError:
        # The optional nvidia-ml-py binding is absent. The existing observer
        # also requires a nonzero allocation by this exact PID on this UUID.
        receipt["gpu_sampler"] = "nvidia-smi"
        return observe(command, cwd, env, log, receipt, timeout=timeout)

    nvml.nvmlInit()
    try:
        if "gpu_index" in receipt:
            device = nvml.nvmlDeviceGetHandleByIndex(int(receipt["gpu_index"]))
        else:
            # The single-function launcher supplies only the reserved UUID.
            device = nvml.nvmlDeviceGetHandleByUUID(expected.encode("ascii"))
        uuid = nvml.nvmlDeviceGetUUID(device)
        if isinstance(uuid, bytes):
            uuid = uuid.decode("ascii")
        if uuid != expected:
            raise RuntimeError("Reserved GPU changed")
        # Check that the driver supports process accounting before timing.
        nvml.nvmlDeviceGetComputeRunningProcesses(device)
        peak, count, polls = 0, 0, 0
        first = last = None
        start = time.perf_counter()
        with subprocess.Popen(
            command, cwd=cwd, env=env, stdout=log, stderr=subprocess.STDOUT
        ) as child:
            try:
                while child.poll() is None:
                    elapsed = time.perf_counter() - start
                    if timeout is not None and elapsed > timeout:
                        raise subprocess.TimeoutExpired(command, timeout)
                    polls += 1
                    for task in nvml.nvmlDeviceGetComputeRunningProcesses(device):
                        if task.pid != child.pid:
                            continue
                        memory = task.usedGpuMemory
                        if memory is None or not 0 < memory < 2**64 - 1:
                            continue
                        if not count:
                            first = elapsed
                        last = elapsed
                        count += 1
                        peak = max(peak, int(memory))
                        break
                    try:
                        child.wait(timeout=POLL_SECONDS)
                    except subprocess.TimeoutExpired:
                        pass
            finally:
                if child.poll() is None:
                    child.kill()
                    child.wait()
                receipt.update(
                    seconds=time.perf_counter() - start,
                    pid=child.pid,
                    returncode=child.returncode,
                    gpu_samples=count,
                    sampled_process_gpu_memory_peak_mib=(peak + MIB - 1) // MIB,
                    gpu_sampler="NVML.compute_running_processes",
                    gpu_poll_s=POLL_SECONDS,
                    gpu_polls=polls,
                    first_gpu_sample_s=first,
                    last_gpu_sample_s=last,
                )
        if child.returncode == 0 and not peak:
            raise RuntimeError("No GPU allocation observed for the native process")
        return child.returncode
    finally:
        nvml.nvmlShutdown()
