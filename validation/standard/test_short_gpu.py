"""Validate CUDA observation and strict fallback without fitting or timing images."""

import io
import subprocess
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from validation.standard import short_gpu


@pytest.fixture
def driver(monkeypatch):
    nvml = MagicMock()
    nvml.nvmlDeviceGetUUID.return_value = b"GPU-A"
    nvml.nvmlDeviceGetComputeRunningProcesses.return_value = []
    monkeypatch.setattr(short_gpu, "importlib", SimpleNamespace(import_module=lambda _: nvml))
    child = MagicMock()
    child.__enter__.return_value = child
    child.pid, child.returncode = 123, 0
    child.poll.side_effect = [None, 0, 0]
    spawn = MagicMock(return_value=child)
    monkeypatch.setattr(short_gpu.subprocess, "Popen", spawn)
    return nvml, spawn


def run(record, **kwargs):
    return short_gpu.observe_short(
        ["probtrackx2_gpu"], ".", {"CUDA_VISIBLE_DEVICES": "GPU-A"},
        io.StringIO(), record, **kwargs
    )


@pytest.mark.parametrize("by_index", [True, False])
def test_nvml_ties_sample_to_child_and_device(driver, by_index):
    nvml, spawn = driver
    record = {"gpu_uuid": "GPU-A"}
    if by_index:
        record["gpu_index"] = "2"
    nvml.nvmlDeviceGetComputeRunningProcesses.side_effect = [
        [],  # Driver preflight.
        [
            SimpleNamespace(pid=456, usedGpuMemory=9 * short_gpu.MIB),
            SimpleNamespace(pid=123, usedGpuMemory=2 * short_gpu.MIB),
        ],
    ]
    assert run(record) == 0
    if by_index:
        nvml.nvmlDeviceGetHandleByIndex.assert_called_once_with(2)
    else:
        nvml.nvmlDeviceGetHandleByUUID.assert_called_once_with(b"GPU-A")
    assert record["gpu_samples"] == record["gpu_polls"] == 1
    assert record["sampled_process_gpu_memory_peak_mib"] == 2
    assert record["first_gpu_sample_s"] == record["last_gpu_sample_s"]
    spawn.return_value.wait.assert_called_once_with(timeout=0.005)
    nvml.nvmlShutdown.assert_called_once()


@pytest.mark.parametrize("pid, memory", [(456, 2), (123, 0), (123, None), (123, 2**64 - 1)])
def test_nvml_rejects_unrelated_or_unknown_usage(driver, pid, memory):
    nvml, spawn = driver
    nvml.nvmlDeviceGetComputeRunningProcesses.return_value = [
        SimpleNamespace(pid=pid, usedGpuMemory=memory)
    ]
    with pytest.raises(RuntimeError, match="No GPU allocation"):
        run({"gpu_uuid": "GPU-A"})
    spawn.assert_called_once()
    nvml.nvmlShutdown.assert_called_once()


def test_wrong_device_never_starts_process(driver):
    nvml, spawn = driver
    with pytest.raises(ValueError, match="selected UUID"):
        run({"gpu_uuid": "GPU-B"})
    nvml.nvmlDeviceGetUUID.return_value = "GPU-B"
    with pytest.raises(RuntimeError, match="Reserved GPU changed"):
        run({"gpu_uuid": "GPU-A"})
    spawn.assert_not_called()
    nvml.nvmlShutdown.assert_called_once()


def test_missing_binding_uses_strict_observer(monkeypatch):
    module = MagicMock()
    module.import_module.side_effect = ImportError
    monkeypatch.setattr(short_gpu, "importlib", module)
    fallback = MagicMock(side_effect=RuntimeError("No GPU allocation observed"))
    monkeypatch.setattr(short_gpu, "observe", fallback)
    record = {"gpu_uuid": "GPU-A"}
    with pytest.raises(RuntimeError, match="No GPU allocation"):
        run(record, timeout=5)
    assert record["gpu_sampler"] == "nvidia-smi"
    fallback.assert_called_once()
    assert fallback.call_args.kwargs == {"timeout": 5}


def test_timeout_kills_only_the_started_child(driver):
    nvml, spawn = driver
    child = spawn.return_value
    child.poll.side_effect = [None, None]
    with pytest.raises(subprocess.TimeoutExpired):
        run({"gpu_uuid": "GPU-A"}, timeout=0)
    child.kill.assert_called_once()
    child.wait.assert_called_once()
    nvml.nvmlShutdown.assert_called_once()
