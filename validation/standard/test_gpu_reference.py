"""Unit tests for process evidence. These do not count as image benchmarks."""

import io

import pytest

from validation.standard import gpu_reference, tracking_gpu
from validation.standard.pipeline117 import score117


def test_card_absent_or_non_numeric(monkeypatch):
    monkeypatch.setattr(gpu_reference, "devices", lambda: {})
    with pytest.raises(RuntimeError):
        with gpu_reference.reserve("1"):
            pytest.fail()
    with pytest.raises(ValueError):
        with gpu_reference.reserve("cpu"):
            pytest.fail()


@pytest.mark.parametrize(
    "sample", ["", "101, GPU-B, 90", "100, GPU-A, 50", "101, GPU-A, 0"]
)
def test_gpu_allocation_must_match_pid_and_device(monkeypatch, sample):
    class Process:
        pid = 101
        returncode = None

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def poll(self):
            return self.returncode

        def wait(self, **kwargs):
            self.returncode = 0

        def kill(self):
            self.returncode = -9

    monkeypatch.setattr(
        gpu_reference.subprocess, "Popen", lambda *args, **kwargs: Process()
    )
    monkeypatch.setattr(gpu_reference, "query", lambda *args: sample.splitlines())
    with pytest.raises(RuntimeError):
        gpu_reference.observe(
            ["reference"], ".", {}, io.StringIO(), {"gpu_uuid": "GPU-A"}
        )


def test_tracking_audit_rejects_cpu_and_changed_device():
    row = dict(
        function="FNIT_probtrackx2",
        reference="probtrackx2_gpu",
        reference_device="cuda",
        gpu_uuid="card1",
        reference_s=13,
        executable=tracking_gpu.BINARIES["probtrackx2_gpu"],
        reference_gpu=dict(
            returncode=0,
            gpu_samples=4,
            sampled_process_gpu_memory_peak_mib=149,
            gpu_uuid="GPU-card1",
            seconds=12,
        ),
    )
    tracking_gpu.verify_gpu(row)
    for change in [
        dict(reference="probtrackx2"),
        dict(reference_device="cpu"),
        dict(gpu_uuid="card2"),
        dict(executable="changed"),
    ]:
        with pytest.raises(ValueError):
            tracking_gpu.verify_gpu(dict(row, **change))


def test_mixed_reference_requires_evidence_for_each_cuda_step():
    step = dict(
        pid=123,
        gpu_name="NVIDIA H200",
        gpu_uuid="GPU-test",
        gpu_samples=5,
        sampled_process_gpu_memory_peak_mib=141,
        seconds=10,
        gpu_queue_seconds=8,
        returncode=0,
    )
    assert score117.verified_gpu(step) == 10
    for key, bad in [
        ("gpu_name", "CPU"),
        ("gpu_samples", 0),
        ("returncode", 1),
        ("gpu_queue_seconds", -1),
    ]:
        with pytest.raises(ValueError):
            score117.verified_gpu({**step, key: bad})
