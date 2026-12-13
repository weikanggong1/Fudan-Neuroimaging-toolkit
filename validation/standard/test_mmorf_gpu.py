"""GPU-only MMORF contracts. No synthetic data are used for benchmarking."""

from contextlib import nullcontext
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
from uuid import UUID

import pytest
import torch

from . import mmorf_gpu, run
from .anatomy import digest
from .independent import run as independent


CARD = UUID("01234567-89ab-cdef-0123-456789abcdef")


@pytest.mark.parametrize("name", ["mmorf", "mmorf_cpu", "mmorf_cuda"])
def test_reject_wrapper_cpu_or_unverified_binary(tmp_path, monkeypatch, name):
    binary = tmp_path / name
    binary.write_bytes(b"not the official executable")
    monkeypatch.setattr(mmorf_gpu.shutil, "which", lambda _: str(binary))
    with pytest.raises(ValueError, match="pinned"):
        mmorf_gpu.executable()


@pytest.mark.parametrize("levels", [3, 5])
def test_schedule_modalities_and_disabled_masks(tmp_path, levels):
    from fnit.mmorf import MMORFConfig

    full = MMORFConfig()
    config = MMORFConfig(
        warp_resolution_mm=full.warp_resolution_mm[:levels],
        smoothing_mm=full.smoothing_mm[:levels],
        regularization=full.regularization[:levels],
        iterations=(2 if levels == 3 else 5,) * levels,
    )
    args = mmorf_gpu.command(tmp_path, tmp_path, config, 4)
    assert args[0] == "mmorf_cuda"
    assert args.count("SCG") == 2
    assert args.count("NULL") == 4
    assert args.count("NONE") == 0
    for role in ("scalar", "tensor"):
        for side in ("mov", "ref"):
            key = side + "_" + role
            start = args.index("--use_mask_" + key) + 1
            assert args[start:start + levels] == ["0"] * levels
            assert args[args.index("--mask_" + key) + 1] == "NULL"
    step = args.index("--warp_scaling") + 1
    assert args[step:step + levels] == ["1", "1"] + ["2"] * (levels - 2)


@pytest.mark.parametrize("binary,device", [
    ("mmorf_cpu", "cuda:0"), ("mmorf", "cuda:0"), ("mmorf_cuda", "cpu"),
])
def test_no_cpu_or_dispatcher_even_for_custom_commands(tmp_path, binary, device):
    with pytest.raises(ValueError, match="CUDA"):
        run.external([binary], tmp_path, {"device": device}, "FNIT_mmorf", 5)


@pytest.mark.parametrize("banner", [mmorf_gpu.VERSION, "MMORF [CPU] version v1.0.1", ""])
def test_selected_physical_gpu_and_actual_banner(tmp_path, monkeypatch, banner):
    gpu = SimpleNamespace(uuid=CARD, name="NVIDIA H200")
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda _: gpu)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda _: None)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    monkeypatch.setattr(mmorf_gpu, "executable", lambda: tmp_path / "mmorf_cuda")

    def complete(argv, folder, env, stream, evidence, **kwargs):
        assert argv[0] == str(tmp_path / "mmorf_cuda")
        assert env["CUDA_VISIBLE_DEVICES"] == f"GPU-{CARD}"
        assert env["FSLOUTPUTTYPE"] == "NIFTI"
        stream.write(banner + "\n")
        evidence.update(pid=123, gpu_samples=2, sampled_process_gpu_memory_peak_mib=512, seconds=2)
        return 0

    monkeypatch.setattr(mmorf_gpu, "observe", complete)
    record = {"device": "cuda:1"}
    if banner != mmorf_gpu.VERSION:
        with pytest.raises(ValueError, match="banner"):
            run.external(["mmorf_cuda"], tmp_path, record, "FNIT_mmorf", 5)
        return
    seconds = run.external(["mmorf_cuda"], tmp_path, record, "FNIT_mmorf", 5)
    assert seconds > 0 and record["reference_log_sha256"] == digest(tmp_path / "reference.log")
    assert record["reference_gpu_uuid"] == f"GPU-{CARD}"
    mmorf_gpu.check_receipt(record, str(CARD), seconds)
    for bad in (
        {"reference_observation": {}},
        {"reference_observation": {**record["reference_observation"], "gpu_samples": 0}},
        {"reference": "mmorf_cpu"}, {"executable": "other"},
        {"reference_gpu_uuid": f"GPU-{UUID(int=0)}"}, {"reference_returncode": 1},
        {"reference_version": "MMORF [CPU] version v1.0.1"},
    ):
        with pytest.raises(ValueError, match="receipt"):
            mmorf_gpu.check_receipt({**record, **bad}, CARD, seconds)
    for invalid in (0, -1, float("inf"), float("nan")):
        with pytest.raises(ValueError, match="receipt"):
            mmorf_gpu.check_receipt(record, CARD, invalid)


def test_independent_reference_keeps_selected_cuda_and_separate_folders(tmp_path, monkeypatch):
    events = []
    locks = []

    def reserve(index):
        locks.append(index)
        return nullcontext({"gpu_index": index})

    monkeypatch.setattr(independent, "reserve", reserve)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "4")
    monkeypatch.setattr(sys, "argv", [
        "run", "--runs", str(tmp_path), "--phase", "reference", "--cases", "1",
    ])
    monkeypatch.setattr(subprocess, "run", lambda argv, **kw: events.append((argv, kw["env"])))
    independent.main()
    assert len(events) == 2 and locks == ["4", "4"]
    assert all(env["CUDA_VISIBLE_DEVICES"] == "4" for _, env in events)
    mm, eddy = (cmd for cmd, _ in events)
    assert mm[3] == "native" and Path(mm[mm.index("--reference") + 1]) == tmp_path / "mm-gpu"
    assert Path(eddy[eddy.index("--out") + 1]) == tmp_path / "eddy_cuda/1"
    assert "--threads" not in eddy



def test_archived_gpu_window_excludes_neighbouring_processes(tmp_path):
    from validation.mmorf.gpu_summary import sampled_observation

    for name in ("reference.log", "native.json"):
        path = tmp_path / name
        path.touch()
        os.utime(path, (120, 120))
    record = dict(host="node", command=["mmorf_cuda"], executable=mmorf_gpu.SHA256,
                  reference_gpu_uuid=f"GPU-{CARD}", seconds=20)
    meta = dict(host="node", gpu_uuid=f"GPU-{CARD}", binary="mmorf_cuda",
                executable=mmorf_gpu.SHA256, samples=[[100, 11, 123], [107, 12, 456], [120, 13, 789]])
    obs = sampled_observation(tmp_path, record, meta)
    assert obs["pid"] == 12 and obs["sampled_process_gpu_memory_peak_mib"] == 456
    for bad in ({"gpu_uuid": "wrong"}, {"executable": "other"}, {"samples": []},
                {"samples": [[106, 11, 123], [107, 12, 456]]}):
        with pytest.raises(ValueError):
            sampled_observation(tmp_path, record, {**meta, **bad})
