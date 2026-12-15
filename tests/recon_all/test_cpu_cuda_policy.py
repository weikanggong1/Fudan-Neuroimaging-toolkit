"""Check CUDA selection and precision restoration at the mesh engine boundary."""
from contextlib import nullcontext

import pytest
import torch

from fnit.recon_all import FNIT_recon_all, mesh_recon_gpu


@pytest.mark.parametrize("device,available", [
    ("cpu", True), ("cuda", True), ("cuda:0", False),
])
def test_explicit_cuda_device_required(monkeypatch, tmp_path, device, available):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: available)
    subject = tmp_path / "subject"
    with pytest.raises(ValueError, match="CUDA"):
        FNIT_recon_all("input.nii", subject, "weights", "assets", device=device, threads=1)
    assert not subject.exists()


def test_callers_autocast_cannot_change_reconstruction_precision(monkeypatch, tmp_path):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    subject = tmp_path / "subject"
    with torch.autocast("cpu"), pytest.raises(ValueError, match="autocast"):
        FNIT_recon_all("input.nii", subject, "weights", "assets", threads=1)
    assert not subject.exists()


@pytest.mark.parametrize("initial", [False, True])
def test_engine_restores_tf32_on_first_stage_error(monkeypatch, tmp_path, initial):
    from fnit import weights
    from fnit.recon_all import mesh_extended_gpu

    t1 = tmp_path / "input.nii"
    t1.write_bytes(b"fixture")
    monkeypatch.setattr(mesh_recon_gpu, "verify_assets", lambda path: {})
    monkeypatch.setattr(mesh_extended_gpu, "extended_assets", lambda path: {})
    monkeypatch.setattr(weights, "verify_file", lambda *args: True)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device", lambda device: nullcontext())
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda device: "fixture")
    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", lambda device: None)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda device: None)
    monkeypatch.setattr(torch.backends.cuda.matmul, "allow_tf32", initial)
    monkeypatch.setattr(torch.backends.cudnn, "allow_tf32", not initial)
    before = torch.are_deterministic_algorithms_enabled()

    def first_stage(*args, device):
        assert device == "cuda:1"
        assert torch.backends.cuda.matmul.allow_tf32 and torch.backends.cudnn.allow_tf32
        torch.use_deterministic_algorithms(not before)
        raise RuntimeError("first-stage fixture")

    monkeypatch.setattr(mesh_recon_gpu, "run_input_chain", first_stage)
    with pytest.raises(RuntimeError, match="first-stage fixture"):
        mesh_recon_gpu.run_mesh_recon(t1, tmp_path / "subject", tmp_path,
                                     weights_dir=tmp_path, device="cuda:1")
    assert torch.backends.cuda.matmul.allow_tf32 is initial
    assert torch.backends.cudnn.allow_tf32 is not initial
    assert torch.are_deterministic_algorithms_enabled() is before
