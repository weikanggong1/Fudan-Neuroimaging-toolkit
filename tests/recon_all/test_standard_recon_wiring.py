"""Single CUDA mesh workflow contracts for the public CLI, inputs and output manifests."""
import inspect
from unittest.mock import Mock

import pytest
import torch

import fnit
from fnit.api_cli import FNIT_recon_all as recon_cli
from fnit.recon_all import FNIT_recon_all, native_free, run_recon_all_python_batch
from fnit.recon_all.expected_outputs import paths
from fnit.recon_all.mesh_outputs import extended_paths


def test_single_public_workflow():
    assert fnit.FNIT_recon_all is FNIT_recon_all is native_free.run_recon_all_python
    for fn in (FNIT_recon_all, run_recon_all_python_batch):
        params = inspect.signature(fn).parameters
        assert params["backend"].default == "mesh"
        assert "native_bin_dir" not in params
    assert len(paths()) == len(set(paths())) == 138
    assert len(extended_paths()) == len(set(extended_paths())) == 261
    assert set(paths()) < set(extended_paths())


@pytest.mark.parametrize("option", [
    ["--backend", "native"], ["--backend", "python"], ["--native-bin-dir", "bin"],
    ["--hemisphere-workers", "2"], ["--n4-backend", "simpleitk"],
    ["--topology-backend", "python-ga"], ["--surface-placement-backend", "native"],
])
def test_cli_rejects_retired_flags_before_starting(option, monkeypatch, tmp_path):
    run = Mock()
    monkeypatch.setattr(native_free, "run_recon_all_python", run)
    output = tmp_path / "subject"
    with pytest.raises(SystemExit) as raised:
        recon_cli(["t1.nii.gz", str(output), "--weights-dir", "weights",
                   "--assets-dir", "assets", *option])
    assert raised.value.code == 2
    run.assert_not_called()
    assert not output.exists()


@pytest.mark.parametrize("missing", ["t1", "weights", "assets"])
def test_missing_input_does_not_create_outputs(missing, monkeypatch, tmp_path):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    subject = tmp_path / "subject"
    t1, weights, assets = [tmp_path / name for name in ("t1", "weights", "assets")]
    if missing != "t1":
        t1.touch()
    if missing != "weights":
        weights.mkdir()
    if missing != "assets":
        assets.mkdir()
    with pytest.raises(FileNotFoundError):
        FNIT_recon_all(t1, subject, weights, assets, device="cuda:0", threads=1)
    assert not subject.exists()


def test_cli_forwards_only_mesh_parameters(monkeypatch, tmp_path):
    run = Mock(return_value={"status": "complete", "page_policy": "inherited"})
    monkeypatch.setattr(native_free, "run_recon_all_python", run)
    args = [tmp_path / name for name in ("t1.nii.gz", "subject", "weights", "assets")]
    t1, subject, weights, assets = args
    recon_cli([str(t1), str(subject), "--weights-dir", str(weights),
               "--assets-dir", str(assets), "--device", "cuda:2", "--threads", "2",
               "--profile-stages", "--cuda-allocator-cache", "enabled"])
    run.assert_called_once_with(t1=t1, subject_dir=subject, weights_dir=weights,
                                assets_dir=assets, device="cuda:2", threads=2, backend="mesh",
                                profile_stages=True, cuda_allocator_cache="enabled")
