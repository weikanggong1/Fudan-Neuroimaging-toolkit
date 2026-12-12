"""Numerical regressions for BBR acceleration. These fixtures are not benchmarks."""

import nibabel as nib
import numpy as np
import pytest
import torch

from fnit.flirt.affine_batch import fsl_affine_from_parameters_batch
from fnit.fmri.bbr import (_BBRCost, _BBRSchedule, _boundary, _rigid_matrix,
                           _smooth_wm, register_bbr)


def test_fast_initializer_requires_cuda():
    from fnit.fmri.end_to_end import fMRIVolume_pipeline

    epi = nib.Nifti1Image(np.zeros((5, 6, 7), np.float32), np.eye(4))
    with pytest.raises(ValueError, match="CUDA"):
        register_bbr(epi, epi, epi, init=np.eye(4), device="cpu", execution="cuda_fast")
    with pytest.raises(ValueError, match="CUDA"):
        fMRIVolume_pipeline("bids", "outputs", subject="01", mni_template="template",
                            device="cpu", bbr_execution="cuda_fast")


@pytest.mark.parametrize("options, expected", [([], "auto"), (["--bbr-execution", "cuda_fast"], "cuda_fast")])
def test_fmri_cli_passes_bbr_execution(monkeypatch, options, expected):
    from types import SimpleNamespace
    from fnit.fmri import cli

    observed = {}

    def pipeline(**kwargs):
        observed.update(kwargs)
        return SimpleNamespace(clean_mni="clean.nii.gz")

    monkeypatch.setattr(cli, "fMRIVolume_pipeline", pipeline)
    cli.main(["volume", "--bids-root", "bids", "--derivatives-root", "outputs",
              "--subject", "01", "--mni-template", "template", *options])
    assert observed["bbr_execution"] == expected


@pytest.mark.parametrize("options", [{}, {"execution": "auto"}, {"execution": "batched"},
                                     {"execution": "reference"}, {"execution": "cuda_fast"}])
def test_auto_initialization_routes_to_fast_flirt(monkeypatch, tmp_path, options):
    path = tmp_path / "image.nii"
    nib.save(nib.Nifti1Image(np.zeros((5, 6, 7), np.float32), np.eye(4)), path)
    observed = {}

    def initializer(**kwargs):
        observed.update(kwargs)
        raise RuntimeError("stop after dispatch")

    monkeypatch.setattr("fnit.fmri.bbr.TorchFLIRT", initializer)
    with pytest.raises(RuntimeError, match="stop after dispatch"):
        register_bbr(path, path, path, device="cuda:0", **options)
    assert observed == dict(device="cuda:0", dof=6, cost="normmi",
                            execution="cuda_fast", candidate_batch_size=128)


def test_single_rigid_probe_preserves_euler_rounding_and_centre():
    rng = np.random.default_rng(504)
    params = rng.normal(0., .5, (48, 12))
    params[0, :3] = 0.
    params[1, :3] = [1e-10, -1e-8, 1.1e-8]
    params[2, :3] = [-np.pi / 2, 0., np.pi]
    for probe, centre in zip(params, rng.normal(75., 12., (len(params), 3))):
        expected = fsl_affine_from_parameters_batch(probe[None], centre, 6)[0]
        np.testing.assert_array_equal(_rigid_matrix(probe, centre), expected.numpy())


def test_scalar_cache_retains_initial_matrix_and_step():
    calls = []

    def cost(matrix, step):
        calls.append(matrix)
        return float(step)

    initial = np.eye(4)
    initial[0, 3] = .8
    residual = np.eye(4)
    residual[:2, :2] = [[0., 1.], [-1., 0.]]
    schedule = _BBRSchedule(cost, np.zeros(3), initial, np.eye(4), "batched")
    for step in (200, 200, 2, 2):
        assert schedule.evaluate(residual[None], step) == [float(step)]
    assert schedule.phase_evaluations == {"local_bbr": 2}
    np.testing.assert_array_equal(calls, [residual @ initial] * 2)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
@pytest.mark.parametrize("neurological", [False, True])
def test_fused_boundary_and_device_points_match_tensor_reference(neurological):
    pytest.importorskip("triton")
    rng = np.random.default_rng(826)
    spacing = (1.4, 1., .85)
    affine = np.diag([*spacing, 1.])
    if not neurological:
        affine[0, 0] *= -1.
    mask = np.zeros((17, 19, 21), dtype=np.float32, order="F")
    mask[0:13, 4:15, 3:16] = rng.uniform(.7, 1., (13, 11, 13))
    wm = nib.Nifti1Image(mask, affine)
    for array in (mask, mask.copy(order="C")):
        data = torch.as_tensor(array, device="cuda")
        expected = _smooth_wm(data.cpu(), spacing)
        actual = _smooth_wm(data, spacing).cpu()
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    grey, white, _ = _boundary(wm, wm, device="cpu")
    gpu_grey, gpu_white, _ = _boundary(wm, wm, device="cuda", return_tensors=True)
    assert gpu_grey.is_cuda and gpu_white.is_cuda
    np.testing.assert_array_equal(grey, gpu_grey.cpu().numpy())
    np.testing.assert_array_equal(white, gpu_white.cpu().numpy())
    epi = nib.Nifti1Image(rng.uniform(10, 90, mask.shape).astype(np.float32), affine)
    cost = _BBRCost(epi, gpu_grey, gpu_white, "cuda")
    expected = _BBRCost(epi, grey, white, "cpu", use_fused=False)
    torch.testing.assert_close(cost.points.cpu(), expected.points, rtol=0, atol=0)
    for step in (2, 200):
        assert cost(np.eye(4), step) == expected(np.eye(4), step)
