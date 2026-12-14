"""Validate the joint motion fit and the per-shell terminal rejection check."""


from types import SimpleNamespace

import numpy as np
import pytest
import torch

from fnit.eddy import EDDYConfig, cli, ukb
from fnit.eddy.fsl2111_strict.outlier import detect_slice_outliers


DEVICES = ["cpu"] + (["cuda:0"] if torch.cuda.is_available() else [])


def test_pinned_defaults_and_validation():
    assert EDDYConfig().output_fov == "fsl_cuda"
    assert EDDYConfig(output_fov="fsl_cpu").output_fov == "fsl_cpu"
    with pytest.raises(ValueError, match="output_fov"):
        EDDYConfig(output_fov="unknown")
    for former_option in ("outlier_statistics", "offset_model"):
        with pytest.raises(TypeError):
            EDDYConfig(**{former_option: "unknown"})


@pytest.mark.parametrize("raw", [False, True])
def test_explicit_options_reach_the_solver(monkeypatch, raw):
    called = []

    class Recorder:
        def __init__(self, device, config):
            called.append(config)

        def run(self, *args, **kwargs):
            return SimpleNamespace(qc={})

    monkeypatch.setattr(cli, "TorchEDDY", Recorder)
    monkeypatch.setattr(ukb, "TorchEDDY", Recorder)
    monkeypatch.setattr(ukb, "prepare_ukb_eddy", lambda *args, **kwargs: {})
    args = (
        ["--raw-dir", "dwi", "--topup-dir", "topup", "--output-dir", "result"]
        if raw
        else [
            "--imain",
            "img",
            "--mask",
            "mask",
            "--acqp",
            "acq",
            "--index",
            "idx",
            "--bvecs",
            "vec",
            "--bvals",
            "val",
            "--out",
            "result",
        ]
    )
    cli.main([*args, "--device", "cpu", "--output-fov", "fsl_cpu"])
    assert called == [EDDYConfig(output_fov="fsl_cpu")]


@pytest.mark.parametrize("device", DEVICES)
def test_shell_stats_ignore_previous_rejections_and_small_slices(device):
    # Interleaved shells with different offsets, variances, and voxel counts.
    x = np.array(
        [[1.0, 2.0, 10.0], [15.0, 20.0, 22.0], [3.0, 5.0, -40.0], [10.0, 80.0, 24.0]]
    )
    n = np.array([[2, 4, 1], [3, 3, 2], [4, 2, 4], [3, 4, 3]])
    prev = np.zeros_like(n, dtype=bool)
    prev[2, 2] = True
    m = np.arange(4)[None, :, None] < n[:, None, :]
    obs = torch.as_tensor(x, device=device)[:, None, None, :].expand(-1, 4, 1, -1)
    args = (
        obs,
        torch.zeros_like(obs),
        torch.as_tensor(m, device=device)[:, :, None, :],
        torch.as_tensor(prev, device=device),
    )
    shells = [[0, 2], [1, 3]]
    stats = detect_slice_outliers(*args, minvox=2, shells=shells)
    expected = np.zeros_like(x)
    for group in shells:
        select = (n[group] >= 2) & ~prev[group]
        values = x[group][select]
        weights = n[group][select]
        centre = np.average(values, weights=weights)
        scale = np.sqrt(np.sum(weights * (values - centre) ** 2) / (len(values) - 1))
        expected[group] = (x[group] - centre) * np.sqrt(n[group]) / scale
    np.testing.assert_allclose(
        stats.n_stdev.cpu().numpy()[n >= 2], expected[n >= 2], rtol=1e-6
    )
    np.testing.assert_array_equal(
        stats.outlier_map.cpu().numpy(), (expected < -4) & (n >= 2)
    )
    pooled = detect_slice_outliers(*args, minvox=2)
    assert not torch.equal(stats.n_stdev, pooled.n_stdev)
    with pytest.raises(ValueError, match="partition"):
        detect_slice_outliers(*args, minvox=2, shells=[[0, 0], [2, 3]])


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("with_field", [False, True])
def test_field_and_no_field_preserve_full_model_and_final_reference(
    monkeypatch, device, tmp_path, with_field
):
    import nibabel as nib
    from fnit.eddy import TorchEDDY
    from fnit.eddy.fsl2111_strict import pipeline

    rng = np.random.default_rng(29)
    shape = (10, 11, 9)
    data = rng.uniform(20, 80, size=(*shape, 7)).astype(np.float32)
    affine = np.diag([-2.0, 2.0, 2.0, 1.0])
    nib.save(nib.Nifti1Image(data, affine), tmp_path / "input.nii")
    nib.save(nib.Nifti1Image(np.ones(shape, np.uint8), affine), tmp_path / "mask.nii")
    np.savetxt(tmp_path / "acq", [[0, -1, 0, 0.06]])
    np.savetxt(tmp_path / "idx", np.ones((1, 7)), fmt="%d")
    gradients = rng.normal(size=(3, 6))
    gradients /= np.linalg.norm(gradients, axis=0)
    np.savetxt(tmp_path / "bvec", np.column_stack([np.zeros(3), gradients]))
    np.savetxt(tmp_path / "bval", [[0, 1000, 1000, 2000, 1000, 2000, 2000]])
    calls, references = [], []
    rereference = pipeline.rereference_movement

    def observe_reference(movement, *args):
        references.append(len(movement))
        return rereference(movement, *args)

    def update(prediction, scan, params, *args, active_indices, **kwargs):
        calls.append(tuple(active_indices))
        proposal = params.clone()
        proposal[0] += len(calls) * 0.001
        return proposal, {"mss": 0.0}

    monkeypatch.setattr(pipeline, "parameter_update", update)
    monkeypatch.setattr(pipeline, "rereference_movement", observe_reference)
    checks = []
    saved = []
    detect = pipeline.detect_slice_outliers

    def observe_check(*args, **kwargs):
        checks.append(kwargs.get("shells") is not None)
        return detect(*args, **kwargs)

    def observe_replace(outliers, frames, work, *args):
        if not saved:
            saved.append(work.clone())
            work[frames[0], 0, 0, 1] = -1
        else:
            torch.testing.assert_close(work, saved[0], rtol=0, atol=0)
        return {}

    monkeypatch.setattr(pipeline, "detect_slice_outliers", observe_check)
    monkeypatch.setattr(pipeline, "_replace_outliers", observe_replace)
    config = EDDYConfig(
        niter=2,
        fwhm_mm=(0.0, 0.0),
        gp_nm_maxiter=2,
        nvoxhp=8,
        enable_post_eddy_shell_alignment=False,
    )
    if with_field:
        def field(_topup, shape, device, axis):
            return torch.full(shape, 0.2, device=device), None, None

        monkeypatch.setattr(pipeline, "_load_topup_field", field)
        monkeypatch.setattr(
            pipeline, "_init_movement_from_topup",
            lambda *args: torch.zeros((7, 6), device=device),
        )
    result = TorchEDDY(device=device, config=config)(
        *[
            tmp_path / name
            for name in ("input.nii", "mask.nii", "acq", "idx", "bvec", "bval")
        ],
        gp_seed=13,
        topup="valid_field_prefix" if with_field else None,
    )
    assert calls == [tuple(range(16))] * 12
    assert references == [6, 7] * 3
    assert result.parameters.shape == (7, 16)
    assert np.isfinite(result.parameters).all()
    np.testing.assert_allclose(result.parameters[1, :6], 0.0, atol=1e-5)
    expected = "within_shell_each_iteration" if with_field else "within_shell_after_registration"
    assert result.qc["outlier_check"] == expected
    assert result.qc["outlier_inverse_jacobian_max"] == 3.0
    assert checks == [with_field, with_field, True]
    assert saved
