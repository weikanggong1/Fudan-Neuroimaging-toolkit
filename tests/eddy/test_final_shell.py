"""Only the final check may switch to shell statistics under final_shell."""

from types import SimpleNamespace

import nibabel as nib
import numpy as np
import pytest
import torch

from fnit.eddy import EDDYConfig, TorchEDDY, cli
from fnit.eddy.fsl2111_strict import pipeline


def test_final_shell_cli_reaches_the_solver(monkeypatch):
    seen = []

    class Recorder:
        def __init__(self, device, config):
            seen.append(config)

        def run(self, *args, **kwargs):
            return SimpleNamespace(qc={})

    monkeypatch.setattr(cli, "TorchEDDY", Recorder)
    cli.main(
        [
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
            "--outlier-statistics",
            "final_shell",
        ]
    )
    assert seen == [EDDYConfig(outlier_statistics="final_shell")]


@pytest.mark.parametrize(
    "device", ["cpu"] + (["cuda:0"] if torch.cuda.is_available() else [])
)
def test_only_final_check_uses_shells_and_restores_input(monkeypatch, device, tmp_path):
    rng = np.random.default_rng(67)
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
    checks, before_replace = [], []

    def inspect_detection(original, predicted, valid, old, *args, shells, **kwargs):
        checks.append(shells)
        marked = torch.zeros_like(old)
        marked[0, 3 if len(checks) < 3 else 4] = True
        z = torch.zeros_like(old, dtype=original.dtype)
        return SimpleNamespace(outlier_map=marked, n_stdev=z, n_sqr_stdev=z)

    def replace(marked, frames, work, *args, **kwargs):
        before_replace.append(work.clone())
        plane = int(marked[0].nonzero()[0, 0])
        work[frames[0], :, :, plane] = -1
        return {0: [plane]}

    def update(prediction, scan, params, *args, **kwargs):
        return params, {"mss": 0.0}

    monkeypatch.setattr(pipeline, "detect_slice_outliers", inspect_detection)
    monkeypatch.setattr(pipeline, "_replace_outliers", replace)
    monkeypatch.setattr(pipeline, "parameter_update", update)
    config = EDDYConfig(
        niter=2,
        fwhm_mm=(0.0, 0.0),
        gp_nm_maxiter=2,
        nvoxhp=8,
        outlier_statistics="final_shell",
        enable_post_eddy_shell_alignment=False,
    )
    result = TorchEDDY(device=device, config=config)(
        *[
            tmp_path / name
            for name in ("input.nii", "mask.nii", "acq", "idx", "bvec", "bval")
        ],
        gp_seed=13,
    )
    assert checks == [None, None, [[0, 1, 3], [2, 4, 5]]]
    assert len(before_replace) == 2
    assert torch.equal(*before_replace)
    assert result.outlier_map[1, 4] == 1 and result.outlier_map.sum() == 1
    assert result.qc["outlier_statistics"] == "final_shell"
