"""CPU checks for benchmark scoring, process invocation and output protection."""

import importlib.util
from pathlib import Path
import sys

import nibabel as nib
import numpy as np
import pytest

from fnit.fnirt import load_fsl_coefficients, make_fsl_coefficient_image
from fnit.fnirt.spline import fsl_control_shape


@pytest.fixture
def tool():
    path = Path(__file__).resolve().parents[2] / "tools/benchmark_fnirt_cuda.py"
    spec = importlib.util.spec_from_file_location("benchmark_fnirt_cuda", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _coefficients(affine, offset=0.):
    shape, spacing = (7, 8, 9), (2, 2, 2)
    values = np.zeros((*fsl_control_shape(shape, spacing), 3), np.float32)
    values[..., 1] = offset
    image = make_fsl_coefficient_image(values, shape, (2., 2., 2.), spacing, affine)
    return load_fsl_coefficients(image)


def test_rms_includes_inverse_affine_and_displacement(tool):
    shifted = np.eye(4)
    shifted[1, 3] = 3.
    native = _coefficients(np.eye(4))
    assert tool.warp_rms_mm(_coefficients(shifted), native) == pytest.approx(3.)
    assert tool.warp_rms_mm(_coefficients(shifted, 2.), native) == pytest.approx(1.)


def test_scores_and_grid_validation(tool, tmp_path):
    ref = nib.Nifti1Image(np.ones((7, 8, 9), np.float32), np.diag([2., 2., 2., 1.]))
    paths = {k: tmp_path/f"{k}.nii" for k in tool.OUTPUTS}
    nib.save(_coefficients(np.eye(4)).image, paths["cout"])
    nib.save(ref, paths["jout"])
    values = np.arange(504, dtype=np.float32).reshape(ref.shape)
    nib.save(nib.Nifti1Image(values, ref.affine), paths["iout"])
    native = tool.read_outputs(paths, ref)
    jac = np.ones_like(values)
    jac[0, 0, :2] = (-1., 0.)
    paths["jout"] = tmp_path/"candidate_jac.nii"
    nib.save(nib.Nifti1Image(jac, ref.affine), paths["jout"])
    scores = tool.compare(paths, ref, native, True)
    assert scores["iout"]["r"] == pytest.approx(1.)
    assert scores["jout"]["nonpositive_fnit"] == 2
    assert scores["jout"]["nonpositive_fsl"] == 0
    assert scores["jout"]["mae"] == pytest.approx(3/504)
    assert scores["jout"]["r"] is None
    assert scores["warp_rms_mm"] == 0.
    with pytest.raises(ValueError, match="网格"):
        tool.read_outputs(paths, nib.Nifti1Image(jac, np.eye(4)))


def test_output_dir_is_exclusive_and_native_paths_are_read_only(tool, tmp_path):
    source = tmp_path/"source.nii"
    source.write_bytes(b"unaltered")
    args = [f"--{name}={source}" for name in ("moving", "ref", *tool.OUTPUTS)]
    args += ["--work-dir", str(tmp_path/"run"), "--fsl-seconds", "3", "4"]
    options = tool.parse_args(args)
    cmd = tool.command(options, {k: options.work_dir/f"{k}.nii" for k in tool.OUTPUTS})
    assert cmd[:3] == [sys.executable, "-m", "fnit.fnirt"]
    assert "--overwrite" not in cmd and f"--iout={source}" not in cmd
    for extra in (["--config", "gm"], ["--repeats", "0"], ["--fsl-seconds", "nan"]):
        with pytest.raises(SystemExit):
            tool.parse_args(args+extra)
    options.work_dir.mkdir()
    with pytest.raises(SystemExit):
        tool.main(args)
    assert source.read_bytes() == b"unaltered"
