"""双遍均值参考、插值精度和 FSL 输出约定。真实数据对照在 validation 中运行。"""
import nibabel as nib
import numpy as np
import pytest

from fnit.fmri.motion import matrices_to_mcflirt_parameters
from fnit.mcflirt import TorchMCFLIRT, core
from fnit.mcflirt.cli import main


def _series():
    x, y, z = np.indices((12, 11, 10))
    base = 20 + x * x + 2 * y + z
    frames = [base, np.roll(base, 1, axis=0) + 3,
              np.roll(base, -1, axis=1) + 7, np.roll(base, 2, axis=2) + 1]
    affine = np.diag([-2.5, 2.5, 2.5, 1.])
    image = nib.Nifti1Image(np.stack(frames, axis=-1).astype(np.int16), affine)
    image.header.set_zooms((2.5, 2.5, 2.5, .735))
    image.header.set_xyzt_units('mm', 'sec')
    image.set_qform(affine, code=1)
    image.set_sform(affine, code=2)
    return image


def _external_reference(image):
    x = np.indices(image.shape[:3])[0]
    # Different intensity centre and NIfTI transform codes on the same spatial grid.
    reference = nib.Nifti1Image((10 + (12 - x) ** 3).astype(np.float32), image.affine)
    reference.set_qform(image.affine, code=2)
    reference.set_sform(image.affine, code=4)
    return reference


def _prescribed_steps(monkeypatch):
    """Preserve registration order and warm starts, make each subvoxel fit distinct."""
    calls = []

    def step(parameters, tolerances, objective, **kwargs):
        calls.append(parameters.copy())
        fitted = parameters.copy()
        fitted[2] += .012
        fitted[3] += .25 + .11 * len(calls)
        return fitted, objective(fitted)

    monkeypatch.setattr(core, 'fsl_coordinate_optimize', step)
    return calls


@pytest.mark.parametrize('external,final_interpolation', [(False, 'linear'), (True, 'spline')])
def test_meanvol_matches_two_separate_fits(tmp_path, monkeypatch, external, final_interpolation):
    image = _series()
    reference = _external_reference(image) if external else None
    engine = TorchMCFLIRT(device='cpu')
    options = dict(stages=1, stage_iterations=(1, 0, 0))
    calls = _prescribed_steps(monkeypatch)

    # The independent first fit uses float32 output: saving an integer corrected
    # series first would truncate interpolated values before taking the mean.
    float_image = nib.Nifti1Image(image.get_fdata(dtype=np.float32), image.affine)
    first = engine.run(float_image, reference, resample=True, **options)
    assert len(calls) == image.shape[3] - int(reference is None)
    aligned = np.asarray(first.corrected.dataobj)
    expected_mean = np.add.accumulate(aligned, axis=3, dtype=np.float32)[..., -1] / np.float32(image.shape[3])
    rounded_mean = np.mean(np.trunc(aligned), axis=3)
    assert np.max(np.abs(expected_mean - rounded_mean)) > .1
    mean_image = nib.Nifti1Image(expected_mean, image.affine)
    second = engine.run(image, mean_image, resample=True, interpolation=final_interpolation, **options)
    expected_starts = np.stack(calls)
    assert not np.allclose(first.matrices, second.matrices)

    calls.clear()
    result = engine.run(image, reference, meanvol=True, output=tmp_path/'motion.nii.gz',
                        mats=True, plots=True, interpolation=final_interpolation, **options)
    np.testing.assert_allclose(calls, expected_starts, rtol=0, atol=1e-12)
    assert result.cost_evaluations == first.cost_evaluations + second.cost_evaluations
    assert result.cost_evaluations == len(calls)
    np.testing.assert_allclose(result.matrices, second.matrices, rtol=0, atol=1e-12)
    np.testing.assert_array_equal(result.corrected.dataobj, second.corrected.dataobj)
    assert result.corrected.get_data_dtype() == image.get_data_dtype()
    np.testing.assert_allclose(result.corrected.header.get_zooms(), image.header.get_zooms())
    for key in ('qform_code', 'sform_code'):
        assert result.reference.header[key] == image.header[key]
        geometry = reference if external else image
        assert result.corrected.header[key] == geometry.header[key]
    np.testing.assert_array_equal(result.reference.dataobj, expected_mean)
    assert result.reference.get_data_dtype() == np.dtype(np.float32)
    mean_path = tmp_path/'motion_mean_reg.nii.gz'
    assert str(result.output_paths['mean_reg']) == str(mean_path)
    saved = nib.load(mean_path)
    assert saved.get_data_dtype() == np.dtype(np.float32)
    np.testing.assert_array_equal(saved.dataobj, expected_mean)
    np.testing.assert_allclose(saved.affine, image.affine)
    matrix_dir = tmp_path/'motion.mat'
    assert sorted(p.name for p in matrix_dir.iterdir()) == [f'MAT_{i:04d}' for i in range(image.shape[3])]
    for i, matrix in enumerate(second.matrices):
        np.testing.assert_allclose(np.loadtxt(matrix_dir/f'MAT_{i:04d}'), matrix, atol=1e-10)
    parameter_reference = reference if external else mean_image
    parameters = matrices_to_mcflirt_parameters(second.matrices, parameter_reference)
    np.testing.assert_allclose(result.parameters, parameters)
    np.testing.assert_allclose(np.loadtxt(tmp_path/'motion.par'), parameters, atol=1e-8)


def test_meanvol_accumulates_float32_in_acquisition_order():
    original = _series()
    data = original.get_fdata(dtype=np.float32)
    point = (3, 4, 5)
    data[point] = [2**24, 1., -(2**24), 4.]
    image = nib.Nifti1Image(data, original.affine)
    result = TorchMCFLIRT(device='cpu').run(image, meanvol=True, stage_iterations=(0, 0, 0))
    assert data[point].mean(dtype=np.float64) == 1.25
    assert np.asarray(result.reference.dataobj)[point] == 1.
    assert result.corrected is None
    assert not result.output_paths


@pytest.mark.parametrize('external', [False, True])
def test_false_preserves_single_pass(tmp_path, external):
    image = _series()
    reference = _external_reference(image) if external else None
    kw = dict(stage_iterations=(0, 0, 0), mats=True)
    engine = TorchMCFLIRT(device='cpu')
    default = engine.run(image, reference, output=tmp_path/'default', **kw)
    explicit = engine.run(image, reference, output=tmp_path/'explicit', meanvol=False, **kw)
    np.testing.assert_array_equal(default.reference.dataobj, explicit.reference.dataobj)
    np.testing.assert_array_equal(default.corrected.dataobj, explicit.corrected.dataobj)
    np.testing.assert_array_equal(default.matrices, explicit.matrices)
    assert default.cost_evaluations == explicit.cost_evaluations
    assert set(default.output_paths) == set(explicit.output_paths) == {'corrected', 'matrices'}
    assert not list(tmp_path.glob('*_mean_reg.nii.gz'))


@pytest.mark.parametrize("suffix", ["", ".nii", ".nii.gz"])
def test_cli_mean_file_name_and_overwrite_guard(tmp_path, monkeypatch, suffix):
    image = _series()
    input_path = tmp_path/'raw.nii.gz'
    extension = suffix or ".nii.gz"
    output = tmp_path/("moco" + suffix)
    corrected = tmp_path/("moco" + extension)
    nib.save(image, input_path)
    _prescribed_steps(monkeypatch)
    args = ['-in', str(input_path), '-out', str(output), '-meanvol', '-mats', '-stages', '1', '--device', 'cpu']
    mean_path = tmp_path/("moco_mean_reg" + extension)
    mean_path.write_bytes(b'existing mean')
    with pytest.raises(SystemExit) as error:
        main(args)
    assert error.value.code == 2
    assert mean_path.read_bytes() == b'existing mean'
    assert not corrected.exists()
    assert not (tmp_path/'moco.mat').exists()
    assert main([*args, '--overwrite']) == 0
    assert nib.load(mean_path).shape == image.shape[:3]
    assert nib.load(corrected).shape == image.shape
    assert len(list((tmp_path/'moco.mat').glob('MAT_*'))) == image.shape[3]
