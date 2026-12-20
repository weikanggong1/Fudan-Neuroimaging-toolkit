"""Storage-coordinate regressions for the EDDY/TOPUP interface, not benchmarks."""

import nibabel as nib
import numpy as np
import pytest

from fnit.eddy import EDDYConfig, TorchEDDY
from fnit.fnirt.spline import fsl_control_shape
from fnit.topup.io import make_topup_coefficient_image


def _inputs(root, axis):
    rng = np.random.default_rng(71)
    shape = (12, 14, 10)
    voxels = (1.5, 2., 2.5)
    i, j, k = np.indices(shape)
    b0 = (80 + 2 * i + j + k).astype(np.float32)
    mask = ((i >= 2) & (i < 9) & (j >= 1) & (j < 13) & (k >= 1)).astype(np.uint8)
    raw = b0[..., None] * rng.uniform(0.3, 0.8, size=(*shape, 8)).astype(np.float32)
    raw[..., :2] = np.stack((b0, b0 + 2), axis=3)
    g = rng.normal(size=(3, 6))
    g /= np.linalg.norm(g, axis=0)
    g = np.column_stack((np.zeros((3, 2)), g))
    np.savetxt(root / 'bvec', g)
    np.savetxt(root / 'bval', [[0, 0, 1000, 1000, 2000, 1000, 2000, 2000]])
    acqp = np.zeros((2, 4))
    acqp[:, axis], acqp[:, 3] = (1, -1), 0.06
    np.savetxt(root / 'acqp', acqp)
    np.savetxt(root / 'index', [[1, 2, 1, 1, 1, 2, 2, 2]], fmt='%d')
    np.savetxt(root / 'field_movpar.txt',
               [[0, 0, 0, 0, 0, 0], [0.17, -0.09, 0.03, 0.003, -0.004, 0.002]])
    spacing = (3, 3, 3)
    x, y, z = np.indices(fsl_control_shape(shape, spacing))
    coeff = ((x - 3) * 1.9 + y * 0.12 - z * 0.04).astype(np.float32)
    nib.save(make_topup_coefficient_image(coeff, shape, voxels, spacing),
             root / 'field_fieldcoef.nii.gz')
    pos = np.diag((*voxels, 1.))
    flip = np.diag((-1., 1., 1., 1.))
    flip[0, 3] = shape[0] - 1
    for label, affine, step in [('negative', pos @ flip, 1), ('positive', pos, -1)]:
        nib.save(nib.Nifti1Image(raw[::step], affine), root / f'{label}.nii.gz')
        nib.save(nib.Nifti1Image(mask[::step], affine), root / f'{label}_mask.nii.gz')


@pytest.mark.parametrize('axis', [0, 1])
def test_topup_eddy_preserves_physical_geometry_and_fsl_vectors(tmp_path, axis):
    _inputs(tmp_path, axis)
    config = EDDYConfig(niter=1, fwhm_mm=(0.,), gp_nm_maxiter=2, nvoxhp=8,
                        enable_post_eddy_shell_alignment=False)
    solver = TorchEDDY('cpu', config=config)
    results = []
    for label in ('negative', 'positive'):
        source = tmp_path / f'{label}.nii.gz'
        result = solver.run(source, tmp_path / f'{label}_mask.nii.gz',
                            tmp_path / 'acqp', tmp_path / 'index',
                            tmp_path / 'bvec', tmp_path / 'bval',
                            topup=tmp_path / 'field', gp_seed=13,
                            out=tmp_path / label / 'data')
        output = nib.load(tmp_path / label / 'data.nii.gz')
        np.testing.assert_array_equal(output.affine, nib.load(source).affine)
        np.testing.assert_array_equal(output.dataobj, result.corrected.dataobj)
        assert np.isfinite(np.asarray(output.dataobj)).all()
        assert np.any(np.asarray(output.dataobj))
        assert min(np.asarray(result.corrected.dataobj).strides) > 0
        results.append(result)
    negative, positive = results
    assert 'canonical_x_flip' not in negative.qc
    assert positive.qc['canonical_x_flip'] is True
    np.testing.assert_array_equal(negative.corrected.dataobj, positive.corrected.dataobj[::-1])
    for key in ('parameters', 'rotated_bvecs', 'movement_rms', 'restricted_movement_rms',
                'outlier_map', 'outlier_n_stdev_map', 'outlier_n_sqr_stdev_map'):
        np.testing.assert_array_equal(getattr(negative, key), getattr(positive, key))
    assert np.any(negative.parameters[:, 3:6])


def test_positive_image_without_topup_keeps_storage_axes(tmp_path, monkeypatch):
    from fnit.eddy.fsl2111_strict import pipeline

    _inputs(tmp_path, axis=0)
    raw_path = tmp_path / 'positive.nii.gz'
    mask_path = tmp_path / 'positive_mask.nii.gz'
    original = np.asarray(nib.load(raw_path).dataobj)
    mask = np.asarray(nib.load(mask_path).dataobj) > 0
    original_b0 = original[..., 0]
    expected_b0 = original_b0 * (100 / float(original_b0[mask].mean()))
    unwarp_many = pipeline._unwarp_many
    captured = []

    def inspect(work, params, field, phase, *args, **kwargs):
        if not captured:
            captured.append(True)
            np.testing.assert_allclose(work[0].numpy(), expected_b0, rtol=1e-6)
            np.testing.assert_array_equal(phase[0].numpy(), [1, 0, 0])
            assert not field.any()
        return unwarp_many(work, params, field, phase, *args, **kwargs)

    monkeypatch.setattr(pipeline, '_unwarp_many', inspect)
    config = EDDYConfig(niter=1, fwhm_mm=(0.,), gp_nm_maxiter=2, nvoxhp=8,
                        enable_post_eddy_shell_alignment=False)
    result = TorchEDDY('cpu', config=config)(
        raw_path, mask_path, tmp_path / 'acqp', tmp_path / 'index',
        tmp_path / 'bvec', tmp_path / 'bval', gp_seed=13)
    assert captured and 'canonical_x_flip' not in result.qc
