"""Regression tests for FNIRT storage orientation and coefficient round trips."""

import nibabel as nib
import numpy as np

from fnit.applywarp import TorchApplyWarp
from fnit.fnirt.io import load_fsl_coefficients
from fnit.fnirt.registration import GMFNIRTConfig, TorchFNIRT


def _image(data, reverse):
    affine = np.diag([-2.0, 2.5, 2.0, 1.0])
    if reverse:
        affine[0, 0] = 2.0
        affine[0, 3] = -2.0 * (data.shape[0] - 1)
        data = data[::-1]
    return nib.Nifti1Image(data.astype(np.float32), affine)


def test_fnirt_x_storage_and_coefficient_roundtrip(tmp_path):
    """Changing storage order must preserve a nonzero fit in scaled-mm space."""
    x, y, z = np.indices((16, 18, 20))
    fixed = np.exp(-((x - 6)**2 + (y - 9)**2 + (z - 10)**2) / 24)
    moving = np.exp(-((x - 7)**2 + (y - 8)**2 + (z - 10)**2) / 24)
    mask = (fixed > 0.05) & (x > 2)
    config = GMFNIRTConfig(
        subsampling=(2, 1),
        maximum_iterations=(1, 1),
        input_fwhm_mm=(2.0, 0.0),
        reference_fwhm_mm=(2.0, 0.0),
        regularization=(20.0, 10.0),
        estimate_intensity=(True, False),
        apply_reference_mask=(True, True),
        warp_resolution_mm=(6.0, 7.5, 6.0),
    )
    world = np.eye(4)
    world[:3, 3] = [0.5, 0.25, -0.25]
    # The internal FSL x direction is the opposite of world x in both encodings.
    expected_flirt = world.copy()
    expected_flirt[0, 3] *= -1.0
    register = TorchFNIRT(device="cpu", config=config)
    apply_warp = TorchApplyWarp(device="cpu")
    baseline = None
    for moving_flip, fixed_flip in ((False, False), (True, False), (False, True), (True, True)):
        source = _image(moving, moving_flip)
        reference = _image(fixed, fixed_flip)
        result = register(source, reference, world, reference_mask=_image(mask, fixed_flip))
        if baseline is None:
            baseline = result
            assert np.max(np.abs(result.coefficients)) > 0.01
        np.testing.assert_allclose(result.coefficients, baseline.coefficients, atol=1e-6, rtol=0)
        for name in ("moved", "pull_transform", "nonlinear_jacobian", "full_pull_jacobian", "modulated_gm"):
            image = getattr(result, name)
            np.testing.assert_allclose(image.affine, reference.affine)
            actual = np.asarray(image.dataobj)
            if fixed_flip:
                actual = actual[::-1]
            np.testing.assert_allclose(actual, getattr(baseline, name).dataobj, atol=1e-6, rtol=0)

        path = tmp_path / f"coef_{moving_flip}_{fixed_flip}.nii"
        nib.save(result.coefficient_image, path)
        loaded = load_fsl_coefficients(path)
        np.testing.assert_array_equal(loaded.coefficients, result.coefficients)
        np.testing.assert_allclose(loaded.affine_forward, expected_flirt, atol=1e-6)
        reapplied = apply_warp(source, reference, warp=path)
        # FSL applywarp masks outside-FOV samples. FNIRT --iout retains
        # their partial zero-padded values. Check both contracts explicitly.
        support = reapplied.valid_mask
        assert support.any()
        np.testing.assert_allclose(np.asarray(reapplied.image.dataobj)[support],
                                   np.asarray(result.moved.dataobj)[support], atol=2e-6, rtol=0)
        assert not np.any(np.asarray(reapplied.image.dataobj)[~support])
