"""Physical crop extents are stable to the rounding of MGH direction cosines."""

import numpy as np
import nibabel as nib

from fnit.gems.brainstem import _working_grid_shape, make_brainstem_working_image
from fnit.gems.recipes.base import working_image
from types import SimpleNamespace


def test_nearly_unit_voxel_does_not_add_a_plane_or_shift_the_crop():
    spacing = np.array([1, 1 + 2**-23, 1 + 2**-23])
    image = nib.Nifti1Image(np.zeros((56, 56, 56), dtype=np.float32), np.diag([*spacing, 1]))
    coarse = np.zeros(image.shape, np.int32)
    coarse[16:40, 16:40, 16:40] = 16
    context = SimpleNamespace(image=image, data=image.dataobj, coarse_segmentation=coarse)
    for result, labels, _ in (
        make_brainstem_working_image(image, coarse, .5),
        working_image(context, (16,), .5),
    ):
        assert result.shape == labels.shape == (108, 108, 108)
        np.testing.assert_allclose(result.affine[:3, 3], 1, atol=1e-5)
        np.testing.assert_allclose(np.diag(result.affine)[:3], .5, atol=1e-6)


def test_real_fractional_voxels_still_round_outward():
    assert _working_grid_shape([50, 60, 80], [.33333] * 3) == (151, 181, 241)
    assert _working_grid_shape([50, 60, 80], [.5, .5, .49999]) == (100, 120, 161)
