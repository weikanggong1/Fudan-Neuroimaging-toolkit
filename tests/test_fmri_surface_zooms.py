"""Header-only BOLD geometry must agree with nibabel after RAS reorientation."""
from itertools import permutations, product

import nibabel as nib
import numpy as np
import pytest

from fnit.fmri.surface_volume import _canonical_zooms


@pytest.mark.parametrize("constructor", [nib.Nifti1Image, nib.Nifti2Image])
@pytest.mark.parametrize("shape", [(4, 5, 6), (4, 5, 6, 3)])
def test_zooms_all_axis_orders_with_oblique_affines(constructor, shape):
    values = np.zeros(shape, np.float32)
    directions = np.array([[1.81251, .023, .01], [.004, 2.31247, .032], [.01, .03, 3.5]])
    for order in permutations(range(3)):
        for signs in product((-1, 1), repeat=3):
            affine = np.eye(4)
            affine[:3, :3] = directions[:, order] * signs
            image = constructor(values, affine)
            original = image.header.binaryblock
            expected = np.round(nib.as_closest_canonical(image).header.get_zooms()[:3], 3)
            np.testing.assert_array_equal(_canonical_zooms(image), expected)
            assert image.header.binaryblock == original


def test_header_only_access_for_compressed_las_bold(tmp_path, monkeypatch):
    filename = tmp_path / "bold.nii.gz"
    image = nib.Nifti1Image(np.ones((5, 6, 7, 4), np.float32), np.diag([-2., 3., 4., 1.]))
    nib.save(image, filename)
    loaded = nib.load(filename)

    def unexpected_read(*args, **kwargs):
        pytest.fail("BOLD samples read during a header-only voxel size check")

    monkeypatch.setattr(nib.arrayproxy.ArrayProxy, "_get_unscaled", unexpected_read)
    np.testing.assert_array_equal(_canonical_zooms(loaded), [2., 3., 4.])
