"""Round-trip tests for the label image and LUT used by the public SynthSeg path."""

import nibabel as nib
import numpy as np

from fnit.synthseg_parc.color_lut import attach_color_lut
from fnit.synthseg_parc.synthseg import _segmentation_image, resample_from_to


def test_nifti_output_and_embedded_lut(tmp_path):
    lut = tmp_path / "FreeSurferColorLUT.txt"
    lut.write_text("# label table\n0 Unknown 0 0 0 0\n3 Cortex 205 62 78 0\n")
    data = np.zeros((3, 4, 5), dtype=np.int32)
    data[1, 2, 3] = 3
    affine = np.diag([1., 2., 3., 1.])
    volume = _segmentation_image(data, nib.Nifti1Image(data, affine), affine)
    attach_color_lut(volume, lut)
    output = tmp_path / "seg.nii.gz"
    nib.save(volume, output)
    image = nib.load(output)
    np.testing.assert_array_equal(np.asarray(image.dataobj), data)
    np.testing.assert_allclose(image.affine, affine)
    assert image.header.extensions.get_codes() == [14]
    assert b"Cortex" in image.header.extensions[0].get_content()


def test_keep_geometry_rounds_half_voxel_up():
    data = np.arange(4, dtype=np.int32).reshape(4, 1, 1)
    target = np.eye(4)
    target[0, 3] = 0.5
    result = resample_from_to(nib.Nifti1Image(data, np.eye(4)), ((3, 1, 1), target), order=0)
    np.testing.assert_array_equal(np.asarray(result.dataobj)[:, 0, 0], [1, 2, 3])
    np.testing.assert_array_equal(result.affine, target)
