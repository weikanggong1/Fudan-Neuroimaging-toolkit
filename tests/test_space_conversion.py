from pathlib import Path

import nibabel as nib
import numpy as np
import pytest
from scipy.ndimage import map_coordinates
import torch

from fnit.space_conversion import _resolve_space, _sample_volume, _save_gifti


@pytest.mark.parametrize(("name", "density"), [("fsaverage4", "3k"),
                         ("fsaverage5", "10k"), ("fsaverage6", "41k"),
                         ("fsaverage7", "164k"), ("fsaverage", "164k")])
def test_freesurfer_mesh_names(name, density):
    assert _resolve_space(name, None) == ("fsaverage", density)
    assert _resolve_space(name, density) == ("fsaverage", density)


def test_conflicting_mesh_density():
    with pytest.raises(ValueError, match="fsaverage5 requires density 10k"):
        _resolve_space("fsaverage5", "41k")


def test_partial_field_of_view_and_half_voxel_label():
    data = np.arange(8, dtype=np.int16).reshape(2, 2, 2)
    image = nib.Nifti1Image(data, np.eye(4))
    ras = np.array([[-0.1, 0, 0], [0.5, 0, 0]])
    nearest = _sample_volume(image, ras, torch.device("cpu"), True, validate_labels=True)
    np.testing.assert_array_equal(nearest[:, 0], [0, 4])
    linear = _sample_volume(image, ras, torch.device("cpu"), False)
    np.testing.assert_array_equal(linear[:, 0], [np.nan, 2])


def test_fractional_label_is_rejected_even_outside_the_sampled_region():
    image = nib.Nifti1Image(np.full((2, 2, 2), 1.5), np.eye(4))
    with pytest.raises(ValueError, match="finite integers"):
        _sample_volume(image, np.array([[-1, 0, 0]]), torch.device("cpu"), True,
                       validate_labels=True)


def test_gifti_from_volume_records_the_keys_of_all_frames(tmp_path):
    values = np.array([[0, 3], [3, 12]], dtype=np.int32)
    image = nib.load(_save_gifti(values, tmp_path / "left.label.gii", True))
    assert image.labeltable.get_labels_as_dict() == {0: "Background", 3: "3", 12: "12"}
    np.testing.assert_array_equal(np.stack([frame.data for frame in image.darrays], axis=1), values)


def test_real_t1_world_coordinates_match_trilinear_reference():
    image = nib.load(str(Path(__file__).resolve().parents[1] /
                         "examples/data/sub-01_T1w.nii.gz"))
    data = np.asarray(image.dataobj, dtype=np.float32)
    candidates = np.argwhere(data > np.percentile(data[data > 0], 75))
    voxels = candidates[np.linspace(0, len(candidates) - 1, 100, dtype=int)].astype(float)
    voxels += [0.2327, 0.6183, 0.7729]
    ras = nib.affines.apply_affine(image.affine, voxels)
    got = _sample_volume(image, ras, torch.device("cpu"), nearest=False)[:, 0]
    expected = map_coordinates(data, voxels.T, order=1, mode="constant", cval=0)
    np.testing.assert_array_equal(got, expected)


def test_real_t1_world_coordinates_match_nearest_reference():
    image = nib.load(str(Path(__file__).resolve().parents[1] /
                         "examples/data/sub-01_T1w.nii.gz"))
    data = np.asarray(image.dataobj, dtype=np.float32)
    voxels = np.array([[20.2, 30.1, 40.4], [55.8, 60.9, 70.7], [90.1, 80.2, 60.3]])
    ras = nib.affines.apply_affine(image.affine, voxels)
    got = _sample_volume(image, ras, torch.device("cpu"), nearest=True)[:, 0]
    expected = map_coordinates(data, voxels.T, order=0, mode="constant", cval=0)
    np.testing.assert_array_equal(got, expected)
