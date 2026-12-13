"""Geometry and file-contract tests. Real-subject comparisons are documented separately."""

import nibabel as nib
import numpy as np
import pytest
import torch

from fnit._transforms import AffineTransform, ImageGeometry, load_lta, same_geometry
from fnit.recon_all.mesh_transforms_gpu import (
    _ATLAS, _box_center, _cc_matrix, _format_xfm, _inverse_world,
    _segment_dat, _write, fit_gca, run_transforms,
)


@pytest.mark.parametrize("function", (fit_gca, run_transforms))
def test_requires_cuda_before_touching_files(tmp_path, function):
    with pytest.raises(ValueError, match="CUDA"):
        function(tmp_path, "cpu", weights_dir=tmp_path)
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("function", (fit_gca, run_transforms))
def test_never_replace_existing_registration(tmp_path, function):
    path = tmp_path / "mri/transforms/talairach.lta"
    path.parent.mkdir(parents=True)
    path.write_text("protected")
    with pytest.raises(FileExistsError):
        function(tmp_path, "cuda:0", weights_dir=tmp_path)
    assert path.read_text() == "protected"


def test_inverse_from_voxel_lta_with_anisotropic_geometry(tmp_path):
    atlas = ImageGeometry((193, 229, 193), np.array([
        [1, 0, 0, -96], [0, 1, 0, -132], [0, 0, 1, -78], [0, 0, 0, 1]]))
    native = ImageGeometry((100, 90, 80), np.array([
        [-2, 0, 0, 100], [0, 0, 1, -40], [0, -2, 0, 90], [0, 0, 0, 1]]))
    vox = np.eye(4)
    vox[:3, 3] = (2, -1, 7)
    backward = AffineTransform(vox, source=atlas, target=native, space="voxel")
    forward = _inverse_world(backward)
    assert forward.space == "world"
    assert same_geometry(forward.source, native) and same_geometry(forward.target, atlas)
    np.testing.assert_allclose(forward.matrix @ native.affine @ vox, atlas.affine)
    np.testing.assert_allclose(_inverse_world(forward).convert(space="voxel").matrix, vox)
    filename = tmp_path / "reg.invol_to_targ.lta"
    _write(filename, forward, names=("orig.mgz", "template.nii.gz"))
    reloaded = load_lta(filename)
    assert same_geometry(reloaded.source, native) and same_geometry(reloaded.target, atlas)
    xfm = _format_xfm(reloaded)
    assert xfm.startswith("MNI Transform File\n")
    rows = xfm.split("Linear_Transform =\n")[-1].strip().rstrip(";").splitlines()
    np.testing.assert_allclose(np.asarray([row.split() for row in rows], float), forward.matrix[:3])
    with pytest.raises(ValueError, match="scanner-RAS"):
        _format_xfm(backward)


def test_cc_translation_places_best_slice_at_128():
    report = {"voxel_rotation": np.eye(3), "voxel_translation": [-4, 3, 7], "best_slice": 127}
    transform = _cc_matrix(report)
    np.testing.assert_array_equal(transform @ [131, 80, 90, 1], [128, 83, 97, 1])
    report["voxel_rotation"] = np.diag([-1, 1, 1])
    with pytest.raises(ValueError, match="rotation"):
        _cc_matrix(report)


def test_box_midpoint_and_empty_mask():
    mask = torch.zeros(8, 10, 7, dtype=torch.bool)
    mask[1:5, 4:9, 3] = True
    assert _box_center(mask) == [3, 6, 3]
    with pytest.raises(ValueError, match="Empty"):
        _box_center(~torch.ones_like(mask))


def test_segment_record_uses_reported_range_after_clipping():
    stats = dict(wm_mean=96.4, wm_std=5.1, gm_mean=76.4, gm_std=10.,
                 wm_low=86.4, gray_hi=95.4)
    assert _segment_dat(stats).splitlines() == [
        "WM: 96.4 +- 5.1", "GM: 76.4 +- 10.0",
        "setting bottom of white matter range to 86.4",
        "setting top of gray matter range to 95.4",
    ]
    with pytest.raises(ValueError, match="statistics"):
        _segment_dat(dict(stats, wm_std=np.nan))


def test_reuse_requires_matching_affine(tmp_path):
    mri = tmp_path / "mri"
    mri.mkdir()
    image = nib.MGHImage(np.zeros((3, 3, 3), np.uint8), np.eye(4))
    nib.save(image, mri / "orig.mgz")
    target = ImageGeometry((256,)*3, np.eye(4))
    transform = AffineTransform(np.eye(4), source=image, target=target, space="voxel")
    transform.save(mri / "transforms/talairach.lta")
    wrong = np.eye(4)
    wrong[0, 3] = 1.
    with pytest.raises(ValueError, match="GCA report"):
        run_transforms(tmp_path, "cuda:0", weights_dir=tmp_path,
                       gca_report={"atlas": _ATLAS, "matrix": wrong.tolist()})
    assert not (mri / "segment.dat").exists()
