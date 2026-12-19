"""Regression tests for single-decode FEAT, independent scaling and output masks."""
import json
from types import SimpleNamespace

import nibabel as nib
import numpy as np
import pytest
import torch

from fnit.fmri import pipeline
from fnit.mcflirt.core import mcflirt_output_dtype


@pytest.mark.parametrize("dtype,slope,inter", [
    ("i2", 650.87841796875, 0.), ("i2", .78, 3.), ("u2", 1., 0.),
    ("i2", 1., 0.), ("f4", 1., 0.), ("f8", 1., 0.),
])
def test_decoded_input_preserves_mcflirt_types_and_values(tmp_path, dtype, slope, inter):
    raw = np.arange(5 * 9 * 7 * 8).reshape(5, 9, 7, 8).astype(dtype)
    image = nib.Nifti1Image(raw, np.diag([1.3, 1.7, 2.4, 1.]))
    image.header.set_slope_inter(slope, inter)
    image.header.set_zooms((1.3, 1.7, 2.4, 0.92))
    image.header.set_xyzt_units("mm", "sec")
    path = tmp_path / "bold.nii.gz"
    nib.save(image, path)
    disk = nib.load(path)
    decoded = pipeline._materialize_motion_input(disk)
    assert decoded.get_data_dtype() == mcflirt_output_dtype(
        disk.get_data_dtype(), slope=disk.dataobj.slope, intercept=disk.dataobj.inter,
    )
    assert np.array_equal(decoded.dataobj, np.asarray(disk.dataobj, dtype=np.float32))
    assert np.array_equal(decoded.affine, disk.affine)
    assert decoded.header.get_zooms() == disk.header.get_zooms()
    assert decoded.header.get_xyzt_units() == disk.header.get_xyzt_units()


def test_feat_uses_undilated_multiplier_and_dilated_output(monkeypatch, tmp_path):
    """Unit test only. CPU stubs distinguish p50 support from the analysis mask."""
    root = tmp_path / "bids"
    folder = root / "sub-01" / "ses-test"
    (folder / "func").mkdir(parents=True)
    (folder / "anat").mkdir()
    (root / "dataset_description.json").write_text(json.dumps({"Name": "unit", "BIDSVersion": "1.11.0"}))
    vals = np.ones((6, 5, 7, 8), dtype=np.float32) * 23
    vals[1, 2, 3] = 50
    vals[0, 0, 0] = 55
    prefix = folder / "func" / "sub-01_ses-test_task-rest_acq-multiband4_bold"
    prefix.with_suffix(".json").write_text(json.dumps({"TaskName": "rest", "RepetitionTime": 1.}))
    nib.save(nib.Nifti1Image(vals, np.eye(4)), prefix.with_suffix(".nii.gz"))
    nib.save(nib.Nifti1Image(vals[..., 0], np.eye(4)), folder / "anat/sub-01_ses-test_T1w.nii.gz")

    def fake_scale(data, affine):
        strict = torch.zeros(data.shape[:3], dtype=torch.bool)
        strict[1, 2, 3] = True
        return {"multiplier": 200.}, strict.clone(), strict

    def fake_fit(self, raw, reference, **kwargs):
        return SimpleNamespace(corrected=raw, parameters=np.zeros((8, 6)),
                               matrices=np.repeat(np.eye(4)[None], 8, axis=0))

    monkeypatch.setattr(pipeline.TorchMCFLIRT, "run", fake_fit)
    monkeypatch.setattr(pipeline, "feat_scaling", fake_scale)
    helper = pipeline._feat_mask_and_scale
    monkeypatch.setattr(pipeline, "_feat_mask_and_scale", lambda x, a, d: helper(x, a, "cpu"))
    monkeypatch.setattr(pipeline, "gaussian_highpass", lambda x, **kwargs: x)
    args = dict(bids_root=root, output_dir=tmp_path / "result", subject="01",
                session="test", acquisition="multiband4")
    result = pipeline.run_feat_core(**args, device="cuda:0")
    actual = np.asarray(nib.load(result.mask).dataobj)
    expected = np.zeros(vals.shape[:3], dtype=bool)
    expected[0:3, 1:4, 2:5] = True
    assert np.array_equal(actual, expected)
    assert result.intensity_factor == 200.
    assert np.array_equal(np.asarray(nib.load(result.filtered_func_data).dataobj),
                          vals * expected[..., None] * 200.)
    with pytest.raises(ValueError, match="requires CUDA"):
        pipeline.run_feat_core(**args, device="cpu", brain_extraction="feat")
