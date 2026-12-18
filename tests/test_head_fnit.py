import importlib
import json
from pathlib import Path

import nibabel as nb
import numpy as np
import pytest
import torch

from fnit import FNIT_Head_fnit
from fnit.head_fnit.engine.src.vessels import _components, segment_tof


def test_mra_inheritance_missing_and_conflicts(tmp_path, monkeypatch):
    engine = Path(importlib.import_module("fnit.head_fnit").__file__).parent/"engine"
    monkeypatch.syspath_prepend(str(engine/"src"))
    from tof_select import select_tof
    root = tmp_path / "bids"
    subject = "sub-unit"
    folder = root / subject / "anat"
    folder.mkdir(parents=True)
    assert select_tof(root, subject, None)["status"] == "skipped"
    (root/"angio.json").write_text(json.dumps({"SequenceName": "gre_tof", "MRAcquisitionType": "3D"}))
    for run in ("1", "2"):
        nb.save(nb.Nifti1Image(np.ones((10, 10, 12)), np.eye(4)), folder/f"{subject}_run-{run}_angio.nii.gz")
    assert select_tof(root, subject, None)["status"] == "skipped"
    assert select_tof(root, subject, None, "2")["source"].endswith("run-2_angio.nii.gz")
    (folder/f"{subject}_run-2_angio.json").write_text(json.dumps({"ImageType": ["DERIVED", "MIP"]}))
    assert select_tof(root, subject, None)["source"].endswith("run-1_angio.nii.gz")
    with pytest.raises(ValueError):
        select_tof(root, subject, None, "2")
    (folder/f"{subject}_run-1_angio.json").write_text(json.dumps({"ImageType": ["ORIGINAL", "P"]}))
    assert len(select_tof(root, subject, None)["rejected"]) == 2


def test_empty_subject_no_cuda_or_templates_needed(tmp_path):
    root = tmp_path / "raw"
    (root / "sub-absent" / "ses-02").mkdir(parents=True)
    result = FNIT_Head_fnit(root, "sub-absent", work_root=tmp_path/"work",
                            assets=tmp_path/"assets", mra_only=True)
    assert result["session"] == "ses-02"
    assert result["route"]["reason"] == "No BIDS angio acquisition"
    assert not (Path(result["directory"])/"mni").exists()


def test_reject_output_in_raw(tmp_path):
    with pytest.raises(ValueError):
        FNIT_Head_fnit(tmp_path, "sub-test", assets=tmp_path, work_root=tmp_path / "raw")


def test_vessel_components_connect_diagonally_and_reject_unseeded():
    x = torch.zeros((10,10,10), dtype=torch.bool)
    for i in range(1, 5):
        x[i,i,i] = True
    x[6:9,6,6] = True
    indices = x.view(-1).nonzero().flatten()
    seeds = torch.zeros_like(indices, dtype=torch.bool)
    seeds[3] = True
    kept, groups = _components(x.shape, indices, seeds, x.stride(), 3)
    assert groups == 1
    assert torch.equal(kept, indices[:4])
    assert _components(x.shape, indices, seeds, x.stride(), 5)[1] == 0


def test_flat_contrast_fails():
    x = np.ones((20,20,20), dtype=np.float32)
    with pytest.raises(ValueError, match="Degenerate"):
        segment_tof(x, x, (1,1,1), "cpu")

