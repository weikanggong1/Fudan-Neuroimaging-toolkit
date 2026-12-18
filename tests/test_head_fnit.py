import importlib
import json
from pathlib import Path

import nibabel as nb
import numpy as np
import pytest
import torch

from fnit import FNIT_Head_fnit
from fnit.head_fnit.engine.src.vessels import _connected, _nearest_endpoints, checkpoint, WEIGHT_FILE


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
    with pytest.raises(ValueError, match="Multiple TOF"):
        select_tof(root, subject, None)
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


def test_tof_components_allow_boundary_and_respect_minimum():
    x = torch.zeros((14,14,14), dtype=torch.bool)
    for i in range(10):
        x[i,i,i] = True
    x[11:14,3:6,3] = True
    selected, n, largest = _connected(x)
    assert n == 1 and largest == 10 and selected.sum()==10
    assert selected[0,0,0] and selected[9,9,9]
    with pytest.raises(ValueError, match="minimum"):
        _connected(x,11)


def test_nearest_zoom_anchors_endpoints():
    from scipy.ndimage import zoom
    x = np.arange(13*10*9,dtype=np.float32).reshape(13,10,9)
    shape = (64,64,64)
    y = _nearest_endpoints(torch.from_numpy(x),shape)
    assert np.array_equal(y.numpy(),zoom(x,np.array(shape)/x.shape,order=0,mode="nearest"))
    assert np.array_equal(_nearest_endpoints(y,x.shape).numpy(),x)


def test_outside_weight_is_not_a_fallback(tmp_path):
    with pytest.raises(FileNotFoundError):
        checkpoint(tmp_path)
    path = tmp_path/WEIGHT_FILE
    path.parent.mkdir(parents=True)
    path.write_bytes(b"bad")
    with pytest.raises(ValueError, match="size"):
        checkpoint(tmp_path)


@pytest.mark.parametrize("description", ["MPR", "VR", "MIP", "CROPPED", "projection", "2D", "PHASE", "最大强度投影"])
def test_derived_labels_in_original_images(description, tmp_path, monkeypatch):
    engine = Path(importlib.import_module("fnit.head_fnit").__file__).parent/"engine"
    monkeypatch.syspath_prepend(str(engine/"src"))
    from tof_select import select_tof
    root = tmp_path/"bids"
    folder = root/"sub-01"/"anat"
    folder.mkdir(parents=True)
    stem = "sub-01_acq-TOF_angio"
    nb.save(nb.Nifti1Image(np.zeros((8,8,8)), np.eye(4)), folder/(stem+".nii.gz"))
    (folder/(stem+".json")).write_text(json.dumps({"ImageType":["ORIGINAL","M"],"DerivationDescription":description}))
    assert select_tof(root,"sub-01",None)["status"]=="skipped"


@pytest.mark.parametrize("device", ["cpu"]+(["cuda"] if torch.cuda.is_available() else []))
def test_precise_nearest_center(device):
    from fnit._world_resampling import resample_world_image
    x = np.arange(6*3*3*2,dtype=np.float32).reshape(6,3,3,2)+1
    target = nb.Nifti1Image(x[...,0],np.eye(4))
    for shift, index in ((.499999999,0), (.5,1), (.500000001,1)):
        transform = np.eye(4)
        transform[0,3] = shift
        out = resample_world_image(nb.Nifti1Image(x,np.eye(4)),target,transform,
                interpolation="nearest-center",spatial_chunk_size=7,device=device)
        values = np.asarray(out.dataobj)
        assert np.array_equal(values[:5],x[index:index+5])
        assert not values[5].any()
    with pytest.raises(ValueError,match="requires float64"):
        resample_world_image(target,target,np.eye(4),interpolation="nearest-center",
                             boundary="periodic",device=device)
