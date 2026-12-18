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


def test_head_qsm_ppb_provenance_and_stale_csf(tmp_path):
    from fnit.head_fnit.engine.src.qsm_units import checked, check_reference, metadata, source

    # Physical units apply to decoded values. Negative voxels retain their sign.
    values = np.arange(-4, 4, dtype=np.float32).reshape((2, 2, 2))
    scanner = tmp_path / "scanner_QSM.nii.gz"
    nb.save(nb.Nifti1Image(values / 1000, np.eye(4)), scanner)
    unit_file = tmp_path / "scanner_QSM.json"
    with pytest.raises(ValueError, match="DICOM"):
        source(scanner)
    unit_file.write_text(json.dumps({"Units": "ppm"}))
    data, info = source(scanner)
    assert info["SourceUnits"] == "ppm" and info["ScaleToPPB"] == 1000
    np.testing.assert_allclose(data, values)
    records = {}
    for name, reference, array in (("QSM_vendor", "vendor", data), ("QSM_csf", "CSF", data - 2)):
        path = tmp_path / (name + ".nii.gz")
        nb.save(nb.Nifti1Image(array, np.eye(4)), path)
        record = metadata(path, info, reference)
        if reference == "CSF":
            record["offset"] = 2.0
        (tmp_path / (name + ".json")).write_text(json.dumps(record))
        records[name] = record
        assert checked(path, reference)["Units"] == "ppb"
        np.testing.assert_array_equal(source(path)[0], array)
    qc = dict(Units="ppb", units="ppb", QSMProvenance=info, offset=2.0,
              source_sha256=records["QSM_vendor"]["ImageSHA256"],
              csf_sha256=records["QSM_csf"]["ImageSHA256"])
    check_reference(tmp_path, qc)
    with pytest.raises(ValueError, match="Stale QSM"):
        check_reference(tmp_path, dict(qc, units="ppm"))
    nb.save(nb.Nifti1Image(data + 1, np.eye(4)), tmp_path / "QSM_vendor.nii.gz")
    with pytest.raises(ValueError, match="unverified ppb"):
        check_reference(tmp_path, qc)


def test_head_qsm_required_units_and_staging(tmp_path, monkeypatch):
    engine = Path(importlib.import_module("fnit.head_fnit").__file__).parent / "engine"
    monkeypatch.syspath_prepend(str(engine / "src"))
    from bids_stage import choose_scans, materialize

    bids, sup, subject = tmp_path / "bids", tmp_path / "extra", "sub-unit"
    anat = bids / subject / "anat"
    scanner = sup / subject / "scanner"
    for folder in (anat, scanner):
        folder.mkdir(parents=True)
    image = nb.Nifti1Image(np.ones((3, 3, 3), np.float32), np.eye(4))
    for i in range(1, 5):
        stem = f"{subject}_echo-{i}_part-mag_MEGRE"
        nb.save(image, anat / (stem + ".nii.gz"))
        (anat / (stem + ".json")).write_text(json.dumps({"EchoTime": .005 * i}))
    assert "QSM" in choose_scans(bids, subject, None, sup)[0]["skipped"]
    nb.save(image, scanner / (subject + "_QSM.nii.gz"))
    with pytest.raises(ValueError, match="DICOM"):
        choose_scans(bids, subject, None, sup)
    (scanner / (subject + "_QSM.json")).write_text(json.dumps({"Units": "ppb"}))
    plan, items = choose_scans(bids, subject, None, sup)
    assert plan["ready"]["QSM"]["ScaleToPPB"] == 1
    _, staged = materialize(plan, items, tmp_path / "stage")
    materialize(plan, items, tmp_path / "stage")
    sidecar = next(staged.glob("*/*/scanner/*_QSM.json"))
    sidecar.write_text(json.dumps({"Units": "ppm"}))
    with pytest.raises(ValueError, match="Staged QSM changed"):
        materialize(plan, items, tmp_path / "stage")


@pytest.mark.parametrize("backend", [np.asarray, torch.as_tensor])
def test_asl_signal_statistics(backend, tmp_path):
    from fnit.head_asl.signals import signal_rows, write_signals

    data = np.arange(-3, 9, dtype=np.float32).reshape(2, 2, 3)
    m0 = np.arange(12, dtype=np.float32).reshape(data.shape)
    m0[0, 0, 1] = np.nan
    valid = np.ones_like(data, dtype=bool)
    rows = signal_rows("roi", backend(valid), backend(data), "delta.nii.gz", 1.5, backend(m0))
    assert [x["Nvoxels"] for x in rows] == [12, 10]
    assert rows[0]["Value"] == pytest.approx(data.mean())
    assert rows[1]["Value"] == pytest.approx(np.mean(data[m0 > 0] / m0[m0 > 0]))
    assert rows[1]["Units"] == "ratio"
    missing = signal_rows("roi", backend(data > 0), backend(data), "vendor.nii.gz", measure="vendor_CBF")
    assert np.isnan(missing[0]["Value"])
    write_signals(tmp_path/"table.csv", rows + missing)
    text = (tmp_path/"table.csv").read_text()
    assert "vendor_CBF,nan,nan,unconfirmed scanner units,8" in text
    with pytest.raises(ValueError, match="3D"):
        signal_rows("roi", valid, data[..., 0], "wrong")
    with pytest.raises(ValueError, match="binary"):
        signal_rows("roi", data, data, "wrong")


def test_asl_verified_att_has_separate_calibration_scope(tmp_path, monkeypatch):
    import hashlib

    engine = Path(importlib.import_module("fnit.head_fnit").__file__).parent/"engine"
    monkeypatch.syspath_prepend(str(engine/"src"))
    from bids_optional import _calibrated

    asl, m0 = tmp_path/"asl", tmp_path/"m0"
    asl.write_bytes(b"asl")
    m0.write_bytes(b"m0")
    record = dict(verified=True, source_sha256=hashlib.sha256(asl.read_bytes()).hexdigest(),
                  m0_sha256=hashlib.sha256(m0.read_bytes()).hexdigest(),
                  labeling="PCASL", blood_t1_s=1.7, background_suppression=False)
    with pytest.raises(ValueError, match="efficiency"):
        _calibrated(record, asl, m0, {})
    assert _calibrated(dict(record, scope="ATT"), asl, m0, {})["scope"] == "ATT"
    with pytest.raises(ValueError, match="背景抑制"):
        _calibrated(dict(record, scope="ATT"), asl, m0, {"BackgroundSuppression": True})
    m0.write_bytes(b"other")
    with pytest.raises(ValueError, match="摘要"):
        _calibrated(dict(record, scope="ATT"), asl, m0, {})
