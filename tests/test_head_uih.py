"""Contract and failure-path tests. Real EPI/ASL/QSM audits are in UIH.md."""
import json
from types import SimpleNamespace

import nibabel as nb
import numpy as np
import pytest

from fnit.head_fnit import uih


def test_clock_rollover_and_precision():
    seconds = [uih._seconds(x) for x in ["000000.125", "235959.875", "000000.125"]]
    np.testing.assert_allclose(uih._relative(seconds), [.25, 0., .25])
    with pytest.raises(uih._Pending):
        uih._seconds("267302.05")


def test_unique_series_by_uid_and_instance():
    rows = [(1, "a", "1", "QSM", "slice1"), (2, "a", "2", "QSM", "slice2")]
    assert uih._series(rows)[2] == ["slice1", "slice2"]
    for row in [(1, "a", "2", "QSM", "bad"), (2, "b", "2", "QSM", "bad"),
                (2, "a", "1", "QSM", "bad"), (2, "a", "2", "ASL", "bad")]:
        with pytest.raises(uih._Pending):
            uih._series([rows[0], row])


def test_private_creator_and_pe_polarity():
    ds = uih.pydicom.Dataset()
    ds.add_new(0x00190010, "LO", "EPI Private Header")
    ds.add_new(0x00191028, "FD", 40.)
    ds.add_new(0x00651058, "LO", "0")
    ds.InPlanePhaseEncodingDirection = "COL"
    ds.AcquisitionMatrix = [128, 0, 0, 100]
    ds.EffectiveEchoTime = .25
    image = SimpleNamespace(shape=(128, 120, 36))
    out = uih._readout(ds, image, (1, -1))
    assert out["PhaseEncodingDirection"] == "j-"
    assert out["TotalReadoutTime"] == pytest.approx(.00025 * 119)
    ds[0x00651058].value = "1"
    assert uih._readout(ds, image, (1, -1))["PhaseEncodingDirection"] == "j"
    ds.EffectiveEchoTime = 2.
    with pytest.raises(uih._Pending):
        uih._readout(ds, image, (1, -1))
    ds.EffectiveEchoTime = .25
    ds[0x00190010].value = "Unknown"
    with pytest.raises(uih._Pending):
        uih._readout(ds, image, (1, -1))


def test_reject_duplicate_slices_and_flipped_grid():
    image = nb.Nifti1Image(np.ones((8, 7, 2), np.uint8), np.eye(4))
    ds = SimpleNamespace(PixelSpacing=[1, 1], ImageOrientationPatient=[-1, 0, 0, 0, 1, 0])
    positions = [[0, -6, 1], [0, -6, 0]]
    signs, k = uih._layout(ds, image, positions)
    assert signs == (1, -1) and k.tolist() == [1, 0]
    with pytest.raises(uih._Pending):
        uih._layout(ds, image, [positions[0], positions[0]])


def test_no_silent_overwrite_or_task_inference():
    meta = dict(Units="ppm", TaskName="rest", SliceTiming=[0, .9])
    new = uih._merge(meta, {"SliceTiming": [0, .902]}, {})
    assert new == meta
    for field in (dict(Units="ppb"), dict(SliceTiming=[0, 1.2]), dict(SliceTiming=[0, .9, 1])):
        with pytest.raises(ValueError):
            uih._merge(meta, field, {})
    assert meta["Units"] == "ppm" and meta["TaskName"] == "rest"


def test_flat_staging_redacts_and_preserves_source(tmp_path):
    raw, source, dest = (tmp_path / name for name in ("empty", "input", "output"))
    raw.mkdir()
    source.mkdir()
    sidecar = source / "x.json"
    obj = dict(Manufacturer="Other", SeriesInstanceUID="example",
               DeviceSerialNumber="serial", AcquisitionTime="example", EchoTime=.01)
    sidecar.write_text(json.dumps(obj))
    (source / "x.nii").write_bytes(b"")
    report = uih.merge_uih_sidecars(raw, source, flat=True, output_dir=dest)
    assert not report["records"] and report["sidecars"] == 1
    assert json.loads(sidecar.read_text()) == obj
    assert json.loads((dest / "converted/x.json").read_text()) == dict(Manufacturer="Other", EchoTime=.01)
    with pytest.raises(FileExistsError):
        uih.merge_uih_sidecars(raw, source, flat=True, output_dir=dest)
    with pytest.raises(ValueError):
        uih.merge_uih_sidecars(raw, source, flat=True, output_dir=source / "output")
    with pytest.raises(ValueError):
        uih.merge_uih_sidecars(raw, source, subject="../../wrong")

def test_reject_ambiguous_study(tmp_path, monkeypatch):
    for name in ("one", "two"):
        (tmp_path / name).touch()
    monkeypatch.setattr(uih, "_header",
                        lambda path: (path.name, 1, "series", "sop", 1, "EPI", path))
    with pytest.raises(ValueError, match="one UIH MR study"):
        uih._index(tmp_path, 1)


def test_missing_asl_control_is_pending():
    image = SimpleNamespace(name="example_asl.nii.gz")
    with pytest.raises(uih._Pending, match="control/label"):
        uih._perfusion({}, None, None, image, {}, {}, {})


def test_asl_tie_between_roles_is_pending(monkeypatch):
    grouped = {1: [(1, "u1", "s1", "ASL", "control")], 2: [(1, "u2", "s2", "ASL", "label")]}
    ni = SimpleNamespace(shape=(1, 1, 1, 1), affine=np.eye(4))
    monkeypatch.setattr(uih, "_asl", lambda files, ni: [(100, files[0], 1, 1.8, 6, None)])
    with pytest.raises(uih._Pending, match="Tied ASL"):
        uih._perfusion(grouped, 1, ni, None, {}, {}, {})

def test_unverified_sbref_readout_is_quarantined_in_staging_only():
    meta = dict(Manufacturer="UIH", SeriesNumber=1, ScanningSequence="EP",
                SequenceName="epi_bold", TotalReadoutTime=384.635, RepetitionTime=1.2)
    records = []
    image = SimpleNamespace(name="s1.nii.gz")
    out = uih._patch({}, image, meta, records, True, {})
    assert "TotalReadoutTime" not in out and out["RepetitionTime"] == 1.2
    assert records[0]["status"] == "pending" and records[0]["withheld"] == ["TotalReadoutTime"]
    assert uih._patch({}, image, meta, [], False, {}) == meta


def test_unverified_asl_pending_withholds_suspect_pld():
    records = []
    meta = dict(Manufacturer="UIH", SeriesNumber=13, ImageType=["ORIGINAL", "CTRL"],
                PostLabelingDelay=1.8)
    out = uih._patch({}, SimpleNamespace(name="s13.nii.gz"), meta, records, True, {})
    assert records[0]["status"] == "pending" and "PostLabelingDelay" not in out

