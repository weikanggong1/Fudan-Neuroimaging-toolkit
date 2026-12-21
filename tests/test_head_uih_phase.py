"""UIH phase scaling, source geometry and replay safety."""
import json

import nibabel as nb
import numpy as np
import pydicom
import pytest

from fnit.head_fnit.dicom import organize
from fnit.head_fnit.uih import merge_uih_sidecars
from fnit.head_qsm.units import digest


SCALE = np.float32(np.pi / 1800)
CODES = np.array([[[-1800, 1800], [-850, 50]], [[100, -1220], [0, 342]]], dtype=np.int16)


def _inputs(folder, kind="P", mode="stored", scale=SCALE, units=None, protocol="qsm_example"):
    raw, converted = folder / "dicom", folder / "nii"
    raw.mkdir()
    converted.mkdir()
    description = protocol + "_" + kind
    for i in range(CODES.shape[-1]):
        ds = pydicom.Dataset()
        ds.file_meta = pydicom.dataset.FileMetaDataset()
        ds.file_meta.TransferSyntaxUID = pydicom.uid.ExplicitVRLittleEndian
        ds.SOPClassUID = pydicom.uid.MRImageStorage
        ds.SOPInstanceUID = f"1.2.3.4.{i+1}"
        ds.SeriesInstanceUID = "1.2.3.4"
        ds.StudyInstanceUID = "1.2.3"
        ds.Modality, ds.Manufacturer = "MR", "UIH"
        ds.SeriesNumber, ds.InstanceNumber = 7, i+1
        ds.ProtocolName, ds.SeriesDescription = protocol, description
        ds.ImageType = ["ORIGINAL", "PRIMARY", kind]
        ds.EchoTime = 4.2
        ds.ImagePositionPatient = [0, 0, i]
        ds.ImageOrientationPatient = [-1, 0, 0, 0, -1, 0]
        ds.PixelSpacing = [1, 1]
        ds.Rows, ds.Columns = 2, 2
        ds.BitsAllocated = ds.BitsStored = 16
        ds.HighBit, ds.PixelRepresentation = 15, 1
        ds.SamplesPerPixel, ds.PhotometricInterpretation = 1, "MONOCHROME2"
        ds.PixelData = CODES[:, :, i].T.astype("<i2").tobytes()
        ds.add_new(0x00650010, "LO", "Image Private Header")
        if scale is not None:
            ds.add_new(0x00651053, "FL", [float(scale), 0., 4.])
        ds.save_as(raw / f"{i}.dcm", enforce_file_format=True)
    image = nb.Nifti1Image(CODES * SCALE if mode == "float" else CODES, np.eye(4))
    if mode == "proxy":
        image.header.set_slope_inter(float(SCALE), 0.)
    nb.save(image, converted / "phase.nii.gz")
    meta = dict(Manufacturer="UIH", SeriesNumber=7, ProtocolName=protocol, EchoTime=.0042,
                SeriesDescription=description, ImageType=["ORIGINAL", "PRIMARY", kind, "PHASE"])
    if units:
        meta["Units"] = units
    (converted / "phase.json").write_text(json.dumps(meta))
    return raw, converted


@pytest.mark.parametrize("kind", ["P", "LOCALP", "DELTAP"])
def test_phase_stored_convert_and_replay(tmp_path, kind):
    raw, converted = _inputs(tmp_path, kind, units="arbitrary")
    checksum = digest(converted / "phase.nii.gz")
    first = merge_uih_sidecars(raw, converted, output_dir=tmp_path / "first", flat=True)
    staged = tmp_path / "first/converted"
    image = staged / "phase.nii.gz"
    assert digest(converted / "phase.nii.gz") == checksum
    record, = first["records"]
    assert record["status"] == "verified" and record["convert_on_write"]
    assert record["voxels_checked"] == CODES.size
    np.testing.assert_array_equal(nb.load(image).get_fdata(dtype=np.float32), CODES * SCALE)
    info = json.loads((staged / "phase.json").read_text())
    assert info["Units"] == "rad" and info["UIHPhase"]["Type"] == kind
    assert info["ImageSHA256"] == digest(image)
    second = merge_uih_sidecars(raw, staged, output_dir=tmp_path / "second", flat=True)
    assert second["records"][0]["convert_on_write"] is False
    assert digest(tmp_path / "second/converted/phase.nii.gz") == digest(image)
    nb.save(nb.Nifti1Image(abs(CODES), np.eye(4)), staged / "mag.nii.gz")
    (staged / "mag.json").write_text(json.dumps(dict(
        Manufacturer="UIH", ProtocolName="qsm_example", SeriesDescription="qsm_example_M",
        EchoTime=.0042)))
    organize(staged, tmp_path / "visit", "sub-01", "ses-01")
    mask = {"P": "part-phase_MEGRE", "LOCALP": "LocalPhaseEcho1", "DELTAP": "DeltaP"}[kind]
    out = next((tmp_path / "visit").rglob(f"*_{mask}.nii.gz"))
    sidecar = json.loads(out.with_suffix("").with_suffix(".json").read_text())
    assert sidecar["Units"] == "rad" and sidecar["ImageSHA256"] == digest(out)
    np.testing.assert_array_equal(nb.load(out).get_fdata(dtype=np.float32), CODES * SCALE)


@pytest.mark.parametrize("mode", ["proxy", "float"])
def test_already_in_radians(tmp_path, mode):
    raw, converted = _inputs(tmp_path, mode=mode, units="rad")
    result = merge_uih_sidecars(raw, converted, flat=True, output_dir=tmp_path / "out")
    record, = result["records"]
    assert record["status"] == "verified" and not record["convert_on_write"]
    assert digest(tmp_path / "out/converted/phase.nii.gz") == digest(converted / "phase.nii.gz")


@pytest.mark.parametrize("scale", [None, .001])
def test_phase_private_scale_required(tmp_path, scale):
    raw, converted = _inputs(tmp_path, scale=scale)
    report = merge_uih_sidecars(raw, converted, flat=True, output_dir=tmp_path / "out")
    assert report["records"][0]["status"] == "pending"
    assert "Units" not in json.loads((tmp_path / "out/converted/phase.json").read_text())
    assert digest(tmp_path / "out/converted/phase.nii.gz") == digest(converted / "phase.nii.gz")


@pytest.mark.parametrize("unit", ["rad", "ppb"])
def test_conflicting_phase_unit(tmp_path, unit):
    raw, converted = _inputs(tmp_path, units=unit)
    with pytest.raises(ValueError, match="units"):
        merge_uih_sidecars(raw, converted, flat=True, output_dir=tmp_path / "out")
    assert not (tmp_path / "out").exists()


def test_do_not_scale_fieldmap(tmp_path):
    raw, converted = _inputs(tmp_path, protocol="b0_fieldmap")
    result = merge_uih_sidecars(raw, converted, flat=True, output_dir=tmp_path / "out")
    assert result["records"] == []
    assert digest(tmp_path / "out/converted/phase.nii.gz") == digest(converted / "phase.nii.gz")


def test_phase_pixel_mismatch(tmp_path):
    raw, converted = _inputs(tmp_path)
    nb.save(nb.Nifti1Image(CODES + 1, np.eye(4)), converted / "phase.nii.gz")
    with pytest.raises(ValueError, match="voxels"):
        merge_uih_sidecars(raw, converted, flat=True)
