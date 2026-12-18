"""Regression tests for technical metadata, not quantitative ASL validation."""
import json
from pathlib import Path
import struct
import tempfile
import unittest

from pydicom.dataset import Dataset, FileMetaDataset
from pydicom.uid import ExplicitVRLittleEndian, MRImageStorage, generate_uid

from fnit.head_asl import audit_asl, audit_directory, bids_metadata, parse_asl_slice


def _integer(key, value):
    return struct.pack("<Q", len(key)) + key + struct.pack("<Q5sQQq", 5, b"int64", 1, 8, value)


def _scan(kinds, delays=(500, 1500)):
    """Build deliberately small two-slice volumes for format checks."""
    images = []
    study = generate_uid()
    for sequence, key in enumerate(kinds, start=1):
        uid = generate_uid()
        scalar = key != "RGB"
        key = key if scalar else "CBF"
        role = ["M0", "TAG", "CTRL", "SUB", "CBF"].index(key)
        for volume, delay in enumerate([None] if key == "M0" else delays):
            for index in range(2):
                pos = volume * 2 + index
                ds = Dataset()
                ds.StudyInstanceUID = study
                ds.SeriesInstanceUID = uid
                ds.SOPInstanceUID = generate_uid()
                ds.SOPClassUID = MRImageStorage
                ds.SeriesNumber, ds.InstanceNumber = sequence, pos + 1
                ds.ImageType = ["ORIGINAL", "PRIMARY", "M", key]
                ds.Manufacturer, ds.Modality, ds.SequenceName = "UIH", "MR", "asl"
                ds.MRAcquisitionType = "3D"
                ds.MagneticFieldStrength = 3
                ds.NumberOfAverages = 1
                ds.EchoTime, ds.RepetitionTime = 14, 5000
                ds.SamplesPerPixel = 1 if scalar else 3
                ds.PhotometricInterpretation = "MONOCHROME2" if scalar else "RGB"
                ds.Rows = ds.Columns = 2
                ds.ImagePositionPatient = [0, 0, index * 4]
                ds.ImageOrientationPatient = [1, 0, 0, 0, 1, 0]
                ds.PixelSpacing = [3, 3]
                ds.AcquisitionTime = f"0115{10 * volume + 5 * (key == 'TAG'):02d}"
                ds.add_new((0x0065, 0x0010), "LO", "Image Private Header")
                marker = "asl_" + key + ("" if delay is None else f"_PLD{delay}")
                ds.add_new((0x0065, 0x102D), "ST", marker)
                blob = (_integer(b"ASLType", role) + _integer(b"Slice.index", pos)
                        + _integer(b"SliceIndexInSlab", index))
                ds.add_new((0x0065, 0x1073), "OB", blob)
                if key in ("CTRL", "TAG"):
                    ds.InversionTime, ds.ASLPulseTrainDuration = delay, 1800
                    ds.add_new((0x0065, 0x1074), "FL", 1.8)
                    ds.add_new((0x0065, 0x1075), "FL", 0.67)
                images.append(ds)
    return images


class TestASLTags(unittest.TestCase):
    def test_order_and_units(self):
        records = _scan(["TAG", "M0", "CTRL", "SUB", "RGB"])
        audit = audit_asl(reversed(records))
        self.assertEqual(audit["mode"], "paired")
        self.assertEqual(audit["context"], ["control", "label"] * 2)
        self.assertEqual([v["block_start_s"] for v in audit["source_volumes"]], [0, 5, 10, 15])
        self.assertEqual(audit["m0"]["RepetitionTimePreparation"], 5)
        self.assertAlmostEqual(audit["m0"]["EchoTime"], 0.014)
        self.assertEqual(audit["series"]["rgb_cbf"]["uih_asl_type"], 4)
        meta = bids_metadata(audit)
        self.assertEqual(meta["PostLabelingDelay"], [0.5, 0.5, 1.5, 1.5])
        self.assertEqual(meta["TotalAcquiredPairs"], 2)
        self.assertEqual(meta["M0Type"], "Separate")
        self.assertEqual(meta["LabelingDuration"], 1.8)
        self.assertNotIn("ArterialSpinLabelingType", meta)
        self.assertNotIn("BackgroundSuppression", meta)
        self.assertNotIn("EffectiveLabelingEfficiency", meta)
        self.assertIn("M0RelativeGain", audit["calibration_missing"])
        self.assertNotIn(str(records[0].SOPInstanceUID), json.dumps(audit, allow_nan=False))
        self.assertNotIn(str(records[0].AcquisitionTime), json.dumps(audit))
        self.assertFalse(audit["calibrated"])

    def test_scanner_output_is_not_a_time_series(self):
        raw = _scan(["M0", "SUB", "CBF", "RGB"], [1800])
        audit = audit_asl(raw)
        self.assertEqual(audit["context"], ["deltam"])
        self.assertEqual(audit["mode"], "scanner")
        self.assertEqual(audit["asl"]["PostLabelingDelay"], 1.8)
        self.assertIn("LabelingDuration", audit["missing"])
        self.assertIn("TotalAcquiredPairs", audit["missing"])
        self.assertNotIn("TotalAcquiredPairs", audit["asl"])
        self.assertIn("cbf", audit["series"])
        self.assertIn("rgb_cbf", audit["series"])
        self.assertFalse(audit["cbf_units_confirmed"])
        self.assertFalse(audit["calibrated"])

    def test_repeated_stamp_within_one_role(self):
        images = _scan(["CTRL", "TAG"], [500, 500])
        for ds in images:
            ds.AcquisitionTime = "012000" if ds.ImageType[3] == "CTRL" else "012010"
        audit = audit_asl(reversed(images))
        self.assertEqual(audit["context"], ["control"] * 2 + ["label"] * 2)
        self.assertEqual([v["source_volume_1based"] for v in audit["source_volumes"]], [1, 2, 1, 2])
        self.assertIn("M0Type", audit["missing"])
        images[0].AcquisitionTime = images[1].AcquisitionTime = "012010"
        self.assertRaises(ValueError, audit_asl, images)

    def test_inconsistent_marks(self):
        for key, value in (("ImageType", ["ORIGINAL", "PRIMARY", "M", "TAG"]),
                           ("InversionTime", 1000), ("ASLPulseTrainDuration", 1200),
                           ("RescaleSlope", 2)):
            with self.subTest(key=key):
                image = _scan(["CTRL"])[0]
                setattr(image, key, value)
                self.assertRaises(ValueError, parse_asl_slice, image)
        for key, value in ((0x0010, "Unknown"), (0x102D, "asl_Tag_PLD500"),
                           (0x1073, _integer(b"ASLType", 1)), (0x1073, b"broken")):
            image = _scan(["CTRL"])[0]
            image[0x0065, key].value = value
            self.assertRaises(ValueError, parse_asl_slice, image)

    def test_incomplete_or_mixed(self):
        scans = _scan(["CTRL", "TAG"])
        self.assertRaises(ValueError, audit_asl, scans[1:])
        self.assertRaises(ValueError, audit_asl, scans[:-1])
        self.assertRaises(ValueError, audit_asl, scans + [scans[0]])
        self.assertRaises(ValueError, audit_asl, scans + _scan(["M0"]))
        self.assertRaises(ValueError, audit_asl, _scan(["TAG"]))

    def test_mixed_directory(self):
        scan = _scan(["M0", "SUB"], [1800])
        other = Dataset()
        other.Manufacturer = "UIH"
        other.SequenceName = "gre"
        other.SOPInstanceUID = generate_uid()
        self.assertEqual(audit_asl([other])["mode"], "missing")
        with tempfile.TemporaryDirectory() as path:
            for i, ds in enumerate([other] + scan):
                ds.file_meta = FileMetaDataset()
                ds.file_meta.TransferSyntaxUID = ExplicitVRLittleEndian
                ds.file_meta.MediaStorageSOPClassUID = MRImageStorage
                ds.file_meta.MediaStorageSOPInstanceUID = ds.SOPInstanceUID
                ds.preamble = bytes(128)
                ds.is_little_endian = True
                ds.is_implicit_VR = False
                ds.save_as(Path(path) / str(i))
            audit = audit_directory(path, workers=2)
            self.assertEqual(audit["mode"], "scanner")
            self.assertEqual(set(audit["series"]), {"m0scan", "deltam"})


if __name__ == "__main__":
    unittest.main()
