"""Boundary checks for a paired scanner image and its unit evidence."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import nibabel as nb
import numpy as np

from fnit.head_qsm.convert import annotate_uih_qsm, convert_uih_qsm
from fnit.head_qsm.units import digest, load_ppb, sidecar


class TestScannerUnits(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.image = self.root / "scanner.nii.gz"
        self.data = np.arange(-4, 4, dtype=np.int16).reshape(2, 2, 2)
        nb.save(nb.Nifti1Image(self.data, np.eye(4)), self.image)
        self.meta = sidecar(self.image)

    def test_ppm_and_nifti_scaling_applied_once(self):
        image = nb.Nifti1Image(self.data, np.eye(4))
        image.header.set_slope_inter(.5, .25)
        nb.save(image, self.image)
        self.meta.write_text(json.dumps(dict(Units="ppm")))
        values, report = load_ppb(self.image)
        np.testing.assert_array_equal(values, (self.data * .5 + .25) * 1000)
        self.assertFalse(report["SignInverted"])
        nb.save(nb.Nifti1Image(values, np.eye(4)), self.image)
        self.meta.write_text(json.dumps(report))
        np.testing.assert_array_equal(load_ppb(self.image)[0], values)

    def test_invalid_sidecar(self):
        with self.assertRaises(ValueError):
            load_ppb(self.image)
        for meta in [dict(Units="unknown"), dict(Units="ppb", units="ppm"),
                     dict(Units="ppb", ImageSHA256="invalid"), dict(Units="ppb", UnitsConfirmed=False),
                     dict(Units="ppb", UIHStorage={})]:
            self.meta.write_text(json.dumps(meta))
            with self.assertRaises(ValueError):
                load_ppb(self.image)

    @patch("fnit.head_qsm.convert._series", return_value=["slice"])
    @patch("fnit.head_qsm.convert._decode")
    def test_reject_rescaled_data_and_stale_metadata(self, decode, _series):
        decode.return_value = (-self.data, {"Units": "ppb"})
        with self.assertRaises(ValueError):
            annotate_uih_qsm(self.image, self.root)
        self.assertFalse(self.meta.exists())
        self.meta.write_text('{"Units":"ppm"}')
        decode.return_value = (self.data, {"Units": "ppb"})
        with self.assertRaisesRegex(ValueError, "Conflicting"):
            annotate_uih_qsm(self.image, self.root)
        self.assertEqual(json.loads(self.meta.read_text())["Units"], "ppm")

    @patch("fnit.head_qsm.convert._series", return_value=["slice"])
    @patch("fnit.head_qsm.convert._decode")
    def test_read_only_and_repeat(self, decode, _series):
        decode.return_value = (self.data, {"Units": "ppb"})
        signature = digest(self.image)
        annotate_uih_qsm(self.image, self.root, check_only=True)
        self.assertFalse(self.meta.exists())
        self.meta.write_text('{"EchoTime":0.02}')
        for _ in range(2):
            annotate_uih_qsm(self.image, self.root)
        info = json.loads(self.meta.read_text())
        self.assertEqual(info["EchoTime"], .02)
        self.assertEqual(info["ImageSHA256"], signature)
        np.testing.assert_array_equal(load_ppb(self.image)[0], self.data)

    def test_bad_destination(self):
        with self.assertRaises(ValueError):
            convert_uih_qsm(self.root, self.root, "invalid/name")
        with self.assertRaises(ValueError):
            convert_uih_qsm(self.root, self.root, "demo", supplemental=self.root / "extra")
