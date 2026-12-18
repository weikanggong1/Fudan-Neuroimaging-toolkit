"""Check visit binding, rejected substitutions and read-only behavior."""
import json
from pathlib import Path
import tempfile
import unittest

import nibabel as nb
import numpy as np

from fnit.head_asl.bind import bind_asl, verify_audit
from fnit.head_asl.visit import annotate_visit


class TestBinding(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.extra = Path(work.name) / "supplemental/sub-A/ses-X"
        self.scanner = self.extra / "scanner"
        self.scanner.mkdir(parents=True)
        self.image("ASLM0", 1)
        self.image("ASLsubtraction", 2)
        self.image("ASLcbf", 3)
        series = {k: dict(series_number=i, slices=2, volumes=1) for i, k in
                  enumerate(("m0scan", "deltam", "cbf"), 1)}
        self.meta = dict(mode="scanner", series=series, asl={"PostLabelingDelay": 1.8},
                         m0={"EchoTime": .014}, calibrated=False)

    def image(self, suffix, series):
        data = np.ones((2, 3, 2), dtype=np.int16) * series
        name = "sub-A_ses-X_" + suffix
        nb.save(nb.Nifti1Image(data, np.eye(4)), self.scanner / (name + ".nii.gz"))
        side = self.scanner / (name + ".json")
        side.write_text(json.dumps({"SeriesNumber": series}))

    def test_bound_audit(self):
        self.assertIsNone(verify_audit(self.extra))
        check = bind_asl(self.meta, self.extra, check_only=True)
        self.assertIsNone(verify_audit(self.extra))
        self.assertEqual(len(check["images_sha256"]), 3)
        self.assertEqual(bind_asl(self.meta, self.extra), check)
        self.assertEqual(verify_audit(self.extra), check)
        self.assertEqual(bind_asl(self.meta, self.extra), check)
        self.assertFalse(check["calibrated"])
        self.assertNotIn("Units", json.loads(next(self.scanner.glob("*cbf.json")).read_text()))
        next(self.scanner.glob("*cbf.nii.gz")).write_bytes(b"not a NIfTI")
        with self.assertRaises((ValueError, nb.filebasedimages.ImageFileError)):
            verify_audit(self.extra)

    def test_ambiguous_input(self):
        self.image("dup_ASLsubtraction", 2)
        with self.assertRaises(ValueError):
            bind_asl(self.meta, self.extra)
        self.assertIsNone(verify_audit(self.extra))

    def test_mismatched_pld(self):
        bind_asl(self.meta, self.extra)
        self.meta["asl"]["PostLabelingDelay"] = .8
        with self.assertRaisesRegex(ValueError, "conflict"):
            bind_asl(self.meta, self.extra)

    def test_missing_source(self):
        with self.assertRaises(ValueError):
            bind_asl({"mode": "missing"}, self.extra)
        with self.assertRaises(ValueError):
            annotate_visit([], self.extra, "not/a/label")
        with self.assertRaises(ValueError):
            annotate_visit([], self.extra, "A", workers=0)
