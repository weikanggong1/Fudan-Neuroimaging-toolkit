"""Small unit checks for the original ASL reporting gates, independent of FSL."""
import csv
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import nibabel as nb
import numpy as np


REFERENCE = Path(__file__).resolve().parents[1] / "validation/FNIT_Head_orig/reference"


class TestOriginalASL(unittest.TestCase):
    def setUp(self):
        sys.path.insert(0, str(REFERENCE))
        self.addCleanup(sys.path.remove, str(REFERENCE))
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.asl = self.root / "asl"
        self.reg = self.root / "asl_reg"
        self.asl.mkdir()
        self.reg.mkdir()

    def test_only_bound_series_are_accepted(self):
        from asl import audit_input
        files = dict(mode="scanner", image=Path("delta.nii.gz"), m0=Path("m0.nii.gz"))
        self.assertIsNone(audit_input(self.root, self.root, files))
        audit = dict(mode="scanner", images_sha256={"delta.nii.gz": "verified"})
        with patch("fnit.head_asl.bind.verify_audit", return_value=audit):
            self.assertRaises(ValueError, audit_input, self.root, self.root, files)
            audit["images_sha256"]["m0.nii.gz"] = "verified"
            self.assertEqual(audit, audit_input(self.root, self.root, files))
            audit["mode"] = "paired"
            self.assertRaises(ValueError, audit_input, self.root, self.root, files)

    def test_missing_model_parameters_do_not_enable_calibration(self):
        from asl import parameters
        q = dict(n_volumes=4)
        meta = dict(M0Type="Separate", LabelingDuration=1.8, M0RepetitionTime=6.)
        parameters(meta, {}, dict(m0=self.asl / "m0.nii.gz"), q, True)
        for key in ("ArterialSpinLabelingType", "BackgroundSuppression", "M0RelativeGain",
                    "EffectiveLabelingEfficiency", "TissueT1", "BloodT1"):
            self.assertIn(key, q["missing"])
        self.assertRaises(ValueError, parameters, meta, {"LabelingDuration": 1.4},
                          dict(m0=self.asl / "m0.nii.gz"), q, True)

    def test_positive_extrapolated_m0_is_not_an_observation(self):
        from asl_idp import _m0_support
        ref = nb.Nifti1Image(np.full((3, 3, 3), 5, dtype=np.float32), np.eye(4))
        self.assertTrue(_m0_support(ref, ref, np.eye(4)).all())
        transform = np.eye(4)
        transform[2, 3] = .002
        acquired = _m0_support(ref, ref, transform)
        self.assertFalse(acquired[:, :, 0].any())
        self.assertTrue(acquired[:, :, 1:].all())

    def test_descriptive_values_stay_out_of_numbered_fields(self):
        import asl_idp
        from mni_asl import inputs, sha

        def volume(folder, stem, array):
            nb.save(nb.Nifti1Image(array.astype(np.float32), np.eye(4)), folder / (stem + ".nii.gz"))

        # Mock only ROI projection. Exercise the native grid, mask, table, audit and hash checks.
        ref = np.arange(1, 28, dtype=float).reshape(3, 3, 3)
        brain = np.ones_like(ref, dtype=bool)
        volume(self.asl, "reference", ref)
        volume(self.asl, "mask", brain)
        volume(self.asl, "deltam", np.stack((ref, 2*ref, 3*ref), axis=-1))
        volume(self.reg, "valid_brain", brain)
        for name in ("t1_to_asl", "asl_to_t1"):
            np.savetxt(self.reg / (name + ".mat"), np.eye(4))
        qc = dict(mode="pairs", pld_s=[.5, 1., 1.5], reference_type="M0", signal="control minus label",
                  quantitative=False, missing=["BackgroundSuppression"])
        (self.asl / "qc.json").write_text(json.dumps(qc))
        registration = inputs(self.root)
        registration.update(matrix_sha256=sha(self.reg / "asl_to_t1.mat"),
                            valid_mask_sha256=sha(self.reg / "valid_brain.nii.gz"))
        registration["pass"] = True
        (self.reg / "qc.json").write_text(json.dumps(registration))
        dest = self.root / "perf"
        dest.mkdir()
        volume(dest, "ATT", ref)
        volume(dest, "relative", ref)
        volume(dest, "reliable", ref <= 12)
        (dest / "fit_qc.json").write_text(json.dumps(dict(conditional=True, calibrated=False)))
        with patch.object(asl_idp, "_regions", return_value=({0: brain}, {1: "missing"})) as warp:
            raw = asl_idp.signal_regions(self.root, self.root, self.reg)
            report = asl_idp.signal_regions(self.root, self.root, dest, conditional=True)
            self.assertEqual(warp.call_count, 1)
        self.assertEqual(raw["finite"], 6)
        self.assertEqual(raw["masks_sha256"], report["masks_sha256"])
        self.assertFalse(report["used_for_IDP"])
        self.assertEqual(report["finite"], 8)
        with (dest / "asl_signal_regions.csv").open() as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual(len(rows), 25*8)
        self.assertEqual([float(r["Value"]) for r in rows[:8] if r["Measure"] == "deltaM_over_M0"],
                         [1., 2., 3.])
        self.assertEqual((rows[6]["Value"], rows[6]["Nvoxels"]), ("6.5", "12"))
        self.assertEqual(rows[-1]["Value"], "nan")
        with patch.object(asl_idp, "FIELDS", {"flow": ("cbf", 0), "delay": ("att", 0)}):
            fields = asl_idp.extract(self.root, self.root, ["flow", "delay"])
            self.assertEqual(len(fields), 2)
            self.assertTrue(all(np.isnan(value) for value, _ in fields.values()))
        (self.reg / "asl_signal_masks.npz").write_bytes(b"tampered")
        self.assertRaises(ValueError, asl_idp.signal_regions, self.root, self.root, dest, conditional=True)
        volume(self.reg, "valid_brain", ref > 10)
        self.assertRaises(ValueError, asl_idp.signal_regions, self.root, self.root, dest)


if __name__ == "__main__":
    unittest.main()
