"""CPU checks of the BEDPOSTX scoring rules. Run python -m unittest test_score."""
import json
from pathlib import Path
import tempfile
import unittest

import nibabel as nib
import numpy as np

from score import compare, score


class Assignment(unittest.TestCase):
    def test_axial_sign_swap_and_missing(self):
        a = np.broadcast_to(np.eye(3)[:2], (4, 2, 3)).copy()
        b = -a.copy()
        b[0] = b[0, ::-1]
        b[3] = b[3, 0]
        result = compare((dict(f1=np.full(4, .5), f2=np.array([.2, .08, .01, .1])), a),
                         (dict(f1=np.full(4, .5), f2=np.array([.2, .2, .01, .1])), b))
        second = result["axes"]["f2"]
        self.assertEqual([second[t]["n"] for t in ("all", "0.05", "0.1", "0.2")], [4, 3, 2, 1])
        self.assertEqual(second["0.1"]["right_only"], 1)
        self.assertEqual(second["0.1"]["neither"], 1)
        self.assertIsNone(result["maps"]["f1"]["r"])
        m = result["matching"]["top2"]["0.1"]
        self.assertEqual(m["pairs"], 6)
        self.assertEqual(m["right_unmatched"], 1)
        self.assertEqual(m["unequal_count_voxels"], 1)
        self.assertEqual(m["complete_voxels"], 2)
        self.assertEqual(m["ambiguous_voxels"], 1)
        self.assertEqual(m["swapped_voxels"], 1)
        self.assertEqual(m["same"]["n"], m["matched"]["n"])
        self.assertEqual(m["matched"]["mean_deg"], 22.5)
        self.assertEqual(m["same"]["mean_deg"], 67.5)

    def test_three_directions_partial_support(self):
        a = np.broadcast_to(np.eye(3), (2, 3, 3))
        b = a[:, [1, 2, 0]]
        left = dict(f1=np.full(2, .18), f2=np.full(2, .15), f3=np.array([.13, .04]))
        right = dict(f1=left["f1"], f2=left["f3"], f3=left["f2"])
        m = compare((left, a), (right, b))["matching"]["all"]
        self.assertEqual(m["0.1"]["support_mismatch_voxels"], 1)
        self.assertEqual(m["0.1"]["unequal_count_voxels"], 0)
        self.assertEqual(m["0.1"]["swapped_voxels"], 1)
        self.assertEqual(m["0.1"]["all_assigned"]["n"], 5)
        self.assertEqual(m["0.1"]["all_assigned"]["max_deg"], 0)
        self.assertEqual(m["0.2"]["pairs"], 0)
        self.assertIsNone(m["0.2"]["matched"]["median_deg"])


class ScoreFiles(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        root = Path(scratch.name)
        self.mask = root/"mask.nii"
        self.x, self.y, self.repeat = (root / name for name in ("fnit", "fsl", "repeat"))
        self.shape = (2, 1, 5)
        self.ones = np.ones(self.shape, dtype=np.float32)
        self.ones[0, 0, 2] = 0
        self.save(self.mask, self.ones)
        for folder in (self.x, self.y, self.repeat):
            folder.mkdir()
            ext = ".nii.gz" if folder == self.x else ".nii"
            for key, value in dict(d=.001, S0=1, d_std=.0002, f1=.4, f2=.2).items():
                self.save(folder/f"mean_{key}samples{ext}", self.ones*value)
            self.save(folder/f"dyads1{ext}", self.ones[..., None]*[0, 0, -1])
            self.save(folder/f"dyads2{ext}", self.ones[..., None]*[1, 0, 0])

    @staticmethod
    def save(path, data, affine=np.eye(4)):
        nib.save(nib.Nifti1Image(data.astype(np.float32), affine), path)

    def test_scores_and_sample_fallback(self):
        (self.y/"dyads1.nii").unlink()
        for stem in ("th", "ph"):
            self.save(self.y/f"{stem}1samples.nii", np.zeros(self.shape+(3,)))
        self.save(self.x/"mean_S0samples.nii.gz", self.ones+1)
        result = score(self.x, self.y, self.mask, self.repeat)
        json.dumps(result, allow_nan=False)
        self.assertEqual(result["nvoxels"], 9)
        self.assertEqual(result["model"], 2)
        self.assertEqual(result["fnit_vs_fsl"]["maps"]["S0"]["bias"], 1)
        self.assertEqual(result["fnit_vs_fsl"]["axes"]["f1"]["0.1"]["max_deg"], 0)
        self.assertEqual(result["repeat_vs_fsl"]["maps"]["total_f"]["rmse"], 0)

    def test_refuse_invalid_maps(self):
        with self.assertRaisesRegex(ValueError, "reused output"):
            score(self.x, self.y, self.mask, self.y)
        p = self.y/"mean_f1samples.nii"
        for value, reason in ((np.nan, "invalid values"), (1., "invalid diffusion")):
            self.save(p, self.ones*value)
            with self.assertRaisesRegex(ValueError, reason):
                score(self.x, self.y, self.mask)
        self.save(p, self.ones*.4, np.diag([1, 2, 1, 1]))
        with self.assertRaisesRegex(ValueError, "grid mismatch"):
            score(self.x, self.y, self.mask)

    def test_single_shell_metadata(self):
        (self.y/"mean_d_stdsamples.nii").unlink()
        (self.x/"mean_d_stdsamples.nii.gz").unlink()
        record = self.x/"run.json"
        for k in (2, 3):
            record.write_text(json.dumps(dict(config=dict(nfibres=k, model=1), nvoxels=9)))
            if k == 2:
                result = score(self.x, self.y, self.mask)
                self.assertEqual(result["model"], 1)
                self.assertNotIn("repeat_vs_fsl", result)
            else:
                with self.assertRaisesRegex(ValueError, "fibre count mismatch"):
                    score(self.x, self.y, self.mask)

    def test_native_fraction_sensitivity(self):
        fraction = self.ones*.4
        fraction[0,0,0] = 1.2
        self.save(self.y/"mean_f1samples.nii", fraction)
        result = score(self.x, self.y, self.mask, audit_native=True)["fnit_vs_fsl"]
        self.assertEqual(result["valid_fraction_n"], 8)
        self.assertEqual(result["maps"]["f1"]["n"], 9)
        self.assertGreater(result["maps"]["f1"]["mae"], 0)
        self.assertEqual(result["valid_fraction_maps"]["f1"]["mae"], 0)
        self.save(self.x/"mean_f1samples.nii.gz", fraction)
        with self.assertRaisesRegex(ValueError, "invalid diffusion"):
            score(self.x, self.y, self.mask, audit_native=True)

    def test_degenerate_axes(self):
        self.save(self.y/"dyads2.nii", self.ones[..., None]*[1e-10, 0, 0])
        with self.assertRaisesRegex(ValueError, "zero-length"):
            score(self.x, self.y, self.mask)
        self.save(self.y/"mean_f2samples.nii", self.ones*.01)
        axes = score(self.x, self.y, self.mask)["fnit_vs_fsl"]["axes"]["f2"]
        self.assertEqual(axes["all"]["n"], 0)
        self.assertEqual(axes["0.05"]["left_only"], 9)
