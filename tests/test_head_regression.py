"""Regression and cache invariants. Real-visit measurements are in the HEAD guide."""
import hashlib
import json
import unittest
import tempfile
from pathlib import Path

import numpy as np

from fnit.head_regress import COLUMNS, apply_design, regress, save_design


class TestProjection(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(611)
        self.data = (rng.standard_normal((3, 4, 5, 64)) * 20 + 1000).astype("f4")
        self.motion = rng.normal(size=(64, 6))
        self.brain = np.ones(self.data.shape[:3], dtype=bool)
        self.brain[-1, -1, -1] = False
        self.wm = np.zeros_like(self.brain, dtype="f4")
        self.csf = self.wm.copy()
        self.wm[0] = .92
        self.csf[1] = .98

    def run_model(self):
        return regress(self.data, self.brain, self.wm, self.csf, self.motion)

    def test_model_and_independent_solution(self):
        clean, x, info = self.run_model()
        self.assertEqual(x.shape, (64, 14))
        self.assertEqual(info["nuisance_rank"], 14)
        self.assertEqual(info["residual_dof"], 49)
        self.assertEqual(info["wm_voxels"], 20)
        self.assertEqual(info["csf_voxels"], 20)
        np.testing.assert_array_equal(x[:, 2:8], self.motion)
        np.testing.assert_array_equal(x[0, 8:], 0)
        np.testing.assert_array_equal(x[1:, 8:], np.diff(self.motion, axis=0))
        np.testing.assert_allclose(x[:, 0], self.data[0].astype(float).mean((0, 1)))
        np.testing.assert_allclose(x[:, 1], self.data[1].astype(float).mean((0, 1)))
        y = self.data[self.brain].astype(float).T
        design = np.column_stack((np.ones(len(y)), x))
        truth = y - design @ np.linalg.lstsq(design, y, rcond=None)[0] + y.mean(0)
        np.testing.assert_allclose(clean[self.brain].T, truth, atol=7e-5, rtol=0)
        np.testing.assert_array_equal(clean[~self.brain], 0)
        np.testing.assert_allclose(clean[self.brain].astype(float).mean(1), y.mean(0), atol=1e-5, rtol=0)
        with tempfile.TemporaryDirectory() as folder:
            save_design(folder, x, info)
            p = Path(folder) / "nuisance.tsv"
            saved = json.loads(p.with_suffix(".json").read_text())
            self.assertEqual(saved["design_sha256"], hashlib.sha256(p.read_bytes()).hexdigest())
            self.assertEqual(p.read_text().splitlines()[0].split("\t"), list(COLUMNS))
            np.testing.assert_array_equal(np.loadtxt(p, skiprows=1), x)

    def test_tensor_agreement_and_projection(self):
        import torch
        clean, design, _ = self.run_model()
        for device in ["cpu"] + (["cuda"] if torch.cuda.is_available() else []):
            data, brain, wm, csf, motion = [
                torch.as_tensor(a, device=device) for a in
                [self.data, self.brain, self.wm, self.csf, self.motion]]
            other, x, _ = regress(data[brain], None, wm[brain], csf[brain], motion)
            np.testing.assert_allclose(x, design, rtol=1e-11, atol=1e-11)
            np.testing.assert_allclose(clean[self.brain], other.cpu().numpy(), atol=7e-5, rtol=0)
        projected = apply_design(self.data[self.brain], None, design)
        np.testing.assert_array_equal(projected, clean[self.brain])

    def test_rank_deficiency(self):
        self.motion[:, 2:] = 0
        self.motion[:, 1] = self.motion[:, 0]
        result, design, report = self.run_model()
        self.assertEqual(report["nuisance_rank"], 4)
        self.assertEqual(design.shape[1], 14)
        self.assertTrue(np.isfinite(result).all())

    def test_reject_missing_or_invalid_inputs(self):
        for attr, replacement in [
            ("motion", self.motion[:-1]), ("motion", self.motion[:, :5]),
            ("motion", self.motion * np.nan), ("brain", self.brain & False),
            ("wm", self.wm * 0), ("csf", self.csf * 2), ("csf", self.csf[:-1]),
            ("wm", self.csf), ("data", self.data * np.nan),
        ]:
            original = getattr(self, attr)
            setattr(self, attr, replacement)
            with self.subTest(attr=attr), self.assertRaises(ValueError):
                self.run_model()
            setattr(self, attr, original)
