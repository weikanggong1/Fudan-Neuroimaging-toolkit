"""Regression checks for FNIRT's optional cubic image interpolation."""
from __future__ import annotations

import os
from pathlib import Path
import unittest

import nibabel as nb
import numpy as np
from scipy.ndimage import map_coordinates, spline_filter
import torch

from fnit import FNIT_fnirt
from fnit.fnirt.cli import _effective_config, build_parser
from fnit.fnirt.registration import T1FNIRTConfig
from fnit.fnirt._image_spline import cubic_coefficients, sample_cubic
from fnit.fnirt.standalone import run_fnirt


class TestImageInterpolation(unittest.TestCase):
    def test_default_is_unchanged(self):
        self.assertIs(FNIT_fnirt, run_fnirt)
        for name in ("default", "gm", "t1", "tbss"):
            parser = build_parser()
            base = ["--in", "moving", "--ref", "fixed", "--config", name]
            default = _effective_config(parser.parse_args(base))
            linear = _effective_config(parser.parse_args(base + ["--interp=linear"]))
            spline = _effective_config(parser.parse_args(base + ["--interp=spline"]))
            self.assertEqual(default, linear)
            self.assertEqual(default.image_interpolation, "linear")
            self.assertEqual(spline.image_interpolation, "spline")
            if name == "t1":
                self.assertEqual(default, T1FNIRTConfig())

    def test_invalid_mode(self):
        with self.assertRaisesRegex(ValueError, "image_interpolation"):
            T1FNIRTConfig(image_interpolation="invalid")

    def sample_volume(self, device):
        name = os.environ.get("FNIT_TEST_T1")
        if not name:
            self.skipTest("set FNIT_TEST_T1 to a 3D T1 NIfTI path for real image tests")
        raw = np.asarray(nb.load(Path(name)).dataobj, dtype=np.float32)
        self.assertEqual(raw.ndim, 3)
        self.assertGreaterEqual(min(raw.shape), 32)
        source = torch.as_tensor(np.ascontiguousarray(raw), device=device)
        coeff = cubic_coefficients(source)
        axes = [np.arange(3, n - 4, 9, dtype=np.float32) for n in raw.shape]
        xyz = np.stack(np.meshgrid(*axes, indexing="ij"))
        xyz += np.array([0.125, 0.375, 0.625], dtype=np.float32)[:, None, None, None]
        grid = torch.as_tensor(xyz, device=device)
        values, valid, gradients = sample_cubic(coeff, grid, derivatives=True)
        plain, check, none = sample_cubic(coeff, grid, derivatives=False)
        self.assertTrue(valid.all())
        self.assertTrue(torch.equal(check, valid))
        self.assertIsNone(none)
        self.assertTrue(torch.equal(values, plain))

        independent = spline_filter(raw, order=3, output=np.float32, mode="mirror")

        def evaluate(points):
            return map_coordinates(independent, points, order=3, output=np.float64,
                                   mode="mirror", prefilter=False)

        x = xyz.astype(np.float64)
        steps = np.eye(3)[..., None, None, None] * 1e-4
        gradient = np.stack([(evaluate(x + d) - evaluate(x - d)) / 2e-4 for d in steps])
        # Both comparisons use one absolute tolerance relative to the image scale.
        tolerance = max(1.0, float(np.abs(raw).max())) * 2e-6
        np.testing.assert_allclose(values.cpu().numpy(), evaluate(x), rtol=0, atol=tolerance)
        np.testing.assert_allclose(gradients.cpu().numpy(), gradient, rtol=0, atol=tolerance)

        points = grid.reshape(3, -1)[:, :6].contiguous().clone()
        for axis in range(3):
            points[axis, 2 * axis] = -0.125
            points[axis, 2 * axis + 1] = raw.shape[axis] - 0.875
        values, valid, gradients = sample_cubic(coeff, points, derivatives=True)
        self.assertFalse(valid.any())
        self.assertFalse(values.any())
        self.assertFalse(gradients.any())

    def test_real_t1_cpu(self):
        self.sample_volume("cpu")

    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
    def test_real_t1_cuda(self):
        self.sample_volume("cuda:0")


if __name__ == "__main__":
    unittest.main()
