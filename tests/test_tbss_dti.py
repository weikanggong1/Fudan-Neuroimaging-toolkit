"""Contract tests. Registration accuracy is evaluated separately on real data."""
from pathlib import Path
import os
from contextlib import redirect_stderr
from io import StringIO

import nibabel as nib
import numpy as np
import unittest
import torch

from fnit.dmri_pipeline.tbss import TBSSConfig, TorchTBSS, _tensor_inputs, preprocess_fa
from fnit.dmri_pipeline.tbss_dti import MAPS, main


class TestSixMapTBSS(unittest.TestCase):
    def test_default_requires_noddi(self):
        self.assertFalse(TBSSConfig().tensor_only)
        with self.assertRaisesRegex(ValueError, "missing diffusion map: ICVF"):
            TorchTBSS(device="cpu")({name: None for name in MAPS}, None, None)


    def test_tensor_mode_rejects_partial_or_mixed_maps(self):
        engine = TorchTBSS(device="cpu", config=TBSSConfig(tensor_only=True))
        with self.assertRaisesRegex(ValueError, "missing diffusion map"):
            engine({"FA": None}, None, None)
        maps = {name: None for name in MAPS}
        maps["ICVF"] = None
        with self.assertRaisesRegex(ValueError, "expects exactly"):
            engine(maps, None, None)


    def test_native_grid_guard(self):
        values = np.ones((3, 4, 5), np.float32)
        fa = nib.Nifti1Image(values, np.eye(4))
        with self.assertRaisesRegex(ValueError, "native grid"):
            _tensor_inputs({"FA": fa, "MD": nib.Nifti1Image(values, np.diag([2., 1., 1., 1.]))})
        with self.assertRaisesRegex(ValueError, "3D"):
            _tensor_inputs({"FA": nib.Nifti1Image(np.stack((values, values), axis=3), np.eye(4))})


    def test_literal_roi(self):
        # Unit-level boundary check only. Real images are used for benchmarking.
        source = nib.Nifti1Image(np.ones((6, 7, 8), np.float32), np.eye(4))
        ox, _ = preprocess_fa(source, oxford_roi=True)
        old, _ = preprocess_fa(source)
        self.assertEqual(np.count_nonzero(ox.dataobj), 5 * 6 * 7)
        self.assertEqual(np.count_nonzero(old.dataobj), 4 * 5 * 6)
        self.assertEqual(ox.dataobj[-1, -1, -1], 1)
        self.assertEqual(ox.dataobj[0, 1, 1], 0)

    def test_cli_requires_all_six_maps(self):
        with self.assertRaises(SystemExit) as reason, redirect_stderr(StringIO()):
            main(["--fa", "example.nii.gz"])
        self.assertEqual(reason.exception.code, 2)


    def test_real_fa_masks(self):
        path = os.environ.get("FNIT_TEST_DTI_FA")
        if not path or not torch.cuda.is_available():
            self.skipTest("requires a real native FA image and CUDA")
        original = preprocess_fa(Path(path), oxford_roi=True)
        gpu = preprocess_fa(Path(path), cuda_masks_device="cuda:0", oxford_roi=True)
        for before, after in zip(original, gpu):
            np.testing.assert_array_equal(np.asarray(before.dataobj), np.asarray(after.dataobj))
            np.testing.assert_array_equal(before.affine, after.affine)


if __name__ == "__main__":
    unittest.main()

