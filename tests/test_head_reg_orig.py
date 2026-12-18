"""Reference HEAD regression contract, independent of the external binaries."""
import importlib.util
from pathlib import Path
import tempfile
import unittest

import nibabel as nb
import numpy as np


REFERENCE = Path(__file__).resolve().parents[1] / "validation/FNIT_Head_orig/reference"
spec = importlib.util.spec_from_file_location("bold_regression", REFERENCE / "bold_regression.py")
reg = importlib.util.module_from_spec(spec)
spec.loader.exec_module(reg)


class ReferenceRegression(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.folder = Path(scratch.name)
        rng = np.random.default_rng(152)
        self.motion = rng.normal(size=(42, 6))
        np.savetxt(self.folder / "motion.par", self.motion)
        np.savetxt(self.folder / "t12func.mat", np.eye(4))
        self.data = (200 + rng.normal(size=(3, 2, 2, 42))).astype("f4")
        self.source = self.image("source", self.data)
        support = np.ones(self.data.shape[:3], dtype="f4")
        self.image("func_mask", support)
        self.image("wm_pve", support * (np.arange(3)[:, None, None] == 0))
        self.image("csf_pve", support * (np.arange(3)[:, None, None] == 1))

    def image(self, stem, data, transform=None):
        p = self.folder / (stem + ".nii.gz")
        nb.save(nb.Nifti1Image(data, np.eye(4) if transform is None else transform), p)
        return p

    def test_projection_and_derivative_binding(self):
        reg.fit(self.folder, self.source)
        d = np.loadtxt(self.folder / "nuisance.tsv", skiprows=1)
        np.testing.assert_array_equal(d[:, 2:8], self.motion)
        np.testing.assert_array_equal(d[:, 8:], np.diff(self.motion, axis=0, prepend=self.motion[:1]))
        for i in range(2):
            np.testing.assert_allclose(d[:, i], self.data[i].mean(axis=(0, 1), dtype=np.float64))
        y = self.data.reshape(-1, 42).T.astype(float)
        x = np.column_stack((np.ones(len(d)), d))
        residual = y - x @ np.linalg.lstsq(x, y, rcond=None)[0] + y.mean(0)
        output = nb.load(self.folder / "clean_native.nii.gz").get_fdata()
        np.testing.assert_allclose(output.reshape(-1, 42).T, residual, atol=1.e-5, rtol=0)
        self.image("clean_mni", output)
        record = dict(nuisance=reg.binding(self.folder))
        self.assertEqual(reg.verify(self.folder, record)["model"], "WM_CSF_12motion")
        with self.assertRaises(ValueError):
            reg.verify(self.folder, {})
        self.image("clean_mni", self.data)
        with self.assertRaises(ValueError):
            reg.verify(self.folder, record)

    def test_tissue_grid_and_missing_tissue(self):
        for transform in (np.diag([2., 2., 2., 1.]), np.eye(4)):
            self.image("wm_pve", np.zeros(self.data.shape[:3]), transform)
            with self.assertRaises(ValueError):
                reg.fit(self.folder, self.source)
        self.assertFalse((self.folder / "clean_native.nii.gz").exists())

    def test_surface_must_match_volume(self):
        surf = self.folder / "surface"
        lr = surf / "fsLR32k"
        lr.mkdir(parents=True)
        (surf / "rest.91k.dtseries.nii").write_bytes(b"series")
        for h in ("L", "R"):
            for name in (".rest.func.gii", ".rest.sm2.func.gii"):
                (lr / (h + name)).write_bytes(b"cortex")
        volume = {"nuisance": {"model": "WM_CSF_12motion", "design_sha256": "example"}}
        surface = {**volume, **reg.surface_binding(surf)}
        reg.verify_surface(surf, surface, volume)
        with self.assertRaises(ValueError):
            reg.verify_surface(surf, surface, {"nuisance": {"design_sha256": "changed"}})
        (lr / "R.rest.sm2.func.gii").write_bytes(b"stale")
        with self.assertRaises(ValueError):
            reg.verify_surface(surf, surface, volume)

    def test_order_and_supplements(self):
        source = (REFERENCE / "bold.sh").read_text()
        self.assertLess(source.index("post_aroma_hp"), source.index("bold_regression.py"))
        self.assertLess(source.index("bold_regression.py"), source.index("applywarp --in=clean_native"))
        self.assertNotIn("preAROMA", (REFERENCE / "match_maps.py").read_text())
