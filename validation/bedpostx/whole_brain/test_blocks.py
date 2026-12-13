"""Unit checks for the independent reference partition, separate from MRI measurements."""
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import nibabel as nib
import numpy as np

from merge import layout, merge
from prepare import FILES, PROTOCOLS, digest, write
from reference import blocks


class Coverage(unittest.TestCase):
    def test_split_retains_thin_sections_and_holes(self):
        mask = np.zeros((7, 4, 5), bool)
        mask[0, 1, 0] = True
        mask[-1, -1, -1] = True
        mask[1:, 2:, 2] = True
        mask[4, 2, 2] = False
        for target in (1, 3, 4, 16):
            seen = np.zeros_like(mask, int)
            for n, z, low, high, selected in blocks(mask, target):
                self.assertLessEqual(n, target)
                self.assertEqual(n, selected.sum())
                seen[:,low:high,z] += selected[:,:,0]
            np.testing.assert_array_equal(seen, mask)

    def test_assemble_and_reject_changed_coordinates(self):
        with TemporaryDirectory() as work:
            source = Path(work)
            inp = source/"input"
            inp.mkdir()
            affine = np.diag([-2.,2.,3.,1.])
            mask = np.zeros((7,4,3), np.uint8)
            mask[:4,1,0] = 1
            mask[1:,-2:,-1] = 1
            values = np.arange(mask.size, dtype=np.float32).reshape(mask.shape)
            dwi = np.stack([values, values+1], -1)
            nib.save(nib.Nifti1Image(dwi,affine),inp/FILES[0])
            nib.save(nib.Nifti1Image(mask,affine),inp/FILES[1])
            for k in FILES[2:]:
                (inp/k).write_text("0")
            cfg = PROTOCOLS["single"]
            write(source/"inputs.json", dict(config=cfg, nvoxels=int(mask.sum()),
                                             files={k:digest(inp/k) for k in FILES}))
            rows = []
            for i,(n,z,lo,hi,m) in enumerate(blocks(mask,3)):
                folder = source/f"part-{i:04d}"
                folder.mkdir()
                row = dict(part=i, voxels=n, z=z, y0=lo, y1=hi, seed=91+2*i)
                rows.append(row)
                write(folder/"receipt.json",row)
                region = np.s_[:,lo:hi,z:z+1]
                mat = affine.copy()
                mat[:3,3] = nib.affines.apply_affine(affine,[0,lo,z])
                nib.save(nib.Nifti1Image(m,mat),folder/"mask.nii")
                nib.save(nib.Nifti1Image(dwi[region],mat),folder/"data.nii")
                for name,k in layout(cfg).items():
                    x = values[region]*m
                    x = x.squeeze() if k == 1 else np.repeat(x[...,None],k,axis=3)
                    nib.save(nib.Nifti1Image(x,mat),folder/(name+".nii"))
            plan = dict(input_sha256=digest(source/"inputs.json"), seed=91, target=3,
                        parts=len(rows), options=["--nf=2","--model=1","--burnin=200",
                                                 "--njumps=200","--sampleevery=10"])
            write(source/"plan.json",plan)
            write(source/"fit.json",dict(**plan,rows=rows,prepare_s=0,parallel_s=0,subprocess_sum_s=0))
            merge(source,source)
            for name,k in layout(cfg).items():
                image = nib.load(source/(name+".nii"))
                np.testing.assert_array_equal(image.affine,affine)
                target = mask*values
                if k>1:
                    target = np.repeat(target[...,None],k,axis=3)
                np.testing.assert_array_equal(image.get_fdata(), target)
            nib.save(nib.Nifti1Image(m,np.eye(4)),folder/"mask.nii")
            with self.assertRaisesRegex(ValueError,"Wrong grid"):
                merge(source,source)


if __name__ == "__main__":
    unittest.main()
