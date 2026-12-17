"""Use a real T1 header and true coordinates from a saved FNIT field."""
from pathlib import Path
import os,unittest
import nibabel as nb
import numpy as np
import torch
from fnit.fnirt.registration import _pull_ras_from_voxels, _radiological_grid


class TestRASCoordinates(unittest.TestCase):
    def compare(self,device):
        keys=("FNIT_TEST_T1","FNIT_TEST_WARP")
        if not all(os.environ.get(name) for name in keys):
            self.skipTest("Set FNIT_TEST_T1 and FNIT_TEST_WARP to real T1 and relative scaled-mm field")
        source=nb.load(Path(os.environ[keys[0]]))
        field=nb.load(Path(os.environ[keys[1]]))
        self.assertEqual(field.shape[-1],3)
        _,moving,_=_radiological_grid(np.empty((source.shape[0],0,0)),source.affine)
        offsets,fixed,_=_radiological_grid(np.asarray(field.dataobj),field.affine)
        shape=offsets.shape[:3]
        size=tuple(min(n,64) for n in shape)
        crop=tuple(slice(0,n) for n in size)
        grid=np.stack(np.meshgrid(*(np.arange(n) for n in size),indexing="ij"),axis=-1)
        points=(grid*np.asarray(field.header.get_zooms()[:3])+offsets[crop])/np.asarray(source.header.get_zooms()[:3])
        points=points.astype(np.float32)
        expected=nb.affines.apply_affine(moving,points)-nb.affines.apply_affine(fixed,grid)
        vox=torch.as_tensor(points,device=device).movedim(-1,0)
        tf32=torch.backends.cuda.matmul.allow_tf32
        got=_pull_ras_from_voxels(vox,moving,fixed)
        self.assertEqual(tf32,torch.backends.cuda.matmul.allow_tf32)
        self.assertEqual(got.dtype,torch.float32)
        np.testing.assert_allclose(got.cpu().numpy(),expected.astype(np.float32),atol=1e-5,rtol=0)

    def test_real_cpu(self):
        self.compare("cpu")

    @unittest.skipUnless(torch.cuda.is_available(),"CUDA is not available")
    def test_real_cuda(self):
        torch.backends.cuda.matmul.allow_tf32=True
        self.compare("cuda:0")


if __name__=="__main__":unittest.main()
