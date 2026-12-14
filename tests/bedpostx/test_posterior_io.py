"""Posterior serialization must not change draws, sample order or geometry."""
import nibabel as nib
import numpy as np
import pytest
import torch

from fnit.bedpostx import TorchBEDPOSTX


def test_serial_and_parallel_posterior_writes(tmp_path, monkeypatch):
    rng = np.random.default_rng(5)
    directions = rng.normal(size=(3, 12))
    directions[:, 0] = 0
    affine = np.diag([-2., 2., 2., 1.])
    np.savetxt(tmp_path/'bvals', [0] + [1000] * 11)
    np.savetxt(tmp_path/'bvecs', directions)
    mask = np.ones((3, 4, 5), dtype=np.uint8)
    mask[0] = 0
    data = rng.uniform(3, 8, (*mask.shape, 12)).astype('f')
    for filename, values in [('data', data), ('nodif_brain_mask', mask)]:
        nib.save(nib.Nifti1Image(values, affine), tmp_path/(filename+'.nii.gz'))
    fit = TorchBEDPOSTX(model=1, nfibres=2, burnin=3, njumps=6, sample_every=2)
    def outputs(threads, label):
        monkeypatch.setattr(torch, 'get_num_threads', lambda: threads)
        output = fit(tmp_path, tmp_path/label).output_dir
        return {p.name:p.read_bytes() for p in output.glob('*.nii.gz')}
    serial = outputs(1, 'serial')
    assert len(serial) == 13
    assert serial == outputs(4, 'parallel')

    original = nib.save
    def fail(im, path):
        if 'merged_ph2' in str(path):
            raise OSError('posterior failure')
        original(im, path)
    monkeypatch.setattr(nib, 'save', fail)
    with pytest.raises(OSError, match='posterior failure'):
        outputs(4, 'error')
    assert not (tmp_path/'error'/'run.json').exists()
