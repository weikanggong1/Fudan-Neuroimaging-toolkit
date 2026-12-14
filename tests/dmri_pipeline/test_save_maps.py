import nibabel as nib
import numpy as np
import pytest
import torch

from fnit.dmri_pipeline.tbss import _save_maps


def test_serial_and_parallel_maps(monkeypatch, tmp_path):
    maps = {tmp_path/f'{i}.nii.gz': nib.Nifti1Image(
        np.full((4, 3, 2), i, dtype=np.float32), np.eye(4)) for i in range(9)}
    monkeypatch.setattr(torch, 'get_num_threads', lambda: 1)
    _save_maps(maps)
    serial = {p:p.read_bytes() for p in maps}
    monkeypatch.setattr(torch, 'get_num_threads', lambda: 4)
    _save_maps(maps)
    assert {p:p.read_bytes() for p in maps} == serial

    def fail(*args):
        raise OSError('failed write')
    monkeypatch.setattr(nib, 'save', fail)
    with pytest.raises(OSError, match='failed write'):
        _save_maps(maps)
