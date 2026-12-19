import nibabel as nib
import numpy as np
import pytest
import torch

from fnit.dmri_pipeline.tbss import _save_maps


@pytest.mark.parametrize('threads', [2, 4])
def test_serial_and_parallel_maps(monkeypatch, tmp_path, threads):
    maps = {tmp_path/f'{i}.nii.gz': nib.Nifti1Image(
        np.full((4, 3, 2), i, dtype=np.float32), np.eye(4)) for i in range(9)}
    monkeypatch.setattr(torch, 'get_num_threads', lambda: 1)
    _save_maps(maps)
    serial = {p:p.read_bytes() for p in maps}
    monkeypatch.setattr(torch, 'get_num_threads', lambda: threads)
    _save_maps(maps)
    assert {p:p.read_bytes() for p in maps} == serial

    def fail(*args):
        raise OSError('failed write')
    monkeypatch.setattr(nib, 'save', fail)
    with pytest.raises(OSError, match='failed write'):
        _save_maps(maps)


def test_aliased_headers_stay_serial(monkeypatch, tmp_path):
    image = nib.Nifti1Image(np.ones((3, 4, 5), np.float32), np.eye(4))
    paths = [tmp_path / name for name in ('first.nii.gz', 'second.nii.gz')]
    monkeypatch.setattr(torch, 'get_num_threads', lambda: 2)
    monkeypatch.setattr('fnit.dmri_pipeline.tbss.save_many',
                        lambda pairs: pytest.fail('cannot compress shared headers in parallel'))
    _save_maps(dict.fromkeys(paths, image))
    assert paths[0].read_bytes() == paths[1].read_bytes()
