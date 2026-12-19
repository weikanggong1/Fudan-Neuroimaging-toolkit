"""Regression tests for lossless bounded NIfTI serialization."""
import gzip
from io import BytesIO
import zlib
from concurrent.futures import ThreadPoolExecutor

import nibabel as nib
import numpy as np
import pytest

from fnit._nifti_io import _GzipWriter, save_many, save_nifti


@pytest.mark.parametrize("length", [0, 15, 16, 17, 201])
def test_single_stream(length):
    raw = BytesIO()
    data = bytes(range(length))
    with ThreadPoolExecutor(max_workers=2) as pool:
        writer = _GzipWriter(raw, pool, block_size=16)
        writer.write(data[:7])
        writer.write(data[7:])
        writer.finish()
        assert writer.tell() == length
    reader = zlib.decompressobj(31)
    assert reader.decompress(raw.getvalue()) == data
    assert reader.eof and not reader.unused_data


@pytest.mark.parametrize("kind", [nib.Nifti1Image, nib.Nifti2Image])
@pytest.mark.parametrize("dtype", [np.float32, np.int16])
def test_exact_header_and_data(tmp_path, kind, dtype):
    values = np.arange(66 * 66 * 48 * 8, dtype=np.float32).reshape(66, 66, 48, 8)
    img = kind(values, np.diag([-2., 2., 2., 1.]))
    img.header.set_data_dtype(dtype)
    img.header.extensions.append(nib.nifti1.Nifti1Extension(6, b"test"))
    original = img.file_map
    save_nifti(img, tmp_path / "new.nii.gz")
    assert img.file_map is original
    assert gzip.decompress((tmp_path / "new.nii.gz").read_bytes()) == img.to_bytes()


def test_many_surfaces_write_errors(tmp_path):
    image = nib.Nifti1Image(np.zeros((2, 2, 2), np.float32), np.eye(4))
    with pytest.raises(FileNotFoundError):
        save_many([(image, tmp_path / "missing" / "out.nii.gz")])
