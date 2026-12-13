"""Storage contracts for final recon-all segmentation volumes."""

import gzip

import nibabel as nib
import numpy as np
import pytest

from fnit.recon_all.mgh_compat import int32_labels, save_label_mgh, save_same_dtype_mgh


def _payload(path):
    data = path.read_bytes()
    return gzip.decompress(data) if path.suffix == ".mgz" else data


def _source(path, dtype):
    data = np.arange(24).reshape(2, 3, 4).astype(dtype)
    affine = np.array([[0, -1, 0, 12], [0, 0, 1, -8], [-1, 0, 0, 19], [0, 0, 0, 1.]])
    nib.save(nib.MGHImage(data, affine), path)
    raw = bytearray(_payload(path))
    raw[110:117] = b"padding"
    raw.extend(b"extra trailing metadata")
    path.write_bytes(gzip.compress(bytes(raw)) if path.suffix == ".mgz" else raw)
    return data


@pytest.mark.parametrize("dtype", [np.uint8, np.int16, np.int32, np.float32])
@pytest.mark.parametrize("extensions", [(".mgz", ".mgz"), (".mgz", ".mgh"), (".mgh", ".mgz")])
def test_final_labels_are_int32_in_disk_order_with_original_tags(tmp_path, dtype, extensions):
    src = tmp_path / ("src" + extensions[0])
    dst = tmp_path / ("dst" + extensions[1])
    old = _source(src, dtype)
    values = old.astype(np.float32) * 1000
    values[0, 0, 0] = 12174
    before = _payload(src)
    save_label_mgh(src, dst, values)
    assert before == _payload(src)
    image, original = nib.load(dst), nib.load(src)
    assert image.get_data_dtype() == np.dtype(">i4")
    np.testing.assert_array_equal(np.asarray(image.dataobj), values)
    np.testing.assert_array_equal(image.affine, original.affine)
    np.testing.assert_array_equal(image.header.get_vox2ras_tkr(), original.header.get_vox2ras_tkr())
    after = _payload(dst)
    assert before[:20] == after[:20] and before[24:284] == after[24:284]
    assert after[20:24] == b"\x00\x00\x00\x01"
    assert after[284:284 + 4 * old.size] == values.astype(">i4").tobytes(order="F")
    assert before[284 + old.nbytes:] == after[284 + 4 * old.size:]


@pytest.mark.parametrize("bad", [
    0.5, -1.1, np.inf, -np.inf, np.nan, 2**31, -(2**31) - 1, np.float32(2**31),
    np.uint64(2**64 - 1), 3 + 0j,
])
def test_invalid_labels_fail_before_overwriting_output(tmp_path, bad):
    src, dst = tmp_path / "src.mgz", tmp_path / "dst.mgz"
    values = _source(src, np.float32)
    dst.write_bytes(b"preserve")
    with pytest.raises(ValueError, match="segmentation labels"):
        save_label_mgh(src, dst, np.full(values.shape, bad))
    assert dst.read_bytes() == b"preserve"


def test_label_bounds_and_original_dtype_contract(tmp_path):
    extreme = np.array([-2**31, 0, 2**31 - 1], np.float64)
    labels = int32_labels(extreme)
    assert labels.dtype == np.dtype(np.int32)
    np.testing.assert_array_equal(labels, extreme)
    src, dst = tmp_path / "src.mgz", tmp_path / "dst.mgz"
    values = _source(src, np.float32)
    with pytest.raises(ValueError, match="dtype"):
        save_same_dtype_mgh(src, dst, values.astype(np.int32))
    with pytest.raises(ValueError, match="match a 3D"):
        save_label_mgh(src, dst, values[0])
    save_same_dtype_mgh(src, dst, values + np.float32(0.25))
    assert nib.load(dst).get_data_dtype() == np.dtype(">f4")
    np.testing.assert_array_equal(np.asarray(nib.load(dst).dataobj), values + 0.25)
