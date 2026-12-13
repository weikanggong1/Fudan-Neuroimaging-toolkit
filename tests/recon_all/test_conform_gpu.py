import gzip
import struct

import nibabel as nib
import numpy as np
import torch

from fnit.recon_all.conform_gpu import (
    _inverse32, _resampled_header, _sample_trilinear, _uchar_from_float, add_xform_to_header,
)


def test_trilinear_zero_pads_each_neighbor_and_rounds_half_up():
    volume = torch.zeros((2, 2, 2), dtype=torch.uint8)
    volume[0, 0, 0] = 4
    points = torch.tensor([[0.0, 0.0, 0.0], [-0.5, 0.0, 0.0],
                           [-1.0, 0.0, 0.0]], dtype=torch.float32)
    assert _sample_trilinear(volume, points).tolist() == [4, 2, 0]


def test_histogram_scaling_clips_high_tail():
    values = np.array([0] * 8 + [10] * 1000 + [1000], dtype=np.float32)
    result = _uchar_from_float(torch.from_numpy(values)).numpy()
    assert result[0] == 0
    assert result[-1] == 255
    assert result[8] > 0


def test_real_t1_geometry_inverse_uses_vnl_float32_order():
    # sub-02 rawavg 几何；期望值来自同主机源码构建 mri_convert 的中间矩阵。
    source = np.array([
        [1.2990036, -0.00988811068, -0.018768996, -99.6064377],
        [0.0128497854, 0.999951124, 0, -106.931519],
        [0.0243852902, -0.000183108015, 0.999823868, -138.225372],
        [0, 0, 0, 1],
    ], dtype=np.float32)
    inverse = _inverse32(source)
    assert inverse[1, 3] == np.float32(105.91571807861328)
    assert inverse[0, 3] == np.float32(79.45516967773438)


def test_add_xform_preserves_image_and_writes_freesurfer_tag(tmp_path):
    source = tmp_path / 'conform.mgz'
    target = tmp_path / 'orig.mgz'
    nib.save(nib.MGHImage(np.ones((2, 2, 2), dtype=np.uint8), np.eye(4)), str(source))
    before = gzip.decompress(source.read_bytes())
    name = '/subject/mri/transforms/talairach.xfm'
    add_xform_to_header(source, target, name)
    after = gzip.decompress(target.read_bytes())
    assert after[:len(before)] == before
    assert after[len(before):] == struct.pack('>iq', 31, len(name) + 1) + name.encode() + b'\0'


def test_conform_fov_tracks_resampled_width_and_preserves_acquisition():
    image = nib.MGHImage(np.zeros((3, 4, 5), dtype=np.float32), np.eye(4))
    image.header['fov'] = np.float32(202.690185546875)
    image.header['delta'] = [1.299296, 1., 1.]
    image.header['tr'] = np.float32(9.616)
    initial = image.header.binaryblock
    for width in (256, 320):
        header = _resampled_header(image, np.eye(4, dtype=np.float32), width)
        np.testing.assert_array_equal(header['delta'], np.ones(3))
        assert header['fov'] == width
        assert header['tr'] == image.header['tr']
        assert image.header.binaryblock == initial


def test_mixed_trilinear_terms_on_both_sides_of_half_integer():
    # Real ds000114 trilinear weights, reduced to the eight adjacent voxels.
    cases = [
        ([12, 17, 13, 14, 13, 14, 14, 15], [0.8110962, 0.8369217, 0.7585144], 15),
        ([44, 29, 51, 47, 34, 22, 52, 49], [0.40811157, 0.78897095, 0.08422852], 48),
        ([65, 58, 70, 60, 64, 57, 70, 62], [0.8594055, 0.7140198, 0.35684204], 66),
        ([8, 6, 8, 7, 7, 8, 8, 7], [0.79478455, 0.7640686, 0.4640503], 8),
        ([90, 88, 91, 92, 89, 93, 88, 90], [0.84732056, 0.9110832, 0.50079346], 90),
    ]
    for neighbors, point, expected in cases:
        volume = torch.tensor(neighbors, dtype=torch.uint8).reshape(2, 2, 2)
        xyz = torch.tensor([point], dtype=torch.float32)
        assert _sample_trilinear(volume, xyz).item() == expected
