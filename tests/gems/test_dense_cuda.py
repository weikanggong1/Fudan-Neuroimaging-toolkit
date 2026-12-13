"""Cross-check unpadded dense inference against the existing batched path."""

import numpy as np
import pytest
import torch

from fnit.gems.rasterize import build_block_index, rasterize_priors


@pytest.mark.parametrize("margin", [-0.25, 0., 1., 3.])
def test_counting_index_preserves_every_box_and_input_order(margin):
    from fnit.gems._mesh_bins import cell_bins
    rng = np.random.default_rng(191)
    shape = (23, 14, 11)
    vertices = rng.uniform(-14, 33, (201, 3))
    cells = rng.integers(len(vertices), size=(160, 4), dtype=np.int64)
    cells[10] = cells[11]
    vertices[0] = (4., -2., 0.)
    packed, offsets = cell_bins(vertices, cells, shape, 4, margin)
    original = build_block_index(vertices, cells, shape, 4, margin)
    assert offsets[0] == 0 and offsets[-1] == len(packed)
    assert len(original.candidates) + 1 == len(offsets)
    for j, expected in enumerate(original.candidates):
        np.testing.assert_array_equal(packed[offsets[j]:offsets[j+1]], expected)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
@pytest.mark.parametrize("channels", [1, 7, 40, 66])
@pytest.mark.parametrize("bg", [None, 0])
def test_dense_cuda_assignments_equal_existing_lookup(channels, bg, monkeypatch):
    from fnit.gems import _dense_cuda as dense
    pytest.importorskip("triton")
    rng = np.random.default_rng(81)
    vertices = torch.tensor(rng.uniform(-3, 21, (317, 3)), device="cuda", dtype=torch.float32)
    cells = torch.tensor(rng.integers(0, len(vertices), (383, 4)), device="cuda")
    cells[0] = 0
    cells[-1] = cells[1]
    alphas = torch.tensor(rng.random((len(vertices), channels)), device="cuda", dtype=torch.float32)
    inputs = (vertices, cells, alphas, (43, 23, 29))
    actual = rasterize_priors(*inputs, return_assignment=True, background_channel=bg)
    monkeypatch.setattr(dense, "fill_dense", lambda *args: False)
    reference = rasterize_priors(*inputs, return_assignment=True, background_channel=bg)
    for result, standard in zip(actual, reference):
        assert torch.equal(result, standard)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
def test_user_block_index_with_int32_candidates():
    from fnit.gems.rasterize import BlockIndex

    vertices = torch.tensor([[0., 0, 0], [4., 0, 0], [0, 4., 0], [0, 0, 4.]], device="cuda")
    tetra = torch.arange(4, device="cuda").reshape(1, 4)
    labels = torch.eye(4, device="cuda")
    shape = (3, 3, 3)
    index = BlockIndex(shape, 4, (np.array([0], dtype=np.int32),))
    priors, covered = rasterize_priors(vertices, tetra, labels, shape, block_index=index)
    assert covered[1, 1, 1] and not covered[-1, -1, -1]
    assert torch.equal(priors[:, 1, 1, 1], torch.full((4,), .25, device="cuda"))
