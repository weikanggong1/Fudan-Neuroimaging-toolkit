"""Check candidate order, grouped FP32 reduction widths and mask invalidation."""

import numpy as np
import pytest
import torch

from fnit.gems import _raster_triton as kernels
from fnit.gems.rasterize import BlockIndex


def _index():
    shape, size = (19, 17, 9), 3
    blocks = np.prod([(s + size - 1) // size for s in shape])
    widths = (0, 1, 3, 4, 8, 31, 32, 63, 127, 128, 129, 255, 257)
    ids = tuple(np.arange(widths[i % len(widths)], dtype=np.int64)[::-1] + 1000*i
                for i in range(blocks))
    return BlockIndex(shape, size, ids)


@pytest.mark.parametrize("mask_kind", ["full", "sparse", "empty", "no_candidates"])
def test_groups_reproduce_every_packed_point_and_candidate(mask_kind):
    index = _index()
    mask = torch.ones(index.shape, dtype=torch.bool)
    if mask_kind == "sparse":
        mask.flatten()[::3] = False
    elif mask_kind != "full":
        mask.zero_()
        if mask_kind == "no_candidates":
            mask[0, 0, 0] = True
    batches, expected_reorder = index.device_compact_batches(mask, "cpu", torch.float32)
    points, groups, restore, reorder = index.cuda_groups(mask, "cpu")
    assert torch.equal(reorder, expected_reorder)
    assert len(groups) <= len(batches)
    assert points.shape == (int((reorder >= 0).sum()), 3)
    if not len(points):
        assert not groups
        return
    # Each point must see the same ordered, padded candidate list and mask.
    tables = []
    for xyz, table, allowed, rows in groups:
        assert all(t.is_contiguous() for t in (xyz, table, allowed, rows))
        tables.extend((xyz.reshape(-1, 3)[r], table[r // xyz.shape[1]], allowed[r // xyz.shape[1]])
                      for r in rows.tolist())
    begin = 0
    for xyz, table, allowed, _, rows in batches:
        end = begin + len(rows)
        actual = [tables[r] for r in restore[begin:end].tolist()]
        block = rows // xyz.shape[1]
        assert torch.equal(points[begin:end], xyz.reshape(-1, 3)[rows])
        assert torch.equal(points[begin:end], torch.stack([a[0] for a in actual]))
        assert torch.equal(table[block], torch.stack([a[1] for a in actual]))
        assert torch.equal(allowed[block], torch.stack([a[2] for a in actual]))
        begin = end
    assert begin == len(points)


def test_groups_follow_mask_version_and_reuse_constant_points():
    index = _index()
    mask = torch.ones(index.shape, dtype=torch.bool)
    original = index.cuda_groups(mask, "cpu")
    assert index.cuda_groups(mask, "cpu") is original
    mask[0] = False
    replacement = index.cuda_groups(mask, "cpu")
    assert replacement is not original and len(replacement[-1]) == int(mask.sum())
    with torch.inference_mode():
        inferred = index.cuda_groups(mask.clone(), "cpu")
        assert torch.equal(replacement[0], inferred[0])
        assert torch.equal(replacement[-1], inferred[-1])


@pytest.mark.skipif(not torch.cuda.is_available() or kernels.triton is None, reason="CUDA Triton required")
@pytest.mark.parametrize("hinted", [False, True])
def test_cuda_groups_match_individual_wide_search_and_tie_order(hinted):
    # Cover both sides of the 1024 to 2048 candidate layout transition.
    shape = (13, 7, 4)
    candidates = tuple(np.arange(n, dtype=np.int64)[::-1] for n in
                       (1, 31, 257, 1019, 1024, 1025, 1135, 2047))
    index = BlockIndex(shape, 4, candidates)
    mask = torch.ones(shape, dtype=torch.bool, device="cuda")
    mask[1:4, 3:5] = False
    points, groups, restore, reorder = index.cuda_groups(mask, "cuda")
    batches, expected_reorder = index.device_compact_batches(mask, "cuda", torch.float32)
    generator = torch.Generator(device="cuda").manual_seed(81)
    origins = torch.randn((2047, 3), generator=generator, device="cuda")
    inverse = torch.randn((2047, 3, 3), generator=generator, device="cuda").mT
    singular = torch.zeros(2047, dtype=torch.bool, device="cuda")
    singular[0] = True
    inverse[40] = inverse[39]
    origins[40] = origins[39]

    def evaluate(xyz, ids, allowed, rows):
        hint = ids[rows // xyz.shape[1], 0] if hinted else None
        return kernels.lookup_candidates(xyz, ids, allowed, origins, inverse, singular,
                                         rows, previous_selected=hint, return_hint_hits=True)

    expected = [evaluate(xyz, ids, allowed, rows) for xyz, ids, allowed, _, rows in batches]
    actual = [evaluate(*group) for group in groups]
    assert torch.equal(reorder, expected_reorder)
    for column in range(3 if hinted else 2):
        assert torch.equal(torch.cat([row[column] for row in expected]),
                           torch.cat([row[column] for row in actual])[restore])


def test_inference_mask_mutation_invalidates_both_layouts():
    index = BlockIndex((2, 2, 2), 2, (np.array([0]),))
    with torch.inference_mode():
        mask = torch.ones(index.shape, dtype=torch.bool)
        assert len(index.cuda_groups(mask, "cpu")[-1]) == 8
        assert len(index.device_compact_batches(mask, "cpu", torch.float32)[1]) == 8
        mask[0] = False
        assert len(index.cuda_groups(mask, "cpu")[-1]) == 4
        assert len(index.device_compact_batches(mask, "cpu", torch.float32)[1]) == 4
