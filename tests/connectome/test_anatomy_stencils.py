"""Numerical and boundary invariants for the on-device anatomy stages."""
from itertools import product

import pytest
import torch

from fnit.connectome.anatomy import freesurfer_five_tissue, gmwmi_from_five_tissue
from fnit.connectome.freesurfer_subject import fs_aparc_atlas


@pytest.mark.parametrize("shape", [(1, 3, 1), (2, 2, 2), (4, 5, 3)])
def test_interface_boundary_and_axis_order(shape):
    # A noncontiguous image also checks the two one-sided planes on each axis.
    gen = torch.Generator().manual_seed(7)
    tissue = torch.rand((5, *shape), generator=gen).movedim(0, -1)
    gm, wm = tissue[..., 0] + tissue[..., 1], tissue[..., 2]
    expected = torch.zeros_like(gm)
    for idx in product(*(range(length) for length in shape)):
        for dim in range(3):
            left = list(idx)
            right = list(idx)
            left[dim] = max(0, idx[dim] - 1)
            right[dim] = min(shape[dim] - 1, idx[dim] + 1)
            delta = min(abs(a[tuple(right)] - a[tuple(left)]) for a in (gm, wm))
            expected[idx] += (delta / max(1, right[dim] - left[dim])).square()
    assert torch.equal(gmwmi_from_five_tissue(tissue), expected.sqrt())


@pytest.mark.parametrize("dtype", [torch.int16, torch.int64, torch.float32])
def test_unknown_labels_are_background_and_inputs_are_not_modified(dtype):
    labels = torch.tensor([[[0, 8, 1001, 14175, 14176, 16384, 32767]]], dtype=dtype)
    original = labels.clone()
    five = freesurfer_five_tissue(labels)
    atlas, _ = fs_aparc_atlas(labels)
    assert torch.equal(original, labels)
    assert five.dtype == torch.float32 and five.shape == (*labels.shape, 5)
    assert not five[..., -3:, :].any() and five[0, 0, 3, 2] == 1
    assert atlas[0, 0, 2] == 1 and not atlas[..., -4:].any()


def test_out_of_range_float_does_not_wrap_into_a_label():
    labels = torch.full((1, 1, 1), 1e30)
    assert not freesurfer_five_tissue(labels).any()
    assert not fs_aparc_atlas(labels)[0].any()
