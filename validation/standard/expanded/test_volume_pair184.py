"""Unit checks only. Cohort measurements always require the real 184-frame images."""

import numpy as np
import nibabel as nib
import pytest
from validation.standard.expanded.volume_pair184 import metric


def image(a):
    return nib.Nifti1Image(np.asarray(a, dtype=np.float32), np.eye(4))


def test_reference_mask_excludes_constant_only_for_correlation():
    data = np.zeros((3, 1, 1, 184))
    data[0, 0, 0] = np.arange(184)
    mask = image([[[1]], [[1]], [[0]]])
    other = data.copy()
    other[1] = 8
    other[2] = 100
    result = metric(image(data), image(other), mask)
    assert result["valid"] == 1 and result["constant"] == 1
    assert result["mae"] == 4 and result["mean_r"] == pytest.approx(1)


@pytest.mark.parametrize("bad", ["length", "affine", "nan", "empty", "constant"])
def test_refuse_incompatible_or_uninformative_pairs(bad):
    raw = np.arange(184, dtype=np.float32).reshape(1, 1, 1, 184)
    a = image(raw)
    b = image(raw.copy())
    mask = image(np.ones((1, 1, 1)))
    if bad == "length":
        b = image(raw[..., :183])
    if bad == "affine":
        b.affine[0, 3] = 2
    if bad == "nan":
        b.dataobj[..., 0] = np.nan
    if bad == "empty":
        mask = image(np.zeros((1, 1, 1)))
    if bad == "constant":
        b = image(np.zeros_like(raw))
    with pytest.raises(ValueError):
        metric(a, b, mask)
