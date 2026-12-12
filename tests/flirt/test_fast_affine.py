"""Regression checks against the original PyTorch affine batch implementation."""

import numpy as np
import pytest

from fnit.flirt._fast_affine import compose
from fnit.flirt.affine_batch import fsl_affine_from_parameters_batch


@pytest.mark.parametrize("dof", [6, 7, 9, 10, 11, 12])
@pytest.mark.parametrize("batch", [1, 7, 64])
def test_matched_affine_bits(batch, dof):
    rng = np.random.default_rng(451 + batch)
    centre = rng.uniform(40., 120., 3)
    parameters = rng.normal(size=(batch, 12))
    if batch > 1:
        # Float32 norm rounding, both signs, and mixed zero/nonzero rotations.
        parameters[:5, :3] = [
            [0., 0., 0.],
            [1e-8, -1e-8, 1.01e-8],
            [1.23, 0., 0.],
            [0., -0.123456789, 0.],
            [0., 0., -3.2],
        ]
    expected = fsl_affine_from_parameters_batch(parameters, centre, dof).numpy()
    actual = compose(parameters, centre, dof)
    assert actual.shape == (batch, 4, 4)
    assert actual.dtype == np.float64
    np.testing.assert_array_equal(actual.view(np.uint64), expected.view(np.uint64))


def test_bad_affine_arguments():
    with pytest.raises(ValueError, match="shapes"):
        compose(np.zeros((3, 11)), np.zeros(3))
    with pytest.raises(ValueError, match="shapes"):
        compose(np.zeros((3, 12)), np.zeros((3, 1)))
    with pytest.raises(ValueError, match="dof"):
        compose(np.zeros((3, 12)), np.zeros(3), 8)
