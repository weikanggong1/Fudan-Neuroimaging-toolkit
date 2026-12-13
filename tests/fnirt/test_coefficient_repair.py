"""Validate post-refit repairs in coefficient space, including failure cases."""

import pytest
import torch

from fnit.fnirt.registration import _repair_extrema, _spline_jacobian
from fnit.fnirt.spline import fsl_control_shape


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA required"))])
@pytest.mark.parametrize("side", ["lower", "upper"])
def test_coefficient_correction_changes_the_actual_transform(device, side):
    shape, spacing, sizes = (11, 13, 15), (2, 3, 4), (1., 1.1, 1.25)
    coefficients = torch.zeros((3, *fsl_control_shape(shape, spacing)),
                               dtype=torch.float64, device=device)
    coefficients[0, 3, 3, 3] = 9.
    linear = coefficients.new_tensor([[1., .1, 0.], [.15, 1., 0.], [0., 0., 1.]])
    before = _spline_jacobian(coefficients, shape, spacing, sizes, affine_pull_linear=linear)
    lower, upper = (0.01, 100.) if side == "lower" else (-100., 1.96)
    assert before.min() < lower or before.max() > upper
    updated, after, count = _repair_extrema(
        coefficients, shape, spacing, sizes, linear, before, lower, upper)
    assert 0 < count <= 32
    assert after.min() >= lower and after.max() <= upper
    actual = _spline_jacobian(updated, shape, spacing, sizes, affine_pull_linear=linear)
    torch.testing.assert_close(actual, after)
    assert not torch.equal(coefficients, updated)
    assert torch.count_nonzero(updated - coefficients) <= 3 * 4**3 * count


def test_unsolvable_constant_determinant_stays_flagged():
    grid = (9,) * 3
    spacing = (2,) * 3
    coeff = torch.zeros((3, *fsl_control_shape(grid, spacing)), dtype=torch.float64)
    jac = torch.zeros(grid, dtype=coeff.dtype)
    new, actual, steps = _repair_extrema(
        coeff, grid, spacing, (1.,) * 3, coeff.new_zeros(3, 3), jac, .01, 10.)
    assert steps == 0
    assert torch.equal(new, coeff) and torch.equal(actual, jac)
