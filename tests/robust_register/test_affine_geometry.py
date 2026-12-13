"""Geometry contracts at the native Float inversion boundary."""

import numpy as np
import pytest

from fnit._transforms import AffineTransform
from fnit.robust_register._cpu_engine._sampling import native_inverse, native_matmul
from fnit.robust_register._cpu_engine.inverse import inverse_float_source_order


def test_rotated_isotropic_reslice_keeps_exact_homogeneous_row():
    angle = np.deg2rad(2)
    cosine, sine = np.cos(angle), np.sin(angle)
    source = np.eye(4, dtype=np.float32)
    source[:3, :3] = [[cosine, -sine, 0], [sine, cosine, 0], [0, 0, 1]]
    source[:3, :3] *= np.float32(2.1)
    source[:3, 3] = (-24, 12, 31)
    ordered = inverse_float_source_order(source)["inverse"]
    assert ordered[3, 3] != 1
    inverse = native_inverse(source)
    np.testing.assert_array_equal(inverse[:3], ordered[:3])
    np.testing.assert_array_equal(inverse[3], (0, 0, 0, 1))
    reslice = native_matmul(inverse, source)
    np.testing.assert_array_equal(np.linalg.inv(reslice.astype(float))[3], (0, 0, 0, 1))
    np.testing.assert_allclose(reslice, np.eye(4), rtol=0, atol=2e-6)


def test_exact_affine_inverse_preserves_source_rounding():
    matrix = np.diag([-1, 0.5, 2, 1]).astype(np.float32)
    matrix[:3, 3] = (4.1, -13.3, 12)
    expected = inverse_float_source_order(matrix)["inverse"]
    np.testing.assert_array_equal(native_inverse(matrix), expected)


@pytest.mark.parametrize("axis,value", [(1, 0.125), (3, 1.001)])
def test_non_affine_inverse_is_not_repaired(axis, value):
    matrix = np.eye(4, dtype=np.float32)
    matrix[3, axis] = value
    result = native_inverse(matrix)
    np.testing.assert_array_equal(result, inverse_float_source_order(matrix)["inverse"])
    with pytest.raises(ValueError, match="homogeneous"):
        AffineTransform(result, source=None, target=None)
