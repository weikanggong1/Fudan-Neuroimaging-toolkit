"""Unit tests for the Lee scan order, 26-neighbour graph and boundary rules."""
import numpy as np
import pytest

from fnit.head_fnit.engine.src.tof_lee import skeletonize


@pytest.mark.parametrize(
    "shape, line",
    [
        ((3, 3, 9), np.s_[1, 1, 1:8]),
        ((1, 3, 8), np.s_[0, 1, :]),
        ((1, 5, 9), np.s_[0, 2, 1:8]),
        ((4, 5, 7), np.s_[1, 2, 2:5]),
        ((5, 4, 7), np.s_[2, 2, 2:5]),
    ],
)
def test_lee_scan_order(shape, line):
    volume = np.full(shape, 255, dtype=np.uint8, order="F")
    expected = np.zeros(shape, dtype=bool)
    expected[line] = True
    result = skeletonize(volume)
    assert result.dtype == np.bool_
    assert not np.shares_memory(result, volume)
    np.testing.assert_array_equal(result, expected)
    np.testing.assert_array_equal(skeletonize(result), expected)
    assert np.all(volume == 255)


def test_lee_keeps_isolated_points_and_diagonal_chain():
    volume = np.zeros((9, 9, 9), dtype=bool)
    line = np.arange(9)
    volume[line, line, line] = True
    volume[-1, 0, 0] = True
    np.testing.assert_array_equal(skeletonize(volume), volume)


def test_lee_empty_and_invalid():
    for shape in ((5, 3, 2), (0, 3, 3)):
        volume = np.zeros(shape, dtype=bool)
        np.testing.assert_array_equal(skeletonize(volume), volume)
    with pytest.raises(ValueError, match="three-dimensional"):
        skeletonize(np.zeros((3, 3)))
    with pytest.raises(ValueError, match="non-finite"):
        skeletonize(np.full((3, 3, 3), np.nan))
