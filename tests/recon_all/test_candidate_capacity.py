import numpy as np
import pytest
from fnit.recon_all.topology_state_pack import _pack_storage_prefix


def test_concatenation_uses_only_active_rows_and_is_independent():
    src = [np.array([4, 2], np.int32), np.array([3., np.nan]),
           np.array([3.5]), np.array([], dtype=np.uint8)]
    offsets, values = _pack_storage_prefix(src, np.array([2, 1, 0, 0]))
    np.testing.assert_array_equal(offsets, [0, 2, 3, 3, 3])
    np.testing.assert_array_equal(values, [4, 2, 3])
    assert values.dtype == np.int32
    src[0][0] = 10
    assert values[0] == 4
    with pytest.raises(ValueError):
        _pack_storage_prefix(src, np.array([2, 2, 0, 0]))


@pytest.mark.parametrize("row", [np.empty((0, 1)), np.array([[1]]), np.array([2.25]),
                                  np.array([np.inf]), np.array([2**33], dtype=np.int64)])
def test_bad_capacity_or_invalid_value_rejected(row):
    with pytest.raises(ValueError):
        _pack_storage_prefix([row], np.array([len(row)]))
    with pytest.raises(ValueError):
        _pack_storage_prefix([row], np.array([len(row) + 1]))
