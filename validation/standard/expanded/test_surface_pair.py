"""Surface comparator invariants only. These tests are not benchmark cases."""

import numpy as np
import pytest

from validation.standard.expanded import surface_pair


def test_keep_absolute_errors_where_time_variance_is_zero():
    signal = np.arange(184, dtype=np.float32)
    candidate = np.column_stack((signal, signal * 0))
    reference = np.column_stack((signal, signal * 0 + 2))
    result = surface_pair.compare(candidate, reference)
    assert result["series"] == 2 and result["temporal_n"] == 1
    assert result["constant_excluded"] == 1 and result["temporal_r_median"] == 1
    assert result["unequal"] == 184 and result["mae"] == 1


def test_wrong_length_and_nonfinite_values_fail():
    signal = np.arange(184, dtype=np.float32)[:, None]
    with pytest.raises(ValueError, match="series shape"):
        surface_pair.compare(signal, signal[:-1])
    corrupted = signal.copy()
    corrupted[10] = np.nan
    with pytest.raises(ValueError, match="Non-finite"):
        surface_pair.compare(corrupted, signal)


def test_all_constant_correlations_are_undefined():
    zeros = np.zeros((184, 2), dtype=np.float32)
    with pytest.raises(ValueError, match="Undefined"):
        surface_pair.compare(zeros, zeros)


def test_inverted_time_series_are_retained():
    signal = np.arange(184, dtype=np.float32)[:, None]
    result = surface_pair.compare(-signal, signal)
    assert result["temporal_r_median"] == -1
    assert result["centered_r"] == -1


def test_label_and_hemisphere_numbering():
    labels = surface_pair.native.LABELS
    assert len(labels) == len(set(labels.values())) == 19
    assert labels[16] == "BRAIN_STEM" and labels[8] == "CEREBELLUM_LEFT"
    assert labels[47] == "CEREBELLUM_RIGHT"
    assert surface_pair.native.HEMIS == (("L", "lh"), ("R", "rh"))
