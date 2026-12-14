"""Algebraic checks on gain/loss reports, independent of imaging benchmarks."""
from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def transitions(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "validation/recon_all"))
    import dk_label_changes as changes
    monkeypatch.setattr(changes, "LABELS", (1001, 2001))
    return changes.transitions


def test_label_crossing_is_one_voxel_and_both_misses_are_retained(transitions):
    a = np.array([1001, 2001, 0, 0, 1001, 2001, 7])
    b = np.array([2001, 2001, 1001, 7, 0, 2001, 2])
    c = np.array([1001, 1001, 7, 1001, 2001, 2001, 3])
    result = transitions(a, b, c)
    assert result["cortical_union"] == 6
    assert result["corrected"] == 2 and result["newly_wrong"] == 2
    assert result["still_wrong"] == 1 and result["stable_correct"] == 1
    left, right = result["regions"]
    assert left["rescued"] == 1 and right["missed_after"] == 1
    assert left["dice_before"] == 0.0 and left["dice_after"] == pytest.approx(2/5)


def test_no_change_and_bad_grids(transitions):
    a = np.array([1001, 2001, 0])
    result = transitions(a, a, a)
    assert result["stable_correct"] == 2 and result["net"] == 0
    assert all(r["dice_after"] == r["dice_before"] == 1 for r in result["regions"])
    with pytest.raises(ValueError, match="shape"):
        transitions(a, a, a[:-1])
    with pytest.raises(ValueError, match="Missing reference"):
        transitions(a[:1], a[:1], a[:1])
    with pytest.raises(ValueError, match="range"):
        transitions(a, a, -a)
