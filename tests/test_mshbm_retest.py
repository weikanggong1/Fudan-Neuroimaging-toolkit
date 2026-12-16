"""Ensure the four scan-level comparisons preserve fixed labels and day order."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest


def _load():
    path = Path(__file__).resolve().parents[1] / "validation/mshbm/compare_retest.py"
    spec = importlib.util.spec_from_file_location("compare_retest", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_zero_labels_never_match_and_missing_networks_are_omitted():
    scores = _load().compare([0, 1, 1, 2, 0], [0, 1, 2, 2, 3])
    assert scores["agreement"] == 2 / 5
    assert scores["mean_dice"] == pytest.approx((2 / 3 + 2 / 3 + 0) / 3)
    assert scores["labeled"] == 3
    assert scores["networks"] == 3


def test_days_and_network_ids_are_not_realigned():
    a, b = [1, 1, 2, 2], [2, 2, 1, 1]
    result = _load().score_maps(a, b, a, a)
    assert result["official_retest"]["agreement"] == 0
    assert result["official_retest"]["ari"] == 1
    assert result["fnit_retest"]["agreement"] == 1
    assert result["same_day"]["agreement"] == result["cross_day"]["agreement"] == .5
    swapped = _load().score_maps(a, b, b, a)
    assert swapped["same_day"]["agreement"] == 0
    assert swapped["cross_day"]["agreement"] == 1


def test_reject_duplicate_days_before_inference(monkeypatch):
    compare = _load()
    monkeypatch.setattr(compare, "_read", lambda path: np.zeros((60, 8), np.float32))
    with pytest.raises(ValueError, match="different days"):
        compare.evaluate(["a", "b"], ["c", "d"])


def test_mismatched_frames_are_rejected(monkeypatch):
    compare = _load()
    monkeypatch.setattr(compare, "_read", lambda n: np.zeros((n, 8), np.float32))
    with pytest.raises(ValueError, match="same frames"):
        compare.evaluate([61, 62], [61, 65])
