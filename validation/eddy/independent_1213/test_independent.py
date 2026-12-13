"""Failure gates and exact slice-count arithmetic; no timing or MRI data generated."""

import shutil
from pathlib import Path

import numpy as np
import pytest

from . import prepare, score


def test_frozen_independent_manifest():
    cohort, frozen = prepare.protocol()
    assert len(cohort["files"]) == 80
    assert sum(row["size"] for row in cohort["files"]) == 323421687
    assert [c["split"] for c in frozen["cases"]] == [
        "development",
        "development",
        "holdout",
        "holdout",
    ]


def test_reject_self_comparison(tmp_path):
    with pytest.raises(ValueError, match="Self-comparison"):
        score.score(tmp_path, tmp_path, tmp_path)


def test_reject_shared_file(tmp_path):
    here = Path(__file__)
    shutil.copyfile(here, tmp_path / "a")
    (tmp_path / "b").hardlink_to(tmp_path / "a")
    with pytest.raises(ValueError, match="Repeated file identity"):
        score.independent([(tmp_path, ["a"]), (tmp_path, ["b"])])


def test_slice_confusion_uses_fsl_as_reference():
    counts = score.positive_counts(
        np.array([[1, 1, 0, 1, 0]]), np.array([[1, 0, 1, 0, 0]])
    )
    assert (counts["tp"], counts["fp"], counts["fn"], counts["tn"]) == (1, 2, 1, 1)
    assert counts["fnit"] == 3 and counts["fsl"] == 2 and counts["positive_dice"] == 0.4
    absent = np.array([[0, 0]])
    assert score.positive_counts(absent, absent)["positive_dice"] is None


def test_reject_invalid_flags_or_shapes():
    with pytest.raises(ValueError):
        score.positive_counts(np.array([[1, 2]]), np.array([[0, 1]]))
    with pytest.raises(ValueError):
        score.positive_counts(np.array([[1, 0]]), np.array([[1], [0]]))
