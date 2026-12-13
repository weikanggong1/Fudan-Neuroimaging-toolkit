"""Regression checks for the full-grid single-shell repeatability audit."""
from pathlib import Path
import sys

import nibabel as nib
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "validation/bedpostx_precision_1213"))
from audit import checked_map, digest, extended, pair_report, plan, scores


def test_fixed_chain_plan_and_pair_counts():
    planned = list(plan())
    assert len(planned) == len(set(planned)) == 26
    for i in range(1, 11):
        assert [s for j, s in planned if j == i] == list(range(8665904, 8665912 if i == 6 else 8665906))
    maps = np.zeros((8, 8, 8, 8))
    for seed, image in enumerate(maps):
        image.flat[seed] = 0.2
    result = extended(dict(fsl=maps, fnit=maps, candidate=maps))
    assert result["pair_summary"]["fsl"]["n"] == 28
    assert result["pair_summary"]["fnit_fsl"]["n"] == 64
    assert result["support_frequency"]["fsl"] == [504, 8] + [0] * 7
    assert result["averaged"]["support_both"] == 0
    assert result["averaged"]["support_r_contribution"] == 0
    assert extended(dict(fsl=maps, fnit=maps))["averaged"] == result["averaged"]


def test_weak_voxels_contribute_and_additional_chains_do_not_change_primary_scores():
    images = np.zeros((8, 8, 8, 8))
    images[0].flat[:2] = [0.1, 0.001]
    images[1].flat[:2] = [0.1, 0.003]
    images[2:] = 0.8
    values = pair_report({"fnit": images, "fsl": images[[1, 0] + [0] * 6]})
    assert values["original"]["mae"] == pytest.approx(0.002 / 512)
    assert values["original"]["positive_both"] == 2
    assert values["original"]["support_both"] == 1
    assert values["averaged"]["mae"] == 0
    assert scores(images[0], images[-1])["r"] is None
    with pytest.raises(ValueError):
        scores(images[0, :-1], images[1, :-1])


def test_reject_stale_or_shifted_fraction_map(tmp_path):
    path = tmp_path / "f2.nii"
    nib.save(nib.Nifti1Image(np.zeros((8, 8, 8)), np.eye(4)), path)
    sha = digest(path)
    with pytest.raises(ValueError, match="grid"):
        checked_map(tmp_path, path.name, sha, np.diag([2., 2., 2., 1.]))
    nib.save(nib.Nifti1Image(np.ones((8, 8, 8)), np.eye(4)), path)
    with pytest.raises(ValueError, match="Changed"):
        checked_map(tmp_path, path.name, sha, np.eye(4))
