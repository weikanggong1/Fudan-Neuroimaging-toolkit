"""Regression checks for b0 scoring, ordering and raw-frame export."""

import json

import nibabel as nib
import numpy as np
import pytest
import torch

from fnit.flirt import core
from fnit.topup import ukb


@pytest.mark.parametrize("sign", [-1, 1])
def test_registered_correlation_uses_whole_grid_and_final_matrix(monkeypatch, sign):
    fixed = np.arange(120, dtype=np.float32).reshape(4, 5, 6)
    moved = fixed.copy()
    moved[-1] = 0
    affine = np.diag([2 * sign, 2, 3, 1])
    sizes = (2, 2, 3)
    matrix = np.eye(4)
    matrix[1, 3] = 0.3

    class RigidAlignment:
        def __init__(self, src, dst, world, target, first, second, *, device, angular_search):
            assert not angular_search
            assert world is target is affine and first == second == sizes

        def run(self, initial, *, dof):
            np.testing.assert_array_equal(initial, np.eye(4))
            assert dof == 6
            return 0.1, matrix

    def resample(src, shape, source, target, accepted, first, second, device):
        assert shape == fixed.shape and accepted is matrix
        assert source[0, 0] == -sign * sizes[0]
        np.testing.assert_array_equal(target, source)
        return torch.from_numpy(moved)

    monkeypatch.setattr(core, "_DefaultFLIRTEngine", RigidAlignment)
    monkeypatch.setattr(core, "_resample_output", resample)
    actual = ukb._registered_correlation(fixed, fixed, sizes, "cpu", affine)
    assert actual == pytest.approx(np.corrcoef(moved.ravel(), fixed.ravel())[0, 1], abs=1e-9)
    assert actual < 0.98


@pytest.mark.parametrize("first_score, expected", [(0.98, 0), (0.979, 1)])
def test_first_candidate_threshold_and_float64_means(monkeypatch, first_score, expected):
    correlations = iter((first_score, first_score, 1.0))
    monkeypatch.setattr(ukb, "_registered_correlation", lambda *args: next(correlations))
    candidates = np.arange(81, dtype=np.float32).reshape(3, 3, 3, 3)
    chosen, scores = ukb._best_b0(candidates, (2.0, 2.0, 2.0), "cpu", np.eye(4))
    assert chosen == expected
    assert scores.dtype == np.float64
    np.testing.assert_array_equal(scores, [first_score, (first_score + 1) / 2, (first_score + 1) / 2])


def test_original_frame_indices_and_pair_are_preserved(monkeypatch, tmp_path):
    raw = tmp_path / "raw"
    raw.mkdir()
    ap = np.arange(8 * 8 * 8 * 6, dtype=np.float32).reshape(8, 8, 8, 6)
    pa = ap[..., :1]
    for stem, data, bvals, pe in (("AP", ap, [1000, 0, 2000, 0, 100, 0], "j-"),
                                  ("PA", pa, [0], "j")):
        nib.save(nib.Nifti1Image(data, np.eye(4)), raw / f"{stem}.nii.gz")
        np.savetxt(raw / f"{stem}.bval", bvals)
        (raw / f"{stem}.json").write_text(json.dumps(
            {"PhaseEncodingDirection": pe, "TotalReadoutTime": 0.1}))
    correlations = iter((0.98, 0.96, 0.99))
    monkeypatch.setattr(ukb, "_registered_correlation", lambda *args: next(correlations))
    result = ukb.prepare_ukb_topup(raw, tmp_path / "output", device="cpu")
    assert (result["ap_index"], result["pa_index"]) == (3, 0)
    pair = nib.load(result["imain"]).get_fdata()
    np.testing.assert_array_equal(pair[..., 0], ap[..., 3])
    np.testing.assert_array_equal(pair[..., 1], pa[..., 0])
    qc = json.loads((tmp_path / "output/pair_geometry.json").read_text())["b0_selection"]
    assert qc["AP"]["indices"] == [1, 3, 5]
    assert qc["AP"]["selected"] == 3
    assert qc["PA"]["selected"] == 0


@pytest.mark.parametrize("invalid", [np.nan, np.inf, 0.0])
def test_invalid_correlation_input_is_rejected(invalid):
    candidates = np.arange(128, dtype=np.float32).reshape(4, 4, 4, 2)
    candidates[..., 0] = invalid
    with pytest.raises(ValueError, match="finite|constant"):
        ukb._best_b0(candidates, (2, 2, 2), "cpu", np.eye(4))
