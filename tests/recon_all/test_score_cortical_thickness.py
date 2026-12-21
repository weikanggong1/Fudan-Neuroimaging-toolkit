"""CPU checks of DK table parsing and within-subject scoring."""
import numpy as np
import pytest

from validation.recon_all.score_cortical_thickness import (
    REGIONS, mean_distances, read_dk, summarize, surface_distances,
)


def test_summary_averages_subject_rmse_and_correlations_before_pooling():
    reference = np.tile([1., 2.], 34)[None, :, None] * np.array([1., 100., 10.])
    reference = np.concatenate([reference, reference * 2])
    measured = reference.copy()
    measured[0, :, 0] -= .5
    measured[1, :, 0] = reference[1, ::-1, 0]
    measured[:, :, 1] += 8.
    result = summarize(measured, reference)
    assert result["people"] == 2
    # Subject RMSEs are .5 and 2 mm, correlations are +1 and -1.
    assert result["ThickAvg_mm"] == pytest.approx({
        "mean_subject_mae": 1.25, "mean_subject_rmse": 1.25,
        "mean_bias": -.25, "mean_within_subject_r": 0.,
    })
    assert result["GrayVol_mm3"]["mean_bias"] == 8.
    assert result["SurfArea_mm2"]["mean_subject_mae"] == 0.


def test_summary_rejects_missing_pairs_nonfinite_values_and_constant_maps():
    data = np.arange(2 * 68 * 3, dtype=float).reshape(2, 68, 3)
    with pytest.raises(ValueError, match="Incomplete paired data"):
        summarize(data, data[:1])
    measured = data.copy()
    measured[0, 3, 1] = np.nan
    with pytest.raises(ValueError, match="Incomplete paired data"):
        summarize(measured, data)
    measured[0, :, 1] = 1.
    with pytest.raises(ValueError, match="Constant map"):
        summarize(data, measured)


def test_reference_uses_named_regions_in_hemisphere_order(tmp_path):
    scripts, stats = tmp_path / "scripts", tmp_path / "stats"
    scripts.mkdir()
    stats.mkdir()
    (scripts / "recon-all.done").touch()
    for hemi, thickness in (("lh", 2), ("rh", 3)):
        rows = [f"{name} 4 {10 + i} {100 + i} {thickness} 0\n"
                for i, name in enumerate(REGIONS)]
        (stats / f"{hemi}.aparc.stats").write_text("# header\n" + "".join(reversed(rows)))
    data = read_dk(tmp_path, fnit=False)
    np.testing.assert_array_equal(data[[0, 33, 34, 67]], [
        [2, 100, 10], [2, 133, 43], [3, 100, 10], [3, 133, 43],
    ])
    (stats / "rh.aparc.stats").write_text("".join(rows[:-1]))
    with pytest.raises(ValueError, match="Missing DK region"):
        read_dk(tmp_path, fnit=False)
    (stats / "rh.aparc.stats").write_text("".join(rows + rows[:1]))
    with pytest.raises(ValueError, match="Repeated or empty DK region"):
        read_dk(tmp_path, fnit=False)


def test_distances_use_scanner_ras_and_equal_direction_weight(tmp_path):
    import nibabel as nib

    faces = np.array([[0, 1, 2]], np.int32)
    roots = [tmp_path / "first", tmp_path / "second"]
    for i, root in enumerate(roots):
        (root / "mri").mkdir(parents=True)
        (root / "surf").mkdir()
        matrix = np.eye(4)
        matrix[0, 3] = 5 * i
        image = nib.MGHImage(np.zeros((5, 5, 5), np.float32), matrix)
        nib.save(image, root / "mri" / "orig.mgz")
        # The two file headers differ, but the white surfaces coincide in RAS.
        xyz = np.array([[0., 0., 0.], [10., 0., 0.], [0., 10., 0.]])
        if i:
            xyz = np.vstack([xyz, [0., 0., 4.]])
        for hemi in ("lh", "rh"):
            for surface in ("white", "pial"):
                points = xyz[:3] if surface == "white" else xyz
                transform = image.header.get_vox2ras_tkr() @ np.linalg.inv(matrix)
                nib.freesurfer.write_geometry(root / "surf" / f"{hemi}.{surface}",
                                              nib.affines.apply_affine(transform, points), faces)
    scores = surface_distances(*roots)
    assert scores["white"]["mean_mm"] == pytest.approx(0.)
    # Forward distances are zero. Reverse distances are 0, 0, 0, 4.
    assert scores["pial"]["mean_mm"] == pytest.approx(.5)
    assert mean_distances([scores, surface_distances(*roots[::-1])]) == scores
