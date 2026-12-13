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

@pytest.mark.parametrize("bad", ["threads", "policy", "metric", "grid"])
def test_native_schedule_is_fixed_on_both_hemispheres(bad):
    def side():
        return {
            "cpu_threads": 1,
            "fold_repair": {"policy": "report", "applied": False},
            "config": {
                "simval": [3, 2, 2, 2], "iterations": [50, 10, 15, 15],
                "control_grid": [6, 2, 3, 4], "sampling_grid": [6, 4, 5, 6],
                "data_grid": [6, 4, 5, 6], "regularization": [0, 10, 7.5, 7.5],
                "affine_step_size": 0.01, "affine_gradient_spacing": 0.5,
                "bulk_modulus": 1.6, "shear_modulus": 0.4,
                "strain_exponent": 2, "regularization_exponent": 2,
            },
        }

    report = {"L": side(), "R": side(),
              "execution": {"cpu_threads": 2, "hemispheres_parallel": True, "cuda_streams": 2}}
    surface_pair.check_protocol(report)
    if bad == "threads":
        report["R"]["cpu_threads"] = 2
    if bad == "policy":
        report["L"]["fold_repair"]["applied"] = True
    if bad == "metric":
        report["R"]["config"]["simval"][0] = 1
    if bad == "grid":
        report["L"]["config"]["data_grid"][2] = 4
    with pytest.raises(ValueError):
        surface_pair.check_protocol(report)


def test_actual_threads_and_metric_must_be_reported(tmp_path):
    log = tmp_path / "L_newmsm.log"
    good = """Number of execution threads: 1
Optimiser per level: AFFINE DISCRETE DISCRETE DISCRETE
Similarity measure per level: 2 2 2 2
Max iterations per level: 50 10 15 15
Discrete implementation: HOCR
"""
    log.write_text(good)
    surface_pair.native.verify_msm_log(log)
    for problem in (good.replace("threads: 1", "threads: 2"), good.replace("2 2 2 2", "3 2 2 2"),
                    good.replace("HOCR", "MCMC"), good + "Number of execution threads: 1\n"):
        log.write_text(problem)
        with pytest.raises(ValueError, match="Unexpected newMSM"):
            surface_pair.native.verify_msm_log(log)


def test_inputs_bind_every_gifti_array_but_ignore_metadata(tmp_path):
    from nibabel import gifti, save

    path = tmp_path / "s.surf.gii"
    points = np.eye(3, dtype=np.float32)
    triangles = np.array([[0, 1, 2]], dtype=np.int32)
    img = gifti.GiftiImage(darrays=[
        gifti.GiftiDataArray(points, intent="NIFTI_INTENT_POINTSET"),
        gifti.GiftiDataArray(triangles, intent="NIFTI_INTENT_TRIANGLE"),
    ])

    def save_and_hash():
        save(img, path)
        return surface_pair.native.array_hashes({"rotated_sphere": path})["rotated_sphere"]

    expected = save_and_hash()
    img.meta["Provenance"] = "changed.xml"
    assert save_and_hash() == expected
    img.darrays[1].data = triangles[:, ::-1].copy()
    actual = save_and_hash()
    assert actual[0] == expected[0] and actual[1] != expected[1]


def test_single_thread_environment_overrides_host(monkeypatch):
    monkeypatch.setenv("OMP_THREAD_LIMIT", "8")
    monkeypatch.setenv("OMP_NUM_THREADS", "4")
    env = surface_pair.native.msm_environment("library")
    assert env["OMP_NUM_THREADS"] == env["OMP_THREAD_LIMIT"] == "1"
    assert env["OMP_DYNAMIC"] == "FALSE"
    assert env["CUDA_VISIBLE_DEVICES"] == ""
    assert env["LD_LIBRARY_PATH"] == "library"
