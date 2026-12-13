"""Reject cross-protocol registration comparisons even on the same host."""
import json

import pytest

from validation.standard.expanded import msm_verify
from validation.standard.expanded import surface_native as native


def test_reject_two_threads_per_side(tmp_path):
    record = dict(threads=4, threads_per_hemisphere=2, schedule=native.CONFIG)
    with pytest.raises(ValueError, match="one registration thread"):
        msm_verify.verify_schedule(tmp_path, record, record)


def test_verify_actual_settings_and_detect_log_changes(tmp_path, monkeypatch):
    source = tmp_path / "native"
    source.mkdir()
    config = source / "sulc.cnf"
    config.write_text("--numthreads=1\n")
    monkeypatch.setattr(native, "SINGLE_THREAD_CONFIG", native.digest(config))
    logs = {}
    for h in "LR":
        path = source / f"{h}.log"
        path.write_text(
            "Number of execution threads: 1\n"
            "Optimiser per level: AFFINE DISCRETE DISCRETE DISCRETE\n"
            "Similarity measure per level: 2 2 2 2\n"
            "Max iterations per level: 50 10 15 15\n"
            "Discrete implementation: HOCR\n"
        )
        logs[h] = native.digest(path)
    shared = dict(threads=2, threads_per_hemisphere=1, schedule=native.CONFIG)
    reference = dict(**shared, binary=native.TOOLS["msm"], libraries=native.MSM_LIBRARIES,
                     effective_config=native.digest(config), logs=logs)
    report = tmp_path / "gpu/spheres/registration_report.json"
    report.parent.mkdir(parents=True)
    report.write_text(json.dumps({"example": 1}))
    gpu = dict(**shared, registration_report=native.digest(report))
    # The full per-level FNIT schedule is tested separately in test_surface_pair.
    seen = []
    monkeypatch.setattr(msm_verify, "check_protocol", seen.append)
    msm_verify.verify_schedule(tmp_path, gpu, reference)
    assert seen == [{"example": 1}]
    path = source / "R.log"
    path.write_text(path.read_text().replace("threads: 1", "threads: 2"))
    with pytest.raises(ValueError, match="Changed newMSM"):
        msm_verify.verify_schedule(tmp_path, gpu, reference)
    logs["R"] = native.digest(path)
    with pytest.raises(ValueError, match="threads"):
        msm_verify.verify_schedule(tmp_path, gpu, reference)


def test_driver_isolates_bilateral_thread_budget(monkeypatch):
    import os
    from validation.standard.expanded.__main__ import MODULE, stage_environment

    monkeypatch.setenv("OMP_NUM_THREADS", "4")
    for module in ("surface", "msm"):
        environment = stage_environment(MODULE + module)
        assert environment["OMP_NUM_THREADS"] == "2"
        assert environment["OPENBLAS_NUM_THREADS"] == environment["MKL_NUM_THREADS"] == "1"
    assert stage_environment(MODULE + "volume") is None
    assert os.environ["OMP_NUM_THREADS"] == "4"
