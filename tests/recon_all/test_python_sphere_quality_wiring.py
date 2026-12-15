"""Python候选质量门接线；真实网格回归另见带哈希报告。"""
from unittest.mock import patch

import pytest

from fnit.recon_all.mris_register_overlap import SphereOverlapQualityError
from fnit.recon_all.mris_register_run import run_register_sphere


@pytest.mark.parametrize("strict", [False, True])
def test_full_registration_forwards_quality_policy(tmp_path, strict):
    inputs = {}
    for name in ("sphere", "smoothwm", "sulc", "atlas"):
        inputs[name] = tmp_path / name
        inputs[name].write_bytes(name.encode())
    output = tmp_path / "sphere.reg"

    def sulc_stage(sphere, smoothwm, sulc, atlas, seed, **kwargs):
        seed.write_bytes(b"same-seed")
        return {"last_iteration": 219, "output": str(seed)}

    def smooth_stage(sphere, smoothwm, seed, atlas, target, **kwargs):
        assert kwargs["require_unfolded"] is strict
        assert kwargs["overlap_diagnostics"] is True
        assert kwargs["seed_iteration"] == 219
        target.write_bytes(b"same-geometry")
        return {"sulc_seed": str(seed), "overlap_diagnostics": {"quality_status": "passed"}}

    with patch("fnit.recon_all.mris_register_run.run_register_sulc", side_effect=sulc_stage), \
         patch("fnit.recon_all.mris_register_run.run_register_smoothwm", side_effect=smooth_stage):
        result = run_register_sphere(**inputs, output=output, require_unfolded=strict,
                                     overlap_diagnostics=True)
    assert result["require_unfolded"] is strict
    assert result["smoothwm_pass"]["overlap_diagnostics"]["quality_status"] == "passed"


def test_registration_quality_failure_preserves_diagnostics_and_removes_seed(tmp_path):
    inputs = {}
    for name in ("sphere", "smoothwm", "sulc", "atlas"):
        inputs[name] = tmp_path / name
        inputs[name].write_bytes(name.encode())
    output = tmp_path / "sphere.reg"
    quality = {"final_negative_float32": 7507, "final_negative_double": 7507,
               "stop_reason": "source_niterations_limit"}

    def sulc_stage(sphere, smoothwm, sulc, atlas, seed, **kwargs):
        seed.write_bytes(b"same-seed")
        return {"last_iteration": 219}

    def reject(*args, **kwargs):
        assert kwargs["require_unfolded"] is True
        raise SphereOverlapQualityError(quality)

    with patch("fnit.recon_all.mris_register_run.run_register_sulc", side_effect=sulc_stage), \
         patch("fnit.recon_all.mris_register_run.run_register_smoothwm", side_effect=reject):
        with pytest.raises(SphereOverlapQualityError) as error:
            run_register_sphere(**inputs, output=output, require_unfolded=True)
    assert error.value.diagnostics == quality
    assert not output.exists()
    assert not list(tmp_path.glob("fnit-sphere-reg-*"))
