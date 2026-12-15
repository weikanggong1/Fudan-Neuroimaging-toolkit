"""Public mesh-only dispatch and external program guard regression checks."""
from pathlib import Path
import sys
import subprocess
import json

import pytest

from fnit.recon_all import FNIT_recon_all, run_recon_all_python_batch
from fnit.recon_all.execution_recipe import original_stage_guard


@pytest.mark.parametrize("name", [
    "fnit_n4_itk", "mri_em_register", "mri_segment", "mris_fix_topology_fnit",
    "mris_remesh", "mris_remove_intersection", "mris_inflate", "mris_place_surface",
    "mris_place_surface_white_fast", "mrisp_paint", "mri_label2vol", "mris_expand", "recon-all",
])
def test_no_original_program(name):
    with original_stage_guard(enabled=True) as events:
        # Simulate only the CPython audit event. No executable is started.
        with pytest.raises(RuntimeError, match="forbids original"):
            sys.audit("subprocess.Popen", "/fixture/" + name, [name], None, None)
    assert events["attempted_forbidden"] == [name]


@pytest.mark.parametrize("backend", ["native", "python"])
def test_removed_profile_never_starts(tmp_path, backend):
    with pytest.raises(ValueError, match="mesh"):
        FNIT_recon_all(tmp_path, tmp_path, tmp_path, tmp_path, backend=backend)
    with pytest.raises(ValueError, match="mesh"):
        run_recon_all_python_batch([], tmp_path, tmp_path, backend=backend)
    assert not list(tmp_path.iterdir())


def test_batch_dispatch(tmp_path, monkeypatch):
    t1 = tmp_path / "input.nii"
    t1.write_bytes(b"input")
    jobs = [dict(t1=t1, subject_dir=tmp_path / str(i)) for i in range(3)]

    def worker(cmd, **kwargs):
        assert cmd[0:3] == [sys.executable, "-m", "fnit.recon_all.native_free"]
        assert cmd[cmd.index("--backend") + 1] == "mesh" and "--native-bin-dir" not in cmd
        output = Path(cmd[4])
        output.mkdir()
        row = dict(index=int(output.name), device=cmd[cmd.index("--device") + 1])
        (output / "fnit-native-free-run.json").write_text(json.dumps(row))
        return subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr(subprocess, "run", worker)
    results = run_recon_all_python_batch(jobs, tmp_path, tmp_path, devices=("cuda:1", "cuda:0"))
    assert [r["index"] for r in results] == [0, 1, 2]
    assert [r["device"] for r in results] == ["cuda:1", "cuda:0", "cuda:1"]
