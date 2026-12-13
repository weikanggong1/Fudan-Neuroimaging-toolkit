import numpy as np
import pytest

from .__main__ import commands
from .audit_pairs import equivalent
from .mmorf_native import halves


def test_stage_plan(tmp_path):
    paths = {
        name: str(tmp_path / name)
        for name in ("data", "gm", "refmask", "weights", "fsl", "fast", "fsenv")
    }
    gpu, native, score = commands("FNIT_fslvbm", paths, tmp_path, ["sub-01"])
    assert gpu[0].endswith(".vbm") and native[0].endswith(".vbm_native")
    assert native[native.index("--out") + 1] == score[score.index("--reference") + 1]
    assert gpu[gpu.index("--out") + 1] == score[score.index("--candidate") + 1]
    assert "--fsenv" not in gpu and "--weights" not in native
    assert all("sub-01" in stage for stage in [gpu, native, score])


def test_reject_invalid_pair():
    assert not equivalent({"r": 0.9}, {"r": 0.99})
    assert not equivalent({"r": float("nan")}, {"r": float("nan")})
    assert not equivalent({"shape": [1, 2]}, {"shape": [2, 1]})


def test_incomplete_protocols(tmp_path):
    with pytest.raises(ValueError, match="posterior"):
        list(commands("FNIT_probtrackx2", {}, tmp_path, ["sub-01"]))
    with pytest.raises(ValueError, match="independent"):
        halves(np.zeros(10), np.zeros((3, 10)))


def test_bwas_fixed_group(tmp_path):
    a, b = commands("FNIT_bwas", {"abide": "abide", "bwas_cpu": "BWAS_cpu.py"}, tmp_path, [])
    assert "--subject" not in a
    assert b[b.index("--fnit-result") + 1] == a[a.index("--out") + 1] / "candidate"
