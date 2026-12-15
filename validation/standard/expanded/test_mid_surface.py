"""Only exercise the read-only guard and numerical metrics, not a cohort benchmark."""

import os
import shutil
import subprocess
import sys

import numpy as np
import pytest

from validation.standard.expanded import check_mid_surface as audit


def test_per_vertex_error_and_pooled_units():
    white = np.zeros((2, 3))
    pial = np.array([[2, 2, 2], [4, 4, 4]])
    graymid = np.array([[1, 1, 1], [2, 5, 6]])
    d = audit.midpoint_error(white, pial, graymid)
    assert np.array_equal(d, [0, 5])
    assert audit.distances(d) == {
        "vertices": 2,
        "unequal": 1,
        "rms_mm": np.sqrt(12.5),
        "maximum_mm": 5,
        "p95_mm": 4.75,
    }
    with pytest.raises(ValueError, match="identical"):
        audit.midpoint_error(white, pial, graymid[:1])


@pytest.mark.parametrize("invalid", [[], [np.nan], [[1]], [np.inf]])
def test_reject_unusable_errors(invalid):
    with pytest.raises(ValueError, match="finite"):
        audit.distances(invalid)


def test_block_external_discovery_and_restore_path(monkeypatch):
    monkeypatch.setenv("PATH", "saved")
    monkeypatch.setenv("FS_LICENSE", "unused")
    with pytest.raises(RuntimeError, match="which"), audit.isolated():
        assert os.environ["PATH"] == "" and "FS_LICENSE" not in os.environ
        shutil.which("mris_expand")
    assert os.environ["PATH"] == "saved" and os.environ["FS_LICENSE"] == "unused"


def test_block_launch_and_disallow_swallowing():
    with (
        pytest.raises(RuntimeError, match="blocked operations"),
        audit.isolated(),
        pytest.raises(RuntimeError, match="subprocess.Popen"),
    ):
        subprocess.run([sys.executable, "-V"], check=True)


def test_no_write_or_license_read(tmp_path):
    with pytest.raises(RuntimeError, match="licence read"), audit.isolated():
        (tmp_path / "license.txt").read_bytes()
    with pytest.raises(RuntimeError, match="write"), audit.isolated():
        (tmp_path / "result").write_bytes(b"bad")
    assert not list(tmp_path.iterdir())
