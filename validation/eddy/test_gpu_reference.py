"""Fail closed when a wrapper, wrong build, or absent GPU observation is supplied."""
import importlib
from pathlib import Path
import sys

import pytest

from validation.eddy.gpu_reference import CUDA_SHA256, check_device, run_cuda

driver = importlib.import_module("validation.eddy.optimizations.20261213_h200.reference")


@pytest.mark.parametrize("binary", ["eddy", "eddy_cpu"])
def test_never_accept_a_wrapper_or_cpu(binary, tmp_path):
    with pytest.raises(ValueError, match="direct"):
        run_cuda([binary, "diffusion"], tmp_path, {}, 1)


def test_missing_binary_is_not_a_fallback(tmp_path, monkeypatch):
    monkeypatch.setenv("PATH", str(tmp_path))
    with pytest.raises(ValueError, match="verified"):
        run_cuda(["eddy_cuda", "diffusion"], tmp_path, {}, 1)


def test_executable_digest_without_cuda_evidence_fails():
    with pytest.raises(ValueError, match="receipt"):
        check_device(dict(reference="eddy_cuda", executable=CUDA_SHA256,
                          FSLOUTPUTTYPE="NIFTI", command=["eddy_cuda", "diffusion"]))


def test_cuda_requires_a_single_host_thread(monkeypatch, tmp_path):
    dest = tmp_path / "reference"
    monkeypatch.setattr(sys, "argv", [str(Path(driver.__file__)), "--data", str(tmp_path),
                                      "--out", str(dest), "--threads", "2"])
    with pytest.raises(SystemExit):
        driver.main()
    assert not dest.exists()
