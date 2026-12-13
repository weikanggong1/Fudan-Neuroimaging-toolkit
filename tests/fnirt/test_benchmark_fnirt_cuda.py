"""CPU checks for benchmark scoring, process invocation and output protection."""

import importlib.util
import json
import os
from pathlib import Path
import sys

import nibabel as nib
import numpy as np
import pytest

from fnit.fnirt import load_fsl_coefficients, make_fsl_coefficient_image
from fnit.fnirt.spline import fsl_control_shape


@pytest.fixture
def tool():
    path = Path(__file__).resolve().parents[2] / "tools/benchmark_fnirt_cuda.py"
    spec = importlib.util.spec_from_file_location("benchmark_fnirt_cuda", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _coefficients(affine, offset=0.):
    shape, spacing = (7, 8, 9), (2, 2, 2)
    values = np.zeros((*fsl_control_shape(shape, spacing), 3), np.float32)
    values[..., 1] = offset
    image = make_fsl_coefficient_image(values, shape, (2., 2., 2.), spacing, affine)
    return load_fsl_coefficients(image)


def test_rms_includes_inverse_affine_and_displacement(tool):
    shifted = np.eye(4)
    shifted[1, 3] = 3.
    native = _coefficients(np.eye(4))
    assert tool.warp_rms_mm(_coefficients(shifted), native) == pytest.approx(3.)
    assert tool.warp_rms_mm(_coefficients(shifted, 2.), native) == pytest.approx(1.)


def test_scores_and_grid_validation(tool, tmp_path):
    ref = nib.Nifti1Image(np.ones((7, 8, 9), np.float32), np.diag([2., 2., 2., 1.]))
    paths = {k: tmp_path/f"{k}.nii" for k in tool.OUTPUTS}
    nib.save(_coefficients(np.eye(4)).image, paths["cout"])
    nib.save(ref, paths["jout"])
    values = np.arange(504, dtype=np.float32).reshape(ref.shape)
    nib.save(nib.Nifti1Image(values, ref.affine), paths["iout"])
    native = tool.read_outputs(paths, ref)
    jac = np.ones_like(values)
    jac[0, 0, :2] = (-1., 0.)
    paths["jout"] = tmp_path/"candidate_jac.nii"
    nib.save(nib.Nifti1Image(jac, ref.affine), paths["jout"])
    scores = tool.compare(paths, ref, native, True)
    assert scores["iout"]["r"] == pytest.approx(1.)
    assert scores["jout"]["nonpositive_fnit"] == 2
    assert scores["jout"]["nonpositive_fsl"] == 0
    assert scores["jout"]["mae"] == pytest.approx(3/504)
    assert scores["jout"]["r"] is None
    assert scores["warp_rms_mm"] == 0.
    with pytest.raises(ValueError, match="网格"):
        tool.read_outputs(paths, nib.Nifti1Image(jac, np.eye(4)))


def test_output_dir_is_exclusive_and_native_paths_are_read_only(tool, tmp_path):
    source = tmp_path/"source.nii"
    source.write_bytes(b"unaltered")
    args = [f"--{name}={source}" for name in ("moving", "ref", *tool.OUTPUTS)]
    args += ["--work-dir", str(tmp_path/"run"), "--fsl-seconds", "3", "4"]
    options = tool.parse_args(args)
    assert options.process_cache == "inherit"
    assert tool.process_environment(tmp_path, "inherit") is None
    cmd = tool.command(options, {k: options.work_dir/f"{k}.nii" for k in tool.OUTPUTS})
    assert cmd[:3] == [sys.executable, "-m", "fnit.fnirt"]
    assert "--overwrite" not in cmd and f"--iout={source}" not in cmd
    for extra in (["--config", "gm"], ["--repeats", "0"], ["--fsl-seconds", "nan"],
                  ["--empty-caches", "--fresh-gpu-cache"]):
        with pytest.raises(SystemExit):
            tool.parse_args(args+extra)
    options.work_dir.mkdir()
    with pytest.raises(SystemExit):
        tool.main(args)
    assert source.read_bytes() == b"unaltered"


@pytest.mark.parametrize("option,mode", [("--empty-caches", "all"), ("--fresh-gpu-cache", "site")])
def test_each_cli_uses_new_cache_directories(tool, tmp_path, monkeypatch, option, mode):
    old = tmp_path / "old"
    old.mkdir()
    source = old / "keep.nii"
    source.write_bytes(b"existing")
    keys = ("CUDA_CACHE_PATH", "TRITON_CACHE_DIR", "NUMBA_CACHE_DIR",
            "TORCH_EXTENSIONS_DIR", "TORCHINDUCTOR_CACHE_DIR", "PYTHONPYCACHEPREFIX")
    for key in keys:
        monkeypatch.setenv(key, str(old))
    monkeypatch.setenv("PYTHONDONTWRITEBYTECODE", "1")
    original = dict(os.environ)
    args = [f"--{name}={source}" for name in ("moving", "ref", *tool.OUTPUTS)]
    options = tool.parse_args(args + ["--work-dir", str(tmp_path/"run"), "--fsl-seconds", "3", option])

    # A real Python child exercises startup and bytecode flags without a GPU.
    script = ("import json, os, sys\n"
              "print(json.dumps([sys.pycache_prefix, sys.dont_write_bytecode, "
              "{k: os.getenv(k) for k in sys.argv[1:]}]))")
    monkeypatch.setattr(tool, "command", lambda *_: [sys.executable, "-S", "-c", script, *keys])
    for i in (1, 2):
        directory = tmp_path / f"process_{i:02d}"
        record, _ = tool.measure(options, directory, True)
        assert record["cache"] == mode and record["seconds"] > 0
        prefix, disabled, env = json.loads((directory/"process.log").read_text())
        assert disabled == (mode == "site")
        assert prefix == env["PYTHONPYCACHEPREFIX"]
        for key in keys:
            if mode == "site" and key == "PYTHONPYCACHEPREFIX":
                assert env[key] is None
                continue
            cache = Path(env[key])
            assert cache == directory.resolve()/"empty"/key and cache.is_dir()
            if key != "PYTHONPYCACHEPREFIX":
                assert not list(cache.iterdir())
                (cache/"marker").touch()
        assert dict(os.environ) == original
    assert list(old.iterdir()) == [source]
    assert source.read_bytes() == b"existing"


def test_pcg_counts_include_both_passes(tool):
    qc = {"levels": [{"pcg": [{"iterations": 2}, {"iterations": 3}]}, {"pcg": []}]}
    assert tool.pcg_counts(qc) == dict(pcg_steps=[5, 0], reciprocal_pcg_steps=[], pcg_steps_total=5)
    qc["reciprocal_levels"] = [{"pcg": [{"iterations": 7}]}, {"pcg": [{"iterations": 4}]}]
    assert tool.pcg_counts(qc) == dict(pcg_steps=[5, 0], reciprocal_pcg_steps=[7, 4], pcg_steps_total=16)
