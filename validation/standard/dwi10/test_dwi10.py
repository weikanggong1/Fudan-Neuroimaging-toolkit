"""Protocol and failure-mode checks. No simulated images or benchmark timings."""
import argparse
from pathlib import Path
import sys

import pytest

from . import run, verify


def test_manifest_is_the_fixed_ten():
    manifest = verify.read(verify.MANIFEST)
    assert (manifest["dataset"], manifest["version"], manifest["license"]) == ("ds003138", "1.0.1", "CC0")
    assert len(set(manifest["subjects"])) == len(manifest["subjects"]) == 10
    for subject in manifest["subjects"]:
        inputs = [r for r in manifest["files"] if r["path"].startswith(subject + "/ses-1/")
                  and "/anat/" not in r["path"]]
        assert len(inputs) == 18


def test_case_one_is_fresh_unless_explicitly_reused(tmp_path):
    args = argparse.Namespace(manifest=verify.read(verify.MANIFEST), previous=None, runs=tmp_path)
    source, out, ref = verify.locations(args, 1, "eddy")
    assert source.parent == tmp_path / "input"
    assert out == tmp_path / "eddy_gpu/1"
    assert ref == tmp_path / "eddy_cuda/1"


def test_no_silent_completion(tmp_path, monkeypatch):
    out = tmp_path / "summary"
    monkeypatch.setattr(sys, "argv", ["verify", "--runs", str(tmp_path), "--out", str(out),
                                      "--tasks", "eddy", "--cases", "1", "10"])
    with pytest.raises(SystemExit, match="Partial set"):
        verify.main()
    result = verify.read(out / "verified.json")
    assert result["verified"] == 0 and result["expected"] == 2
    assert not result["complete"] and not result["full_cohort"]


@pytest.mark.parametrize("selection", [["--cases", "1", "1"], ["--tasks", "noddi", "noddi"],
                                       ["--cases", "0"], ["--tasks", "NODDI"]])
def test_invalid_selection(selection):
    parser = argparse.ArgumentParser()
    verify.selection_options(parser)
    with pytest.raises(SystemExit):
        verify.validate_selection(parser.parse_args(selection), parser)


def test_noddi_uses_one_gpu_fit_and_no_cpu_eddy(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(run, "child", lambda module, options, threads, gpu=None:
                        calls.append((module, options, threads, gpu)))
    run.execute(argparse.Namespace(runs=tmp_path, gpu=3, tasks=["noddi"]), 10)
    assert [m for m, *_ in calls].count(run.EDDY + "measure") == 1
    assert not any(m == run.EDDY + "reference" for m, *_ in calls)
    assert [gpu for *_, gpu in calls if gpu is not None] == [3, 3]
    assert any(opts[-1] == "correct" for _, opts, *_ in calls)
    assert any(opts[-1] == "reference" for _, opts, *_ in calls)


def test_eddy_runs_both_on_the_reserved_gpu(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(run, "child", lambda module, options, threads, gpu=None:
                        calls.append((module, options, threads, gpu)))
    run.execute(argparse.Namespace(runs=tmp_path, gpu=3, tasks=["eddy"]), 2)
    assert calls[-1] == (run.EDDY + "reference",
                        ["--data", calls[-2][1][1], "--out", tmp_path / "eddy_cuda/2"], 1, 3)
    assert calls[-2][0] == run.EDDY + "measure" and calls[-2][3] == 3


def test_historical_eddy_uses_52_frames_and_native_cpu():
    prior = verify.read(verify.EPATH / "full52.json")
    inputs = verify.read(verify.V / "standard/advanced_dwi.public.json")["inputs"]
    assert all(inputs[name] == sha for name, sha in prior["meta"]["inputs"].items())
    assert prior["default"]["image"]["shape"] == [120, 120, 68, 52]
    assert prior["meta"]["output_fov"] == "fsl_cuda" and not prior["meta"]["topup"]
    assert "--nthr=8" in prior["fsl"]["options"] and "--niter=2" in prior["fsl"]["options"]


def test_digest_gate_on_real_published_input(tmp_path):
    filename = verify.MANIFEST.name
    (tmp_path / filename).symlink_to(verify.MANIFEST)
    actual = verify.binding(tmp_path, [filename])
    assert verify.metric_equal(actual, {filename: verify.digest(verify.MANIFEST)})
    assert not verify.metric_equal(actual, {filename: verify.digest(Path(__file__))})
