"""Unit checks of validation logic only. No generated images enter a benchmark."""
from pathlib import Path

import nibabel as nib
import numpy as np
import pytest

from . import anatomy, recipes, run
from .metrics import compare
from .prepare_data import HASHES, SUBJECTS, _files


def test_inventory_and_snapshot():
    assert len(run.PUBLIC_APIS) == 39
    from .audit import READOUTS
    assert set(run.PUBLIC_APIS) == set(run.EXTRA) | {"FNIT_"+k for k in READOUTS}
    assert len(SUBJECTS) == 10 and len(HASHES) == 35
    for sub in SUBJECTS:
        assert all(v in HASHES and len(HASHES[v]) == 64 for k, v in _files(sub))


def test_absent_or_nonfinite_grid(tmp_path):
    a, b = tmp_path / "a.nii", tmp_path / "b.nii"
    x = np.arange(24, dtype=np.float32).reshape(2, 3, 4)
    nib.save(nib.Nifti1Image(x, np.eye(4)), a)
    with pytest.raises(FileNotFoundError):
        compare(a, b, "image")
    nib.save(nib.Nifti1Image(x, np.diag([1, 1.1, 1, 1])), b)
    with pytest.raises(ValueError, match="affine"):
        compare(a, b, "image")
    x[0] = np.nan
    nib.save(nib.Nifti1Image(x, np.eye(4)), b)
    with pytest.raises(ValueError, match="nonfinite"):
        compare(a, b, "image")


def test_mask_and_hungarian(tmp_path):
    a, b = tmp_path / "first.nii", tmp_path / "second.nii"
    for path, data in ((a, [0, 1, 2]), (b, [0, 1, 3])):
        nib.save(nib.Nifti1Image(np.array(data, np.uint8).reshape(3, 1, 1), np.eye(4)), path)
    assert compare(a, b, "labels")["dice"] == pytest.approx(1/3)
    assert compare(a, b, "mask")["dice"] == 1.0
    x = np.array([[1, -1, 0], [1, 1, -2]])
    np.save(tmp_path / "a", x)
    np.save(tmp_path / "b", -x[::-1])
    assert compare(tmp_path / "a.npy", tmp_path / "b.npy", "atoms")["mean_abs_r"] == pytest.approx(1)


def test_failures_are_not_speedups():
    rows = [dict(function="f", subject="s", status="paired", fnit_s=2, reference_s=6, metrics={}),
            dict(function="f", subject="t", status="failed", fnit_s=0.01)]
    result = run.summarize(rows)["f"]
    assert result["median_ratio"] == 3 and result["total"] == 2 and result["paired"] == 1
    rows[0]["separate_host"] = True
    assert "median_ratio" not in run.summarize(rows)["f"]


def test_receipt_mismatch(tmp_path):
    import json
    source = tmp_path/"sub-01"/"FNIT_SynthStrip"
    source.mkdir(parents=True)
    (source/"timing.json").write_text(json.dumps(
        dict(function="FNIT_SynthStrip", subject="sub-01", returncode=0, inputs=["wrong"])))
    with pytest.raises(ValueError, match="mismatched"):
        run.load_reference(tmp_path, {"raw_t1": __file__}, "FNIT_SynthStrip", "sub-01", tmp_path, {})


def test_topup_and_mcflirt_column_order(tmp_path):
    a, b = tmp_path/"a.txt", tmp_path/"b.txt"
    np.savetxt(a, np.zeros((2, 6)))
    np.savetxt(b, np.tile([2, 2, 2, 1, 1, 1], (2, 1)))
    assert compare(a, b, "topup_motion")["translation_mae_mm"] == 2
    assert compare(a, b, "matrix")["translation_mae_mm"] == 1


def test_eddy_motion_excludes_field_coefficients(tmp_path):
    a, b = tmp_path/"a.txt", tmp_path/"b.txt"
    np.savetxt(a, np.zeros((2, 16)))
    np.savetxt(b, np.tile([2] * 3 + [-0.25] * 3 + [100] * 10, (2, 1)))
    result = compare(a, b, "eddy_motion")
    assert result["n"] == 12
    assert result["translation_mae_mm"] == 2
    assert result["rotation_mae_rad"] == 0.25
    with pytest.raises(ValueError, match="6 columns"):
        compare(a, b, "topup_motion")
    np.savetxt(a, np.zeros((2, 6)))
    with pytest.raises(ValueError, match="16 columns"):
        compare(a, a, "eddy_motion")


def test_extra_preparation_requires_matching_shells(tmp_path):
    from .prepare_advanced_dwi import _reduced, main
    with pytest.raises(SystemExit):
        main(["--cache", str(tmp_path), "--out", str(tmp_path),
              "--reduced-eddy", "--make-correction"])
    np.savetxt(tmp_path/"bval", np.zeros(52))
    np.savetxt(tmp_path/"bvec", np.zeros((3, 52)))
    with pytest.raises(ValueError, match="Unexpected public acquisition"):
        _reduced(tmp_path, tmp_path)


def test_reference_recipe_isolation(tmp_path):
    with pytest.raises(ValueError):
        recipes._child(tmp_path, "../collision.nii")
    assert anatomy.command("FNIT_SynthSegPlus", "a", "b")[-1] == "--parc"
    assert "--keepgeom" not in anatomy.command("FNIT_SynthSeg", "a", "b")


def test_recon_recipe_selects_mesh_without_launching_reference(tmp_path, monkeypatch):
    """Check dispatch only. Do not run reconstruction or an original program."""
    from argparse import Namespace
    from fnit.recon_all import native_free
    from . import suite

    name = "FNIT_recon_all"
    spec = {
        "args": ["{raw_t1}", "{out}/case", "--device", "{device}",
                 "--weights-dir", "{data}/weights", "--assets-dir", "{data}/mesh"],
        "reference": ["recon-all", "-i", "{raw_t1}", "-sd", "{out}", "-s", "case", "-all"],
        "outputs": {"aseg": ["case/mri/aseg.mgz", "case/mri/aseg.mgz", "labels"]},
    }
    assert suite.route(name, Namespace(plans={}, groups={})) is None
    assert suite.route(name, Namespace(plans={name: spec})) == "standard"
    t1 = str(tmp_path / "t1.nii.gz")
    record, captured = {}, {}

    def capture(**options):
        captured.update(options)
        return {"page_policy": "inherited"}

    monkeypatch.setattr(native_free, "run_recon_all_python", capture)
    reference, execute, pairs = recipes.build(name, {"raw_t1": t1}, tmp_path, "cuda:2",
                                              spec, "sub-06", tmp_path, record)
    execute()
    assert captured["backend"] == "mesh" and captured["device"] == "cuda:2"
    assert captured["t1"] == Path(t1)
    assert captured["subject_dir"] == tmp_path / "candidate/case"
    assert captured["weights_dir"] == tmp_path / "weights"
    assert captured["assets_dir"] == tmp_path / "mesh"
    assert reference == ["recon-all", "-i", t1, "-sd", str(tmp_path / "reference"),
                         "-s", "case", "-all"]
    assert pairs == [("aseg", tmp_path / "candidate/case/mri/aseg.mgz",
                      tmp_path / "reference/case/mri/aseg.mgz", "labels")]


def test_external_acquisition_not_mapped_to_standard(tmp_path):
    d = tmp_path/"different-scan"
    d.mkdir()
    assert run.main(["--extras", str(d), "--device", "cpu", "--function", "FNIT_topup",
                     "--out", str(tmp_path/"result")]) == 1
    assert (tmp_path/"result"/d.name/"FNIT_topup"/"1"/"error.txt").is_file()


def test_suite_keeps_missing_api_and_group_separate(tmp_path):
    import json
    from . import suite
    folder = tmp_path/"report"
    assert suite.main(["--data", str(tmp_path), "--out", str(folder),
                       "--function", "FNIT_eddy", "FNIT_bwas"]) == 1
    report = json.loads((folder/"coverage.json").read_text())
    assert {r["status"] for r in report.values()} == {"unavailable"}
    assert "phase" in report["FNIT_eddy"]["reason"]


def test_suite_selects_special_eddy_only():
    from argparse import Namespace
    from . import suite
    args = Namespace(extras="full", eddy_subset="short", groups={}, plans={})
    assert suite.route("FNIT_eddy", args) == "eddy_subset"
    assert suite.route("FNIT_noddi", args) == "extras"
    assert suite.route("FNIT_dtifit", args) == "standard"
    assert suite.route("FNIT_bwas", args) is None
    assert sum(bool(suite.route(n, args)) for n in suite.PUBLIC_APIS) == 26


@pytest.mark.parametrize("task,flag", [
    ("FNIT_mri_robust_register", "--ordered-cpu-irls"),
    ("FNIT_WMHSynthSeg", "--wmh-fp32"),
])
def test_explicit_cuda_profile_rejects_cpu_or_wrong_task(tmp_path, task, flag):
    options = ["--data", str(tmp_path), "--out", str(tmp_path / "run"), flag]
    with pytest.raises(SystemExit):
        run.main(options + ["--function", task, "--device", "cpu"])
    with pytest.raises(SystemExit):
        run.main(options + ["--function", "FNIT_dtifit", "--device", "cuda:0"])


@pytest.mark.parametrize("host,expected", [(None, True), ("remote", True), ("local", False)])
def test_reference_host_must_match_explicitly(tmp_path, monkeypatch, host, expected):
    import json
    name = "FNIT_WMHSynthSeg"
    source = tmp_path / "sub-01" / name
    source.mkdir(parents=True)
    output = tmp_path / "output"
    output.mkdir()
    native = source / "native.nii.gz"
    native.write_bytes(b"receipt fixture")
    receipt = dict(function=name, subject="sub-01", returncode=0, seconds=1.5,
                   inputs=[anatomy.digest(__file__)], output=anatomy.digest(native),
                   argv=["mri_WMHsynthseg"], version="fixture", executable="hash")
    if host is not None:
        receipt["host"] = host
    (source / "timing.json").write_text(json.dumps(receipt))
    monkeypatch.setattr(run.platform, "node", lambda: "local")
    record = {}
    with pytest.raises((KeyError, ValueError, RuntimeError)):
        run.load_reference(tmp_path, {"raw_t1": __file__}, name, "sub-01", output, record)
    run.load_reference(tmp_path, {"raw_t1": __file__}, name, "sub-01", output, record, historical=True)
    assert record["separate_host"] is expected


def test_mixed_device_medians_rejected():
    rows = [dict(function="FNIT_SynthStrip", subject="sub-01", status="paired",
                 reference_device=kind, reference_s=2, fnit_s=1, metrics={})
            for kind in ("cuda", "cpu")]
    with pytest.raises(ValueError, match="mix"):
        run.summarize(rows)


def test_fs_auto_reference_targets_exact_gpu(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from validation.fsgpu_1213 import run as launcher
    from . import gpu_reference
    args = SimpleNamespace(data=tmp_path, device="cuda:0", timeout=500)
    monkeypatch.setenv("FREESURFER_HOME", str(tmp_path))
    monkeypatch.setattr(run.torch.cuda, "get_device_properties", lambda dev: SimpleNamespace(uuid="same"))
    monkeypatch.setattr(gpu_reference, "devices", lambda: {"6": ("H200", "GPU-same", 0, 41000)})
    called=[]
    monkeypatch.setattr(launcher, "main", called.extend)
    result = run.prepare_fs_gpu(args, "FNIT_SynthStrip", "sub-01", tmp_path)
    assert result == tmp_path/"official_gpu"
    assert called[called.index("--gpu")+1] == "6"
