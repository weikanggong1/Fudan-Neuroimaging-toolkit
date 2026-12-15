"""Anatomy provenance, complete-run publishing and explicit backend selection."""

import json
import os
from pathlib import Path

import nibabel as nib
import numpy as np
import pytest

import fnit.recon_all as reconstruction
from fnit.connectome import recon_backend as recon
from fnit.recon_all.mesh_outputs import extended_paths
from fnit.recon_all.expected_outputs import paths as expected_paths


def subject_fixture(root: Path, *, t1=None) -> Path:
    (root / "mri").mkdir(parents=True)
    (root / "surf").mkdir()
    for name in ("brain", "aparc+aseg", "ribbon"):
        nib.save(nib.MGHImage(np.ones((4, 4, 4), np.float32), np.eye(4)), root / f"mri/{name}.mgz")
    vertices = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], float)
    faces = np.array([[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]], int)
    for hemi in ("lh", "rh"):
        for kind in ("white", "pial"):
            nib.freesurfer.write_geometry(str(root / f"surf/{hemi}.{kind}"), vertices, faces)
    if t1 is not None:
        for name in extended_paths():
            path = root / name
            if not path.exists():
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(b"unit fixture only")
        digest = recon.file_fingerprint(t1)["sha256"]
        mesh = {"input_sha256": digest, "generated": list(extended_paths()),
                "all_paths_present": True, "missing": []}
        (root / "mesh_report.json").write_text(json.dumps(mesh))
        report = {
            "status": "complete", "backend": "mesh", "profile": "single-t1-mesh-261",
            "input_sha256": digest, "native_programs_used": False,
            "stage_program_boundary": {"enabled": True, "attempted_forbidden": []},
            "output_validation": {"status": "passed", "expected": 138, "present": 138, "missing": []},
            "extended_output_validation": {"status": "passed", "expected": 261, "present": 261, "missing": []},
            "mesh_validation": {"status": "passed"}, "stages": [{"name": "unit_fixture", "status": "complete"}],
            "numeric_validation": {"status": "not_run"}}
        (root / "fnit-native-free-run.json").write_text(json.dumps(report))
    return root


def raw_t1(tmp_path):
    path = tmp_path / "T1w.nii.gz"
    nib.save(nib.Nifti1Image(np.ones((4, 4, 4), np.float32), np.eye(4)), path)
    return path


def fnit_options(tmp_path):
    weights, assets = tmp_path / "weights", tmp_path / "assets"
    for directory in (weights, assets):
        directory.mkdir()
    (weights / "unit-weight").write_bytes(b"unit fixture")
    (assets / "unit-atlas").write_bytes(b"unit fixture")
    return {"weights_dir": weights, "assets_dir": assets}


@pytest.mark.parametrize("name,provided,expected", [("auto", "subject", "provided"),
    ("auto", None, "fnit"), ("fnit", None, "fnit")])
def test_explicit_backend_resolution(name, provided, expected):
    assert recon.resolve_recon_backend(name, provided) == expected


@pytest.mark.parametrize("backend,subject", [("provided", None), ("fnit", "subject"),
    ("freesurfer", "subject"), ("freesurfer", None), ("unknown", None)])
def test_backend_conflicts_rejected(backend, subject):
    with pytest.raises(ValueError):
        recon.resolve_recon_backend(backend, subject)


def test_auto_does_not_silently_use_official_when_fnit_resources_missing(tmp_path, monkeypatch):
    monkeypatch.setenv("FREESURFER_HOME", str(tmp_path))
    with pytest.raises(ValueError, match="weights_dir"):
        recon.prepare_recon_subject(raw_t1(tmp_path), tmp_path / "out", subject_name="sub-01")
    assert not (tmp_path / "out").exists()


def test_content_identity_detects_same_size_same_mtime_edit(tmp_path):
    file = tmp_path / "data"; file.write_bytes(b"first")
    before = recon.file_fingerprint(file); stat = file.stat()
    file.write_bytes(b"other"); os.utime(file, ns=(stat.st_atime_ns, stat.st_mtime_ns))
    after = recon.file_fingerprint(file)
    assert before["size"] == after["size"] and before["sha256"] != after["sha256"]


def test_supplied_subject_is_read_only_and_actual_content_hashed(tmp_path):
    subject = subject_fixture(tmp_path / "provided")
    before = {str(p): (p.stat().st_mtime_ns, p.read_bytes()) for p in subject.rglob("*") if p.is_file()}
    result = recon.prepare_recon_subject(None, tmp_path / "out", subject_name="sub-01",
                                        freesurfer_subject_dir=subject)
    after = {str(p): (p.stat().st_mtime_ns, p.read_bytes()) for p in subject.rglob("*") if p.is_file()}
    assert before == after and result.stage == "supplied"
    assert result.metadata["resolved_backend"] == "provided" and not (tmp_path / "out").exists()
    assert len(result.metadata["anatomy"]["content_sha256"]) == 64


def test_corrupt_surface_file_is_not_complete(tmp_path):
    subject = subject_fixture(tmp_path / "provided")
    (subject / "surf/lh.pial").write_bytes(b"not a surface")
    with pytest.raises((ValueError, OSError)):
        recon.inspect_recon_subject(subject)


def test_white_pial_different_vertex_correspondence_rejected(tmp_path):
    subject = subject_fixture(tmp_path / "provided")
    vertices, faces = nib.freesurfer.read_geometry(str(subject / "surf/lh.pial"))
    nib.freesurfer.write_geometry(str(subject / "surf/lh.pial"), vertices, faces[::-1])
    with pytest.raises(ValueError, match="correspondence"):
        recon.inspect_recon_subject(subject)


def test_mismatched_volume_geometry_rejected(tmp_path):
    subject = subject_fixture(tmp_path / "provided")
    affine = np.eye(4); affine[0, 3] = 3
    nib.save(nib.MGHImage(np.ones((4, 4, 4), np.float32), affine), subject / "mri/ribbon.mgz")
    with pytest.raises(ValueError, match="geometry mismatch"):
        recon.inspect_recon_subject(subject)


def test_fnit_uses_public_mesh_api_and_reuses_unchanged_result(tmp_path, monkeypatch):
    image = raw_t1(tmp_path); options = fnit_options(tmp_path); calls = []
    options.update(profile_stages=True, cuda_allocator_cache="enabled")

    def run(*, t1, subject_dir, weights_dir, assets_dir, **kwargs):
        calls.append(kwargs)
        assert t1 == image
        assert weights_dir == str(options["weights_dir"]) and assets_dir == str(options["assets_dir"])
        subject_fixture(subject_dir, t1=t1)

    monkeypatch.setattr(reconstruction, "FNIT_recon_all", run)
    first = recon.prepare_recon_subject(image, tmp_path / "out", subject_name="sub-01",
                                        recon_options=options, device="cuda:0")
    second = recon.prepare_recon_subject(image, tmp_path / "out", subject_name="sub-01",
                                         recon_options=options, device="cuda:0")
    assert first.stage == "completed" and second.stage == "skipped"
    assert calls == [dict(backend="mesh", device="cuda:0", threads=4,
                          profile_stages=True, cuda_allocator_cache="enabled")]
    assert first.metadata["identity"]["schema_version"] == 2
    assert first.metadata["identity"]["profile"] == "single-t1-mesh-261"
    assert "native_programs" not in first.metadata["identity"]
    assert first.subject_dir == second.subject_dir
    # A resource edit creates a new generation while retaining the completed old subject.
    (options["weights_dir"] / "unit-weight").write_bytes(b"edited weight")
    third = recon.prepare_recon_subject(image, tmp_path / "out", subject_name="sub-01",
                                        recon_options=options, device="cuda:0")
    assert third.stage == "completed" and first.subject_dir.exists()
    assert third.subject_dir != first.subject_dir and len(calls) == 2


def test_fnit_failed_api_never_publishes_completed_state(tmp_path, monkeypatch):
    image = raw_t1(tmp_path); options = fnit_options(tmp_path)
    def fail(*, t1, subject_dir, **kwargs):
        subject_fixture(subject_dir, t1=t1)
        raise RuntimeError("failure after output publication")
    monkeypatch.setattr(reconstruction, "FNIT_recon_all", fail)
    with pytest.raises(RuntimeError, match="failure after"):
        recon.prepare_recon_subject(image, tmp_path / "out", subject_name="sub-01", recon_options=options, device="cuda:0")
    assert not list((tmp_path / "out/anatomy/state").glob("*.json"))


def test_incomplete_fnit_report_rejected_even_when_outputs_exist(tmp_path, monkeypatch):
    image = raw_t1(tmp_path); options = fnit_options(tmp_path)
    def fake(*, t1, subject_dir, **kwargs):
        subject = subject_fixture(subject_dir, t1=t1)
        report = json.loads((subject / "fnit-native-free-run.json").read_text())
        report["mesh_validation"]["status"] = "failed"
        (subject / "fnit-native-free-run.json").write_text(json.dumps(report))
    monkeypatch.setattr(reconstruction, "FNIT_recon_all", fake)
    with pytest.raises(ValueError, match="not complete"):
        recon.prepare_recon_subject(image, tmp_path / "out", subject_name="sub-01", recon_options=options, device="cuda:0")
    assert not list((tmp_path / "out/anatomy/state").glob("*.json"))


def test_edited_output_forces_new_attempt_without_overwriting_old_subject(tmp_path, monkeypatch):
    image = raw_t1(tmp_path); options = fnit_options(tmp_path)
    monkeypatch.setattr(reconstruction, "FNIT_recon_all", lambda **kw: subject_fixture(kw["subject_dir"], t1=kw["t1"]))
    first = recon.prepare_recon_subject(image, tmp_path / "out", subject_name="sub-01", recon_options=options, device="cuda:0")
    (first.subject_dir / "stats/aseg.stats").write_bytes(b"edited")
    # Both the complete FNIT output contract and anatomy define generation identity.
    (first.subject_dir / "label/lh.aparc.annot").write_bytes(b"edited annotation")
    second = recon.prepare_recon_subject(image, tmp_path / "out", subject_name="sub-01", recon_options=options, device="cuda:0")
    assert second.stage == "completed" and second.subject_dir != first.subject_dir
    assert (first.subject_dir / "label/lh.aparc.annot").read_bytes() == b"edited annotation"


def test_input_changes_during_execution_not_published(tmp_path, monkeypatch):
    image = raw_t1(tmp_path); options = fnit_options(tmp_path)
    def fake(**kwargs):
        subject_fixture(kwargs["subject_dir"], t1=kwargs["t1"])
        image.write_bytes(b"changed input")
    monkeypatch.setattr(reconstruction, "FNIT_recon_all", fake)
    with pytest.raises(RuntimeError, match="changed during execution"):
        recon.prepare_recon_subject(image, tmp_path / "out", subject_name="sub-01", recon_options=options, device="cuda:0")
    assert not list((tmp_path / "out/anatomy/state").glob("*.json"))

@pytest.mark.parametrize("key", ["executable", "freesurfer_home", "native_bin_dir",
                                 "native_optimizations", "hemisphere_workers", "backend"])
def test_fnit_never_accepts_official_launcher_args(tmp_path, key):
    with pytest.raises(ValueError, match="unsupported fnit recon_options"):
        recon.prepare_recon_subject(raw_t1(tmp_path), tmp_path / "out", subject_name="sub-01",
                                    recon_options={key: str(tmp_path)})
    assert not (tmp_path / "out").exists()


def test_mesh_catalogue_covers_connectome_surfaces_and_anatomy():
    names = set(extended_paths())
    assert len(names) == 261
    assert set(expected_paths()) <= names
    assert set(recon.CORE_FILES) | {"mri/orig.mgz", "mri/aparc.a2009s+aseg.mgz"} <= names
    for hemi in ("lh", "rh"):
        assert {f"surf/{hemi}.sphere", f"surf/{hemi}.sphere.reg", f"label/{hemi}.aparc.annot",
                f"label/{hemi}.aparc.a2009s.annot"} <= names


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_mesh_needs_cuda_ordinal_before_staging(tmp_path, device):
    with pytest.raises(ValueError, match="explicit CUDA"):
        recon.prepare_recon_subject(raw_t1(tmp_path), tmp_path / "out", subject_name="sub-01",
                                    recon_options=fnit_options(tmp_path), device=device)
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize("change", [
    {"backend": "native"}, {"profile": "old"}, {"native_programs_used": True},
    {"stage_program_boundary": {"enabled": True, "attempted_forbidden": ["blocked"]}},
    {"extended_output_validation": {"status": "passed", "expected": 261, "present": 260, "missing": []}},
    {"stages": [{"name": "mesh_extended", "error": "stage failed"}]},
    {"input_sha256": "0" * 64},
])
def test_wrong_receipt_never_publishes_cache(tmp_path, monkeypatch, change):
    def wrong_receipt(*, t1, subject_dir, **kwargs):
        subject_fixture(subject_dir, t1=t1)
        path = subject_dir / "fnit-native-free-run.json"
        path.write_text(json.dumps({**json.loads(path.read_text()), **change}))

    monkeypatch.setattr(reconstruction, "FNIT_recon_all", wrong_receipt)
    with pytest.raises(ValueError, match="mesh report"):
        recon.prepare_recon_subject(raw_t1(tmp_path), tmp_path / "out", subject_name="sub-01",
                                    recon_options=fnit_options(tmp_path))
    assert not list((tmp_path / "out/anatomy/state").glob("*.json"))


@pytest.mark.parametrize("change", ["old_schema", "extended_output", "mesh_report"])
def test_reconstruct_if_cache_is_legacy_or_incomplete(tmp_path, monkeypatch, change):
    def reconstruct(*, t1, subject_dir, **kwargs):
        subject_fixture(subject_dir, t1=t1)

    monkeypatch.setattr(reconstruction, "FNIT_recon_all", reconstruct)
    output = tmp_path / "out"
    kwargs = dict(t1=raw_t1(tmp_path), output_dir=output, subject_name="sub-01",
                  recon_options=fnit_options(tmp_path))
    first = recon.prepare_recon_subject(**kwargs)
    if change == "old_schema":
        path, = (output / "anatomy/state").glob("*.json")
        state = json.loads(path.read_text())
        state["identity"]["schema_version"] = 1
        path.write_text(json.dumps(state))
    elif change == "extended_output":
        extra = next(name for name in extended_paths() if name not in expected_paths())
        (first.subject_dir / extra).unlink()
    else:
        (first.subject_dir / "mesh_report.json").write_text("{}")
    second = recon.prepare_recon_subject(**kwargs)
    assert second.stage == "completed" and first.subject_dir != second.subject_dir
    assert first.subject_dir.exists()


def test_public_mesh_wrapper_accepts_connectome_options(tmp_path, monkeypatch):
    from fnit.recon_all import mesh_profile

    def stage(*, t1, subject_dir, **kwargs):
        assert kwargs["device"] == "cuda:0" and kwargs["threads"] == 2
        assert kwargs["profile_stages"] and kwargs["cuda_allocator_cache"] == "auto"
        subject_fixture(subject_dir, t1=t1)
        report = json.loads((subject_dir / "fnit-native-free-run.json").read_text())
        report.pop("stage_program_boundary")  # Added by the real public API.
        return report

    monkeypatch.setattr(mesh_profile, "run_mesh_profile", stage)
    options = dict(fnit_options(tmp_path), threads=2, profile_stages=True, cuda_allocator_cache="auto")
    result = recon.prepare_recon_subject(raw_t1(tmp_path), tmp_path / "out",
                                         subject_name="sub-01", recon_options=options)
    assert result.stage == "completed"
    report = result.metadata["anatomy"]["reconstruction_report"]
    assert report["backend"] == "mesh" and report["total_seconds"] > 0


def test_provided_subject_needs_no_mesh_report_or_cuda(tmp_path):
    directory = subject_fixture(tmp_path / "supplied")
    result = recon.prepare_recon_subject(None, tmp_path / "out", subject_name="sub-01",
                                         recon_backend="provided", device="cpu",
                                         freesurfer_subject_dir=directory)
    assert result.stage == "supplied" and result.metadata["anatomy"]["reconstruction_report"] is None
    assert not (tmp_path / "out").exists()
