"""重建路由与文件契约回归；网格重建被 mock，这些小 fixture 不是 benchmark。"""

import hashlib
import json
from pathlib import Path
import stat
import zipfile

import nibabel as nib
from nibabel.freesurfer import io as fsio
import numpy as np
import pytest

from fnit.fmri import surface_reconstruction as adapter


def _source(tmp_path, *, dtype=np.float32, units=True, scaled=False):
    values = np.arange(64).reshape(4, 4, 4).astype(dtype)
    image = nib.Nifti1Image(values, np.diag([1, 1, 1, 1]))
    image.set_sform(image.affine, code=1)
    if units:
        image.header.set_xyzt_units("mm", "sec")
    if scaled:
        image.header.set_slope_inter(2, 3)
    path = tmp_path / "raw T1w.nii.gz"
    nib.save(image, path)
    return path


def _subject(path, source, *, middle=False):
    path = Path(path)
    (path / "mri/orig").mkdir(parents=True)
    (path / "surf").mkdir()
    image = nib.load(source)
    for name in ("mri/orig.mgz", "mri/orig/001.mgz"):
        nib.save(nib.MGHImage(np.asarray(image.dataobj, dtype=np.float32), image.affine), path / name)
    vertices = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype=np.float32)
    faces = np.array([[0, 1, 2]], dtype=np.int32)
    for hemi in ("lh", "rh"):
        for name in ("white", "pial", "sphere", "sphere.reg"):
            fsio.write_geometry(path / "surf" / f"{hemi}.{name}", vertices + [0, 0, name == "pial"], faces)
        for name in ("thickness", "sulc"):
            fsio.write_morph_data(path / "surf" / f"{hemi}.{name}", np.ones(3, dtype=np.float32))
        if middle:
            fsio.write_geometry(path / "surf" / f"{hemi}.graymid", vertices + [0, 0, 0.5], faces)
    return path


def _tree_hash(path):
    return {p.relative_to(path).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in path.rglob("*") if p.is_file()}


@pytest.fixture
def middle(tmp_path):
    paths = (tmp_path / "lh.midthickness", tmp_path / "rh.graymid")
    vertices = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype=np.float32)
    for index, path in enumerate(paths):
        fsio.write_geometry(path, vertices + [0.003, 0.005, 0.41 + index * 0.02], np.array([[0, 1, 2]]))
    return paths


def test_provided_complete_is_read_only_and_needs_no_program(tmp_path, monkeypatch):
    source = _source(tmp_path)
    subject = _subject(tmp_path / "original", source, middle=True)
    before = _tree_hash(subject)
    monkeypatch.setattr("shutil.which", lambda *args: pytest.fail("unexpected program lookup"))
    result = adapter.prepare_surface_reconstruction(source, tmp_path / "work", recon_all=subject)
    assert result.backend == "provided" and result.reused
    assert result.subject_dir == subject and result.source_t1w == source
    assert not (tmp_path / "work").exists()
    assert _tree_hash(subject) == before
    assert result.metadata["commands"] == []


def test_missing_middle_preserves_precomputed_coordinates_in_owned_copy(tmp_path, middle):
    source = _source(tmp_path)
    original = _subject(tmp_path / "provided", source)
    before = _tree_hash(original)
    output = tmp_path / "derivatives"
    result = adapter.prepare_surface_reconstruction(
        source, tmp_path, recon_all=original, output_dir=output, options={"middle_surfaces": middle})
    assert result.subject_dir == output / "subject"
    assert not result.reused and _tree_hash(original) == before
    assert not result.metadata["commands"] and result.metadata["status"] == "complete"
    for hemi, path in zip(("lh", "rh"), middle):
        assert (result.subject_dir / "surf" / f"{hemi}.graymid").read_bytes() == path.read_bytes()
        assert result.metadata["request"]["middle_sha256"][hemi] == adapter._sha256(path)


@pytest.mark.parametrize("kind", ["directory", "zip", "fnit"])
def test_missing_middle_stops_before_compute_or_approximation(tmp_path, monkeypatch, kind):
    source = _source(tmp_path)
    original = _subject(tmp_path / "provided", source)
    if kind == "zip":
        original = _zip_subject(tmp_path / "subject.zip", original)
    if kind == "fnit":
        original = None
    monkeypatch.setattr(adapter, "_run_fnit", lambda **kwargs: pytest.fail("should not reconstruct"))
    with pytest.raises(FileNotFoundError, match="middle_surfaces"):
        adapter.prepare_surface_reconstruction(source, tmp_path / "work", recon_all=original)
    assert not (tmp_path / "work").exists()


def test_partial_middle_keeps_matching_side_and_rejects_conflicts(tmp_path, middle):
    source = _source(tmp_path)
    original = _subject(tmp_path / "provided", source)
    left = original / "surf/lh.midthickness"
    left.write_bytes(middle[0].read_bytes())
    options = {"middle_surfaces": middle}
    result = adapter.prepare_surface_reconstruction(source, tmp_path, recon_all=original, options=options)
    assert not (result.subject_dir / "surf/lh.graymid").exists()
    assert (result.subject_dir / "surf/lh.midthickness").read_bytes() == left.read_bytes()
    assert (result.subject_dir / "surf/rh.graymid").read_bytes() == middle[1].read_bytes()
    left.write_bytes(middle[1].read_bytes())
    with pytest.raises(ValueError, match="conflicts"):
        adapter.prepare_surface_reconstruction(source, tmp_path, recon_all=original, options=options)
    assert not (original / "surf/rh.graymid").exists()


def test_middle_pair_requires_valid_separate_files_in_hemisphere_order(tmp_path, middle):
    source = _source(tmp_path)
    for bad in (middle[:1], middle[::-1], middle[0], [middle[0]] * 2, [middle[0], None]):
        with pytest.raises(ValueError, match="middle_surfaces"):
            adapter.prepare_surface_reconstruction(source, tmp_path, options={"middle_surfaces": bad})
    with pytest.raises(FileNotFoundError):
        adapter.prepare_surface_reconstruction(
            source, tmp_path, options={"middle_surfaces": [middle[0], tmp_path / "missing"]})
    vertices, faces = fsio.read_geometry(middle[1])
    vertices[0, 2] = np.nan
    fsio.write_geometry(middle[1], vertices, faces)
    with pytest.raises(ValueError, match="invalid rh"):
        adapter.prepare_surface_reconstruction(source, tmp_path, options={"middle_surfaces": middle})


def _zip_subject(path, subject, *, prefix="FreeSurfer/"):
    with zipfile.ZipFile(path, "w") as archive:
        for file in subject.rglob("*"):
            if file.is_file():
                archive.write(file, prefix + file.relative_to(subject).as_posix())
    return path


def test_zip_uses_middle_pair_and_preserves_archive(tmp_path, middle):
    source = _source(tmp_path)
    original = _subject(tmp_path / "provided", source)
    archive = _zip_subject(tmp_path / "recon.zip", original)
    digest = adapter._sha256(archive)
    result = adapter.prepare_surface_reconstruction(
        source, tmp_path / "work", recon_all=archive, options={"middle_surfaces": middle})
    assert result.backend == "provided" and not result.reused
    assert not result.metadata["commands"] and adapter._sha256(archive) == digest
    assert not (original / "surf/lh.graymid").exists()


def test_zip_with_middle_needs_no_program(tmp_path, monkeypatch):
    source = _source(tmp_path)
    original = _subject(tmp_path / "provided", source, middle=True)
    archive = _zip_subject(tmp_path / "recon.zip", original, prefix="subject-a/")
    monkeypatch.setattr("shutil.which", lambda *args: pytest.fail("unexpected program lookup"))
    result = adapter.prepare_surface_reconstruction(source, tmp_path / "work", recon_all=archive)
    assert result.metadata["commands"] == []
    second = adapter.prepare_surface_reconstruction(source, tmp_path / "work", recon_all=archive)
    assert second.reused


@pytest.mark.parametrize("bad_name", ["../outside", "/absolute", "C:/escape", "dir\\escape", "."])
def test_zip_rejects_unsafe_members_before_creating_outputs(tmp_path, bad_name):
    source = _source(tmp_path)
    archive = tmp_path / "unsafe.zip"
    with zipfile.ZipFile(archive, "w") as writer:
        writer.writestr(bad_name, "unsafe")
    with pytest.raises(ValueError, match="unsafe"):
        adapter.prepare_surface_reconstruction(source, tmp_path / "work", recon_all=archive)
    assert not (tmp_path / "work").exists()


def test_zip_rejects_symlink_and_multiple_subjects(tmp_path):
    source = _source(tmp_path)
    archive = tmp_path / "symlink.zip"
    info = zipfile.ZipInfo("linked")
    info.create_system = 3
    info.external_attr = (stat.S_IFLNK | 0o777) << 16
    with zipfile.ZipFile(archive, "w") as writer:
        writer.writestr(info, "../other")
    with pytest.raises(ValueError, match="unsafe"):
        adapter.prepare_surface_reconstruction(source, tmp_path / "work", recon_all=archive)
    subject = _subject(tmp_path / "provided", source)
    archive = _zip_subject(tmp_path / "ambiguous.zip", subject, prefix="a/")
    with zipfile.ZipFile(archive, "a") as writer:
        for file in subject.rglob("*"):
            if file.is_file():
                writer.write(file, "b/" + file.relative_to(subject).as_posix())
    with pytest.raises(ValueError, match="exactly one"):
        adapter.prepare_surface_reconstruction(source, tmp_path / "work", recon_all=archive)


def test_fnit_reuses_api_and_converts_scaled_integer_input_without_resampling(tmp_path, middle, monkeypatch):
    source = _source(tmp_path, dtype=np.int16, units=False, scaled=True)
    source_sha = adapter._sha256(source)
    weights, assets = tmp_path / "weights", tmp_path / "assets"
    weights.mkdir()
    assets.mkdir()
    (weights / "synthstrip.1.pt").write_bytes(b"mock weight resolver; no model execution")
    monkeypatch.setenv("FNIT_WEIGHTS", str(weights))
    monkeypatch.setenv("FNIT_ASSETS", str(assets))
    monkeypatch.setattr(adapter, "_fnit_resource_fingerprint", lambda *args: {"fixture": "mock heavy model validation"})
    calls = []

    def run_fnit(**kwargs):
        calls.append(kwargs)
        image = nib.load(kwargs["t1"])
        assert isinstance(image, nib.Nifti1Image) and image.get_data_dtype() == np.dtype("float32")
        assert image.header.get_xyzt_units() == ("mm", "sec") and image.header["sform_code"] != 0
        np.testing.assert_array_equal(np.asarray(image.dataobj), np.asarray(nib.load(source).dataobj, dtype=np.float32))
        np.testing.assert_array_equal(image.affine, nib.load(source).affine)
        _subject(kwargs["subject_dir"], kwargs["t1"])
        return {"status": "complete", "stages": [], "outputs": {}}

    import fnit.recon_all
    monkeypatch.setattr(fnit.recon_all, "FNIT_recon_all", run_fnit)
    result = adapter.prepare_surface_reconstruction(
        source, tmp_path / "work", device="cuda:0", options={"threads": 2, "profile_stages": True, "middle_surfaces": middle})
    assert result.backend == "fnit" and result.source_t1w == source
    assert calls[0]["device"] == "cuda:0" and calls[0]["threads"] == 2 and calls[0]["profile_stages"]
    assert calls[0]["subject_dir"] == result.subject_dir and calls[0]["weights_dir"] == weights
    assert calls[0]["assets_dir"] == assets and calls[0]["t1"] != source
    assert adapter._sha256(source) == source_sha
    assert result.metadata["input_preparation"]["converted"]
    assert calls[0]["backend"] == "mesh" and "middle_surfaces" not in calls[0]


@pytest.mark.parametrize("key", ["t1", "subject_dir", "device", "arbitrary_flag", "native_bin_dir",
                                 "mris_expand_command", "native_optimizations", "fs_license", "hemisphere_workers"])
def test_options_cannot_override_locked_inputs(tmp_path, key):
    source = _source(tmp_path)
    with pytest.raises(ValueError, match="unsupported"):
        adapter.prepare_surface_reconstruction(source, tmp_path, options={key: "/other"})


def test_official_reconstruction_is_rejected_before_output(tmp_path):
    source = _source(tmp_path)
    with pytest.raises(ValueError, match="backend"):
        adapter.prepare_surface_reconstruction(source, tmp_path / "work", backend="freesurfer")
    assert not (tmp_path / "work").exists()


def test_mesh_cache_verifies_extended_outputs(tmp_path, middle, monkeypatch):
    source = _source(tmp_path)

    def run(**kwargs):
        subject = kwargs["subject_dir"]
        _subject(subject, source)
        extra = subject / "surf/extra"
        extra.write_bytes(b"extended")
        return {"status": "complete", "extended_outputs": {"surf/extra": str(extra)}}

    monkeypatch.setattr(adapter, "_run_fnit", run)
    monkeypatch.setattr(adapter, "_fnit_resource_fingerprint", lambda *args: {})
    options = {"weights_dir": tmp_path, "assets_dir": tmp_path, "middle_surfaces": middle}
    first = adapter.prepare_surface_reconstruction(source, tmp_path, options=options)
    assert adapter.prepare_surface_reconstruction(source, tmp_path, options=options).reused
    extra = first.subject_dir / "surf/extra"
    extra.write_bytes(b"corrupt")
    assert not adapter.prepare_surface_reconstruction(source, tmp_path, options=options).reused
    assert extra.read_bytes() == b"extended"


def test_pial_internal_links_reuse_the_complete_adapter_cache(tmp_path, middle, monkeypatch):
    source = _source(tmp_path)
    source_sha = adapter._sha256(source)

    def run(**kwargs):
        subject = kwargs["subject_dir"]
        _subject(subject, source)
        for hemi in ("lh", "rh"):
            pial = subject / "surf" / f"{hemi}.pial"
            target = pial.with_name(f"{hemi}.pial.T1")
            pial.rename(target)
            pial.symlink_to(target.name)
        return {"status": "complete", "stages": [], "outputs": {}}

    monkeypatch.setattr(adapter, "_run_fnit", run)
    monkeypatch.setattr(adapter, "_fnit_resource_fingerprint", lambda *args: {})
    kwargs = {"backend": "fnit", "options": {"weights_dir": tmp_path, "assets_dir": tmp_path, "middle_surfaces": middle}}
    first = adapter.prepare_surface_reconstruction(source, tmp_path / "work", **kwargs)
    before = _tree_hash(first.subject_dir)
    monkeypatch.setattr(adapter, "_run_fnit", lambda **kwargs: pytest.fail("cache missed"))
    second = adapter.prepare_surface_reconstruction(source, tmp_path / "work", **kwargs)
    assert not first.reused and second.reused
    assert _tree_hash(first.subject_dir) == before and adapter._sha256(source) == source_sha
    for hemi in ("lh", "rh"):
        pial = second.subject_dir / "surf" / f"{hemi}.pial"
        assert pial.is_symlink() and pial.readlink() == Path(f"{hemi}.pial.T1")


@pytest.mark.parametrize("unsafe", ["external_file", "parent_escape", "subject_link", "broken", "directory", "changed_bytes"])
def test_cached_output_links_reject_escapes_invalid_targets_and_changed_bytes(tmp_path, middle, unsafe):
    source = _source(tmp_path)
    original = _subject(tmp_path / "provided", source)
    result = adapter.prepare_surface_reconstruction(source, tmp_path / "work", recon_all=original,
                                                    options={"middle_surfaces": middle})
    subject = result.subject_dir
    pial = subject / "surf/lh.pial"
    original_before = _tree_hash(original)
    assert adapter._cached_report(result.metadata, result.metadata["request"], subject)
    external = tmp_path / "external"
    if unsafe == "parent_escape":
        (subject / "surf").rename(external)
        (subject / "surf").symlink_to(external, target_is_directory=True)
    elif unsafe == "subject_link":
        subject.rename(external)
        subject.symlink_to(external, target_is_directory=True)
    else:
        if unsafe in ("external_file", "changed_bytes"):
            target = external if unsafe == "external_file" else pial.with_name("lh.pial.T1")
            pial.rename(target)
            if unsafe == "changed_bytes":
                target.write_bytes(target.read_bytes() + b"changed output")
        else:
            pial.unlink()
            target = subject / "missing"
            if unsafe == "directory":
                target.mkdir()
        pial.symlink_to(target)
    external_before = _tree_hash(external) if external.is_dir() else (
        adapter._sha256(external) if external.is_file() else None)
    assert not adapter._cached_report(result.metadata, result.metadata["request"], subject)
    assert _tree_hash(original) == original_before
    external_after = _tree_hash(external) if external.is_dir() else (
        adapter._sha256(external) if external.is_file() else None)
    assert external_before == external_after


def test_cache_checks_source_options_middle_and_actual_output(tmp_path, middle):
    source = _source(tmp_path)
    original = _subject(tmp_path / "provided", source)
    kwargs = dict(recon_all=original, options={"middle_surfaces": middle})

    def prepare():
        return adapter.prepare_surface_reconstruction(source, tmp_path / "work", **kwargs)

    first = prepare()
    assert prepare().reused
    vertices, faces = fsio.read_geometry(first.subject_dir / "surf/lh.graymid")
    fsio.write_geometry(first.subject_dir / "surf/lh.graymid", vertices + 0.1, faces)
    assert not prepare().reused
    fsio.write_geometry(middle[0], vertices + 0.01, faces)
    assert not prepare().reused
    fsio.write_geometry(original / "surf/lh.pial", vertices + [0, 0, 1.1], faces)
    assert not prepare().reused
    kwargs["options"]["fsnative_to_t1w"] = np.eye(4)
    assert not prepare().reused


def test_wrong_middle_topology_records_failure_and_retry_rebuilds_owned_output(tmp_path, middle):
    source = _source(tmp_path)
    original = _subject(tmp_path / "provided", source)
    vertices, faces = fsio.read_geometry(middle[1])
    fsio.write_geometry(middle[1], vertices, faces[:, ::-1])
    kwargs = dict(recon_all=original, options={"middle_surfaces": middle})
    with pytest.raises(ValueError, match="face order"):
        adapter.prepare_surface_reconstruction(source, tmp_path / "work", **kwargs)
    report = json.loads((tmp_path / "work/reconstruction" / adapter._MANIFEST).read_text())
    assert report["status"] == "failed" and not report["commands"]
    assert not (tmp_path / "work/reconstruction/.fnit-surface-reconstruction.lock").exists()
    fsio.write_geometry(middle[1], vertices, faces)
    result = adapter.prepare_surface_reconstruction(source, tmp_path / "work", **kwargs)
    assert result.metadata["status"] == "complete" and not result.reused


def test_generated_directory_needs_own_manifest_and_cannot_overlap_provided(tmp_path, middle):
    source = _source(tmp_path)
    original = _subject(tmp_path / "provided", source)
    output = tmp_path / "output"
    (output / "subject").mkdir(parents=True)
    user_file = output / "subject/user.txt"
    user_file.write_text("preserve me")
    kwargs = dict(recon_all=original, options={"middle_surfaces": middle})
    with pytest.raises(FileExistsError, match="no FNIT adapter manifest"):
        adapter.prepare_surface_reconstruction(source, tmp_path, output_dir=output, **kwargs)
    assert user_file.read_text() == "preserve me"
    with pytest.raises(ValueError, match="separate"):
        adapter.prepare_surface_reconstruction(source, tmp_path, output_dir=original / "nested", **kwargs)
    assert not (original / "nested").exists()
    unsafe = output / "subject/lh.graymid"
    unsafe.write_bytes(middle[0].read_bytes())
    with pytest.raises(ValueError, match="separate"):
        adapter.prepare_surface_reconstruction(source, tmp_path, recon_all=original, output_dir=output,
                                               options={"middle_surfaces": [unsafe, middle[1]]})
    assert unsafe.read_bytes() == middle[0].read_bytes()


def test_provided_identity_is_checked_and_affine_is_explicit(tmp_path):
    source = _source(tmp_path)
    original = _subject(tmp_path / "provided", source, middle=True)
    changed = nib.load(source)
    nib.save(nib.Nifti1Image(np.asarray(changed.dataobj) + 10, changed.affine), source)
    with pytest.raises(ValueError, match="voxel content"):
        adapter.prepare_surface_reconstruction(source, tmp_path, recon_all=original)
    result = adapter.prepare_surface_reconstruction(source, tmp_path, recon_all=original,
                                                    options={"fsnative_to_t1w": np.eye(4)})
    assert result.metadata["identity"]["OriginalT1Identity"] == "explicit fsnative-to-T1w world affine"
    with pytest.raises(ValueError, match="4x4"):
        adapter.prepare_surface_reconstruction(source, tmp_path, recon_all=original,
                                                options={"fsnative_to_t1w": np.zeros((4, 4))})


def test_existing_input_cannot_be_reinterpreted_as_generation_output(tmp_path):
    source = _source(tmp_path)
    with pytest.raises(ValueError, match="existing input"):
        adapter.prepare_surface_reconstruction(source, tmp_path, recon_all=tmp_path / "provided", backend="fnit")


def test_resource_fingerprint_checks_bytes_against_fixed_manifest(tmp_path, monkeypatch):
    from fnit import weights as weight_module
    from fnit.recon_all import mesh_assets, mesh_extended_gpu

    weight_dir, assets_dir = tmp_path / "weights", tmp_path / "assets"
    weight_dir.mkdir()
    assets_dir.mkdir()
    payload = b"small resource verification fixture"
    digest = hashlib.sha256(payload).hexdigest()
    (weight_dir / "model.pt").write_bytes(payload)
    (assets_dir / "atlas.dat").write_bytes(payload)
    monkeypatch.setitem(weight_module.MODEL_FILES, "synthseg", ("model.pt",))
    monkeypatch.setitem(weight_module.WEIGHT_FILES, "model.pt", ("https://original.example/model", len(payload), digest))
    monkeypatch.setattr(mesh_assets, "FILES", {"atlas.dat": ("", len(payload), digest)})
    monkeypatch.setattr(mesh_extended_gpu, "extended_assets", lambda root: {"extended": digest})
    fingerprint = adapter._fnit_resource_fingerprint(weight_dir, assets_dir)
    assert fingerprint == {"weights": {"model.pt": digest, "extended": digest}, "assets": {"atlas.dat": digest}}
    (weight_dir / "model.pt").write_bytes(b"x" * len(payload))
    with pytest.raises(ValueError, match="SHA-256"):
        adapter._fnit_resource_fingerprint(weight_dir, assets_dir)
    (assets_dir / "atlas.dat").write_bytes(b"x" * len(payload))
    with pytest.raises(ValueError, match="asset"):
        adapter._fnit_resource_fingerprint(weight_dir, assets_dir)


def test_producer_change_invalidates_owned_cache(tmp_path, middle, monkeypatch):
    source = _source(tmp_path)
    original = _subject(tmp_path / "provided", source)
    kwargs = dict(recon_all=original, options={"middle_surfaces": middle})
    adapter.prepare_surface_reconstruction(source, tmp_path / "work", **kwargs)
    monkeypatch.setattr(adapter, "_producer_fingerprint", lambda backend: {"adapter": "new source digest"})
    result = adapter.prepare_surface_reconstruction(source, tmp_path / "work", **kwargs)
    assert not result.reused
