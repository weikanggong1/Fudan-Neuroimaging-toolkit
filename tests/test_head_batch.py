"""Portable HEAD batching and verified v8 publication."""
from importlib.util import module_from_spec, spec_from_file_location
import json
from pathlib import Path
import subprocess

import pytest

from fnit.head_orig import _layout
from fnit.head_regress import compact

ROOT = Path(__file__).resolve().parents[1] / "validation"


def load(path):
    spec = spec_from_file_location(path.stem, path)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


batch = load(ROOT / "head_batch.py")
driver = load(ROOT / "FNIT_Head_orig/FNIT_Head_orig.py")


def test_frozen_manifest_and_partitions(tmp_path):
    root = tmp_path / "bids"
    for path in ("sub-01/ses-02", "sub-01/ses-01", "sub-02/anat"):
        (root/path).mkdir(parents=True)
    (root/"dataset_description.json").write_text("{}")
    file = tmp_path/"visits.json"
    batch.plan(root, file)
    with pytest.raises(FileExistsError):
        batch.plan(root, file)
    data = json.loads(file.read_text())
    assert list(batch.assigned(data["subjects"], 1, 0, None)) == [
        ("sub-01", "ses-01"), ("sub-01", "ses-02")]
    assert list(batch.assigned(data["subjects"], 2, 0, None)) == [("sub-02", None)]
    people = {f"sub-{i:04}": ["ses-01"] for i in range(2001)}
    assert list(batch.assigned(people, 1, 1000, None)) == [("sub-1000", "ses-01")]
    assert list(batch.assigned(people, 1, 2000, None)) == [("sub-2000", "ses-01")]
    three = [sub for i in (1, 2, 3) for sub, _ in batch.assigned(people, i, 0, 3)]
    assert sorted(three) == sorted(people)
    with pytest.raises(ValueError):
        list(batch.assigned(people, 0, 0, None))
    with pytest.raises(ValueError):
        list(batch.assigned({"sub-../foreign": []}, 1, 0, None))


def test_batch_launch_and_resume(tmp_path, monkeypatch):
    args = batch.command("orig", tmp_path, "sub-demo", "ses-b", 8, False)
    a = driver.arguments(list(map(str, args[3:])))
    assert a.execute and a.cpus == 8 and a.compact
    assert a.destination == tmp_path / "derivatives/sub-demo/ses-b"
    assert not driver.reusable(a)
    seal = a.source / "mni/finalized.json"
    _layout.write(seal, dict(mni_outside=[], stages=[], idp=None))
    receipt = _layout.convert(a.source, a.destination, compact=True)
    monkeypatch.chdir(tmp_path)
    assert _layout.verify(a.destination.relative_to(tmp_path)) == receipt
    assert driver.reusable(a)
    seal.write_text("{}")
    with pytest.raises(ValueError):
        driver.reusable(a)
    with pytest.raises(ValueError):
        _layout.convert(a.source, a.destination, compact=True)
    for engine in ("orig", "fnit"):
        cmd = batch.command(engine, tmp_path, "sub-test", "ses-01", 8, True)
        assert "--execute" not in cmd
        assert ("--check-only" in cmd) == (engine == "fnit")
        subprocess.run([*cmd, "--help"], check=True, capture_output=True)


def test_staged_surface_cleanup_fails_closed(tmp_path, monkeypatch):
    old = tmp_path/"func/surface/native/L.rest.func.gii"
    old.parent.mkdir(parents=True)
    old.write_bytes(b"signal")
    mesh = old.with_name("L.white.surf.gii")
    mesh.write_bytes(b"mesh")
    assert not compact.compact_surface(tmp_path)
    cifti = tmp_path/"mni/func/surface/rest.91k.dtseries.nii"
    cifti.parent.mkdir(parents=True)
    cifti.write_bytes(b"not verified")
    with pytest.raises(ValueError):
        compact.compact_surface(tmp_path)
    assert old.is_file()
    monkeypatch.setattr(compact, "verify_delivery", lambda _: {"verified": True})
    assert compact.compact_surface(tmp_path) == [old.relative_to(tmp_path).as_posix()]
    assert not old.exists() and mesh.is_file() and cifti.is_file()
    assert not compact.compact_surface(tmp_path)
    (tmp_path/"validation").mkdir()
    (tmp_path/"validation/files.sha256").touch()
    with pytest.raises(ValueError):
        compact.compact_surface(tmp_path)


def test_reference_rest_selection(tmp_path, monkeypatch):
    import nibabel as nb
    import numpy as np
    reference = ROOT/"FNIT_Head_orig/reference"
    monkeypatch.syspath_prepend(str(reference))
    selection = load(reference/"selection.py")
    root = tmp_path/"bids/sub-demo/ses-01"
    for folder, key, shape in (("anat", "acq-wholebrain_T1w", (40,)*3),
                               ("func", "task-rest_run-1_bold", (4,4,4,30)),
                               ("func", "task-rest_run-2_bold", (4,4,4,45))):
        (root/folder).mkdir(parents=True, exist_ok=True)
        name = "sub-demo_ses-01_" + key
        image = nb.Nifti1Image(np.ones(shape, np.uint8), np.diag([4,4,4,1]))
        image.header.set_xyzt_units("mm", "sec")
        nb.save(image, root/folder/(name+".nii.gz"))
        (root/folder/(name+".json")).write_text(json.dumps(
            dict(TaskName="rest", RepetitionTime=1, EchoTime=.02) if folder=="func" else {}))
    visit = selection.Visit(tmp_path/"bids", tmp_path/"supplemental", "sub-demo", "ses-01")
    visit.anatomy()
    visit.bold()
    assert visit.has_t1 and visit.audit["bold_sdc_candidate"] == "none"
    assert any("run-2_bold.nii.gz" in p.name for p in visit.files.values())
    assert not any("run-1_bold.nii.gz" in p.name for p in visit.files.values())
