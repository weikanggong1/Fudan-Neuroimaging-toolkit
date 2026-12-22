"""HEAD visit selection, compact publication and diffusion output contracts."""
import json
from pathlib import Path

import nibabel as nb
import numpy as np
import pytest

import fnit.head_fnit


@pytest.fixture(autouse=True)
def engine(monkeypatch):
    base = Path(fnit.head_fnit.__file__).parent / "engine"
    for directory in (base, base / "src", base / "bench"):
        monkeypatch.syspath_prepend(str(directory))


def scan(directory, name, shape, metadata=None, spacing=1):
    directory.mkdir(exist_ok=True, parents=True)
    path = directory / ("sub-demo_" + name + ".nii.gz")
    values = np.ones(shape,np.uint8)
    values[0] = 0
    nb.save(nb.Nifti1Image(values, np.diag([spacing]*3+[1])), path)
    if metadata is not None:
        path.with_name(path.name[:-7]+".json").write_text(json.dumps(metadata))
    return path


def test_rest_without_field_or_sbref(tmp_path):
    from bids_stage import choose_scans, materialize
    import run
    src = tmp_path / "bids/sub-demo"
    scan(src/"anat", "run-1_T1w", (16,)*3, spacing=4)
    scan(src/"anat", "run-2_T1w", (40,)*3, spacing=4)
    for number, frames in enumerate((24, 36, 18), 1):
        scan(src/"func", f"task-rest_run-{number}_bold", (4,4,4,frames),
             {"RepetitionTime": 1, "TaskName": "rest"})
    args = (src.parent, src.name, None, tmp_path / "supplemental")
    plan, items = choose_scans(*args)
    assert plan["t1"] and plan["func"]
    assert all("run-2" in str(p) for p,_ in items.values())
    root, _ = materialize(plan, items, tmp_path/"view")
    visit = root / src.name / "ses-01"
    assert (visit / "func/omit_sdc.json").is_file()
    skips = run.applicable(visit, list(run.STAGES))
    assert not {"func.volume", "func.surface", "mni.func"} & skips.keys()
    assert not choose_scans(*args, allow_no_sdc=False)[0]["func"]
    explicit, _ = choose_scans(*args, picks={"bold": "1"})
    assert any("run-1_bold" in p for p in explicit["source_files"].values())


def test_dwi_pair_choice_and_no_tracking(tmp_path):
    from bids_dwi_select import select
    from bids_visit import inherited
    import run
    src = tmp_path / "sub-demo"
    directions = np.array([[1.,0,0],[0,1,0],[0,0,1],[1,1,0],[0,1,1],[1,0,1]])
    directions /= np.linalg.norm(directions, axis=1, keepdims=True)
    for i, shells in [(1,[1000]), (2,[1000,2000]), (3,[1000,2000])]:
        meta = {"PhaseEncodingDirection":"j", "TotalReadoutTime":.04}
        if i == 3:
            meta["ProtocolName"] = "clinical DWI"
        image = scan(src/"dwi", f"run-{i}_dwi", (4,4,4,1+6*len(shells)), meta)
        np.savetxt(image.with_name(image.name[:-7]+".bval"), np.r_[0,np.repeat(shells,6)][None])
        np.savetxt(image.with_name(image.name[:-7]+".bvec"), np.vstack([[0,0,0], *([directions]*len(shells))]).T)
        scan(src/"fmap", f"run-{i}_epi", (4,4,4),
             dict(meta, PhaseEncodingDirection="j-", IntendedFor="dwi/"+image.name))
    assert select(src,inherited(tmp_path))["profile"] == "NODDI"
    (src/"fmap/sub-demo_run-2_epi.nii.gz").unlink()
    assert select(src,inherited(tmp_path))["reverse"] is None
    failed = src/"dwi/sub-demo_run-2_dwi.nii.gz"
    bad = nb.load(failed).get_fdata()
    bad[...,2] = 0
    nb.save(nb.Nifti1Image(bad,np.eye(4)),failed)
    assert select(src,inherited(tmp_path))["profile"] == "DTI64"
    (src/"fmap/sub-demo_run-1_epi.nii.gz").unlink()
    from bids_stage import choose_scans, materialize
    from dti_single import inputs
    plan, items = choose_scans(tmp_path, src.name, None, tmp_path/"supplemental")
    root, _ = materialize(plan, items, tmp_path/"view")
    visit = root / src.name / "ses-01"
    assert inputs(visit)[0].reverse is None
    assert "dwi/topup.done.json" not in run.stage_outputs("dwi.core", "DTI64", paired=False)
    scan(src/"dwi","acq-DTI64_dwi",(4,4,4,7))
    skips = run.applicable(src,list(run.STAGES))
    assert "dwi.core" not in skips
    assert {"mni.tracts","dwi.extended"} <= skips.keys()
    assert "dwi/noddi.done.json" not in run.stage_outputs("dwi.core", "DTI64")


def test_noddi_maps_required(tmp_path):
    from finalize import verify_noddi
    rows = []
    mask = np.zeros((91,109,91), np.uint8)
    mask[40,50,60] = 1
    for group, prefix in (("tbss","desc-skeleton_"), ("dwi","model-NODDI_")):
        for suffix in ("ICVFmap","ODmap","ISOVFmap") + (("mask",) if group=="tbss" else ()):
            label = prefix+suffix
            rows.append(dict(group=group,label=label,file=label+".nii.gz",resolution_mm=2))
            nb.save(nb.Nifti1Image(mask,np.diag([2,2,2,1])),tmp_path/rows[-1]["file"])
    verify_noddi(tmp_path,rows)
    with pytest.raises(ValueError, match="ISOVF"):
        verify_noddi(tmp_path,rows[:-1])
    extra = mask.copy()
    extra[0,0,0] = 1
    nb.save(nb.Nifti1Image(extra,np.diag([2,2,2,1])),tmp_path/rows[0]["file"])
    with pytest.raises(ValueError, match="Outside TBSS"):
        verify_noddi(tmp_path,rows)


def test_compact_publish_and_reuse(tmp_path, monkeypatch):
    from finalize import publish
    from mni import digest
    from pipeline import verified_release
    out = tmp_path / "published"
    monkeypatch.setenv("FNIT_HEAD_OUTPUT", str(out))
    work = tmp_path / "work"
    stage = work / "stage/sub-demo-FNIT/ses-02"
    (stage/"validation").mkdir(parents=True)
    (stage/".staging").touch()
    receipt = dict(subject="sub-demo",session="ses-02")
    info = stage/"validation/delivery.json"
    info.write_text(json.dumps(receipt))
    manifest = stage/"validation/files.sha256"
    manifest.write_text(digest(info)+"  validation/delivery.json\n")
    target = out / "sub-demo/ses-02"
    complete = dict(directory=str(target), receipt=receipt, route={}, manifest_sha256=digest(manifest))
    (work/"complete.json").write_text(json.dumps(complete))
    publish(stage, tmp_path/"bids/sub-demo/ses-02", work, compact=True)
    assert verified_release(work,target,{},digest)["reused"]
    assert not verified_release(work,target,{"changed":True},digest)
    (target/"validation/delivery.json").write_text("{}")
    assert not verified_release(work,target,{},digest)
