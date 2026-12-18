"""Guard the link from denoised EPI to the published MNI and fsLR time courses."""
import json
from pathlib import Path

import pytest

from fnit.head_fnit.engine.src import func_nuisance as proof


def put(path, value):
    path.parent.mkdir(exist_ok=True, parents=True)
    path.write_text(json.dumps(value))


def fake_binding(func):
    sources = {}
    for name in ("motion.par", "func2t1_world.mat", "func_mask.nii.gz"):
        put(func / name, name)
        sources[name] = proof.digest(func / name)
    for name in ("clean_native.nii.gz", "clean_mni.nii.gz", "nuisance.tsv"):
        put(func / name, name)
    put(func / "nuisance.json", dict(model="WM_CSF_12motion", sources=sources,
                                     design_sha256=proof.digest(func / "nuisance.tsv")))
    evidence = proof.volume_binding(func)
    put(func / "volume_qc.json", dict(nuisance=evidence))
    return evidence


def fixture_mesh(folder, binding, registered=False, source=None):
    for side in "LR":
        for extra in ["", ".sm2"]:
            put(folder / "surface/fsLR32k" / (side + ".rest" + extra + ".func.gii"), side + extra)
        if not registered:
            put(folder / "surface/native" / (side + ".rest.func.gii"), side)
    put(folder / "surface/rest.91k.dtseries.nii", registered)
    signal = proof.surface_binding(folder, native=not registered)
    put(folder / "surface_qc.json", dict(nuisance=binding, MSMAll=registered,
                                        signal_sha256=signal, input_sha256=source))


@pytest.mark.parametrize("name", ["clean_native.nii.gz", "clean_mni.nii.gz", "func2t1_world.mat",
                                  "motion.par", "func_mask.nii.gz", "nuisance.tsv"])
def test_reject_changed_volume_input(tmp_path, name):
    folder = tmp_path / "func"
    evidence = fake_binding(folder)
    assert proof.verify_export(tmp_path) == evidence
    put(folder / name, "stale")
    with pytest.raises(ValueError):
        proof.verify_export(tmp_path)


def test_motion_only_and_old_volume(tmp_path):
    put(tmp_path / "func/motion.json", {})
    assert proof.verify_export(tmp_path) is None
    put(tmp_path / "func/clean_mni.nii.gz", "pre-regression")
    with pytest.raises(ValueError):
        proof.verify_export(tmp_path)


def test_reject_changed_registration_source(tmp_path):
    func, msm = tmp_path / "func", tmp_path / "msmall-v11"
    binding = fake_binding(func)
    fixture_mesh(func, binding)
    fixture_mesh(msm, binding, True, proof.digest(func / "surface/rest.91k.dtseries.nii"))
    assert proof.verify_export(tmp_path) == binding
    put(msm / "surface/fsLR32k/L.rest.sm2.func.gii", "stale")
    with pytest.raises(ValueError, match="Surface series"):
        proof.verify_export(tmp_path)
    fixture_mesh(msm, binding, True, "wrong")
    with pytest.raises(ValueError, match="Registration was fit"):
        proof.verify_export(tmp_path)
    put(func / "surface/native/R.rest.func.gii", "stale")
    with pytest.raises(ValueError, match="Surface series"):
        proof.verify_export(tmp_path)


def test_block_old_network_before_export(tmp_path):
    func = tmp_path / "func"
    binding = fake_binding(func)
    folder = func / "networks"
    network_ids = [1, 2, 3]
    expected = {}
    for filename in [f"{i}_volume_d25.tsv" for i in network_ids] + ["volume_d25_timeseries.tsv"]:
        put(folder / filename, filename)
        expected[filename] = proof.digest(folder / filename)
    meta = folder / "volume_d25_metadata.json"
    with pytest.raises(ValueError, match="Orphaned"):
        proof.verify_export(tmp_path)
    put(meta, dict(input_sha256=binding["mni_sha256"], network_ids=network_ids, files_sha256=expected))
    assert proof.verify_export(tmp_path) == binding
    put(folder / "3_volume_d25.tsv", "stale")
    with pytest.raises(ValueError, match="Changed fMRI network"):
        proof.verify_export(tmp_path)

