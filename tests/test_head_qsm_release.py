"""Check the HEAD publication gate for quantitative maps and their two masks."""
import csv
import importlib.util
import json
from pathlib import Path

import nibabel as nb
import numpy as np
import pytest


def test_qsm_t1_masks_are_binary_but_values_need_ppb(tmp_path, monkeypatch):
    engine = Path(__file__).resolve().parents[1] / "src/fnit/head_fnit/engine"
    monkeypatch.syspath_prepend(str(engine / "src"))
    monkeypatch.syspath_prepend(str(engine / "bench"))
    spec = importlib.util.spec_from_file_location("head_qsm_delivery", engine / "bench/finalize.py")
    delivery = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(delivery)
    from qsm_units import metadata, source

    # Test release metadata independently of the deployer's private dictionary.
    monkeypatch.setattr(delivery.ms, "deployment", lambda: False)
    monkeypatch.setattr(delivery.ms, "key", str)
    visit = tmp_path / "sub-check/ses-01"
    output = tmp_path / "stage"
    for folder in ("gre", "idp", "mni"):
        (output / folder).mkdir(parents=True)
    table = output / "idp/test.csv"
    with table.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(delivery.header())
        writer.writerows(("864" if i < 210 else "other", str(i), "nan") for i in range(8890))
    coverage = dict(subject=visit.parent.name, session=visit.name, schema=8890,
                    available=0, scalar_available=0, network_available=0, sources={},
                    table=table.name, sha256=delivery.digest(table))
    (output / "idp/coverage.json").write_text(json.dumps(coverage))
    (output / "mni/voxel_files.tsv").write_text("file\n")
    values = np.arange(-4, 4, dtype=np.float32).reshape(2, 2, 2)
    scanner = tmp_path / "input.nii.gz"
    nb.save(nb.Nifti1Image(values, np.eye(4)), scanner)
    (tmp_path / "input.json").write_text('{"Units":"ppb"}')
    _, provenance = source(scanner)

    for name in ("QSM_csf_reference_to_T1", "QSM_reference_mask_to_T1"):
        mask = nb.Nifti1Image((values > 0).astype(np.uint8), np.eye(4))
        nb.save(mask, output / "gre" / (name + ".nii.gz"))
    for name in ("QSM_vendor", "QSM_vendor_to_T1", "QSM_raw_spline_to_T1", "QSM_csf_to_T1"):
        image = output / "gre" / (name + ".nii.gz")
        nb.save(nb.Nifti1Image(values, np.eye(4)), image)
        reference = "CSF" if name == "QSM_csf_to_T1" else "vendor"
        row = metadata(image, provenance, reference)
        (output / "gre" / (name + ".json")).write_text(json.dumps(row))
    assert delivery.verify(output, visit)["total_maps"] == 0

    # A map with changed units must still be rejected.
    sidecar = output / "gre/QSM_csf_to_T1.json"
    sidecar.write_text(json.dumps(dict(json.loads(sidecar.read_text()), Units="ppm")))
    with pytest.raises(ValueError, match="ppb"):
        delivery.verify(output, visit)
