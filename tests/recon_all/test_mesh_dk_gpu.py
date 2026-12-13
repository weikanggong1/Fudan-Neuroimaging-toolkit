"""Independent checks of the post-registration DK and native WM steps."""
import os
from pathlib import Path

import nibabel as nib
import numpy as np
import pytest
import torch

from fnit.recon_all.mesh_extended_gpu import ATLAS

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")


def test_fixed_dk_resources_are_hemisphere_specific():
    assert sorted(name for name in ATLAS if ".DKaparc." in name) == [
        f"average/{h}.DKaparc.atlas.acfb40.noaparc.i12.2016-08-02.gcs" for h in ("lh", "rh")]


@cuda
def test_midsagittal_tie_and_hypointense_wm(monkeypatch):
    from fnit.recon_all import mesh_wm_labels_gpu as wm
    a = torch.zeros((256, 256, 256), dtype=torch.int32, device="cuda")
    a[127:129, 50, 50] = 77
    a[127, 1, 1], a[128, 1, 1] = 78, 79
    a[127:129, 10, 20:23] = torch.tensor([87, 88, 89], device="cuda")
    a[128, 2, 2] = 17
    def hit(tkr, xyz, normal, cortex, *, max_mm):
        assert max_mm == 5
        return None, torch.zeros(len(tkr), dtype=torch.long, device="cuda")
    monkeypatch.setattr(wm, "closest", hit)
    monkeypatch.setattr(wm, "_normals", lambda xyz, faces: xyz)
    result = wm.label_wm(a, torch.zeros((2, 1, 3), device="cuda"), None,
                         torch.tensor([[5], [8]], device="cuda"))
    assert result[127:129, 50, 50].tolist() == [4008, 3005]
    assert result[127:129, 1, 1].tolist() == [3005, 4008]
    assert result[127:129, 10, 20:23].tolist() == [[5002]*3, [5001]*3]
    assert int(result[128, 2, 2]) == 17 and int(a[128, 50, 50]) == 77


@cuda
def test_anatomical_cortex_and_dk_ids_from_real_fnit():
    from fnit.recon_all.mesh_dk_gpu import classify_subject
    from fnit.recon_all.mesh_deform_gpu import Ico
    from fnit.recon_all.mesh_metrics_gpu import measure_surfaces
    from fnit.recon_all.mesh_atlas_gpu import _surface
    paths = [os.environ.get(k) for k in ("FNIT_ATLAS_SUBJECT", "FNIT_WEIGHTS_DIR", "FNIT_MESH_ASSETS")]
    if not all(paths):
        pytest.skip("requires a prior native FNIT mesh and pinned templates")
    root, weights, assets = map(Path, paths)
    seeds, geometry = [], []
    for hemi in ("lh", "rh"):
        ids = nib.freesurfer.read_annot(root/"label"/f"{hemi}.aparc.annot")[0]
        seeds.append(torch.as_tensor(ids.astype("int64"), device="cuda").clamp_min(0))
        white, faces = _surface(root, hemi, "white", "cuda:0")
        pial, _ = _surface(root, hemi, "pial", "cuda:0")
        geometry.append(measure_surfaces(white, pial, faces))
    labels, details = classify_subject(root, weights, seeds, geometry, Ico(assets, "cuda:0").names)
    for h, x in zip(("lh", "rh"), labels):
        assert x.unique().tolist() == [n for n in range(36) if n != 4]
        assert int((x>0).sum()) == details[h]["cortex"]
        assert details[h]["parcels"] == 34
