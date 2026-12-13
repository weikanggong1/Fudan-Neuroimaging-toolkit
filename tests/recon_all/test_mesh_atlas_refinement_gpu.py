"""GPU invariants and optional replay of a real FNIT reconstruction."""

import os
from pathlib import Path

import nibabel as nib
import numpy as np
import pytest
import torch

pytest.importorskip("triton")
pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")

from fnit.recon_all.mesh_atlas_gpu import _regularize, run_atlases
from fnit.recon_all.mesh_labels_gpu import run_labels
from fnit.recon_all.mesh_sphere_gpu import _chart, _sample, register_spheres


def test_weak_vertex_is_relabelled_only_in_cortex():
    # A six-member ring of label 2 surrounds one isolated vertex of label 1.
    # Two extra rows check the cortex exclusion and a supported boundary.
    labels = torch.tensor([1, 2, 2, 2, 2, 2, 2, 0, 3], device="cuda")
    outer = [1, 2, 3, 4, 5, 6]
    adjacency = torch.tensor([outer] * 8 + [[1, 2, 3, 8, 8, 8]], device="cuda")
    result = _regularize(labels, adjacency, labels > 0, 4)
    assert result.tolist() == [2, 2, 2, 2, 2, 2, 2, 0, 3]
    assert labels[0] == 1


def test_periodic_chart_seam_and_finite_gradients():
    row = torch.arange(512, device="cuda") * (torch.pi / 256)
    features = torch.stack((row.cos(), row.sin()), 1)[:, None].expand(-1, 256, -1)
    first = _chart(features, 2)[0, :, :-1].permute(1, 2, 0)
    chart = _chart(first, 4)
    assert chart.shape == (1, 2, 513, 256)
    torch.testing.assert_close(chart[:, :, 0], chart[:, :, -1], atol=0, rtol=0)
    xyz = torch.tensor([[1., 1e-6, 0.], [1., -1e-6, 0.]], device="cuda", requires_grad=True)
    values = _sample(xyz, chart)
    torch.testing.assert_close(values[0], values[1], atol=4e-6, rtol=0)
    assert torch.isfinite(torch.autograd.grad(values.sum(), xyz)[0]).all()


def test_real_atlas_replay(tmp_path):
    """The input is an FNIT subject. Do not consume reference annotations."""
    values = [os.environ.get(name) for name in
              ("FNIT_ATLAS_SUBJECT", "FNIT_WEIGHTS_DIR", "FNIT_MESH_ASSETS")]
    if not all(values):
        pytest.skip("set FNIT_ATLAS_SUBJECT, FNIT_WEIGHTS_DIR and FNIT_MESH_ASSETS")
    source, weights, assets = [Path(value).resolve(strict=True) for value in values]
    root = tmp_path / source.name
    for directory in ("surf", "mri", "label", "stats"):
        (root / directory).mkdir(parents=True)
    inputs = ["mri/aseg.mgz", "mri/aseg.presurf.mgz"]
    for hemi in ("lh", "rh"):
        inputs.extend(f"surf/{hemi}.{key}" for key in (
            "orig.nofix", "white.preaparc", "white", "pial", "smoothwm", "inflated",
            "curv", "thickness", "sulc"))
        inputs.extend(f"label/{hemi}.{key}" for key in ("cortex.label", "aparc.annot"))
    for name in inputs:
        (root / name).symlink_to((source / name).resolve(strict=True))
    with torch.inference_mode():
        registration = register_spheres(root, assets, weights, "cuda:0")
        run_labels(root, weights, "cuda:0")
        atlas = run_atlases(root, weights, "cuda:0")
    for hemi in ("lh", "rh"):
        geometry = registration[hemi]["registered"]
        assert geometry["flips"] == 0 and geometry["min_area_ratio"] >= .1
        for key, rows in (("aparc.a2009s", 74), ("aparc.DKTatlas", 31),
                          ("BA_exvivo", 14), ("BA_exvivo.thresh", 14)):
            name = f"{hemi}.{key}"
            assert atlas[name]["rows"] == rows
            labels = nib.freesurfer.read_annot(root / "label" / f"{name}.annot")[0]
            assert len(labels) == 163842
            assert np.count_nonzero(labels > 0) == atlas[name]["nonzero_vertices"]
    original = nib.load(root / "mri/aseg.mgz")
    for key in ("aparc.DKTatlas", "aparc.a2009s"):
        result = nib.load(root / "mri" / f"{key}+aseg.mgz")
        assert result.shape == original.shape
        np.testing.assert_allclose(result.affine, original.affine, atol=1e-4, rtol=0)
