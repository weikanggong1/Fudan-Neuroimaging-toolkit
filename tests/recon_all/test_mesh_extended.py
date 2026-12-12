"""Contracts of the research profile. Benchmarks always use real T1w images."""
from types import SimpleNamespace

import nibabel as nib
import numpy as np
import pytest
import torch

from fnit.recon_all.mesh_recon_gpu import run_mesh_recon

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")


def test_extended_never_falls_back_to_cpu(tmp_path):
    with pytest.raises(ValueError, match="CUDA"):
        run_mesh_recon("missing", tmp_path/"out", tmp_path, device="cpu", extended=True)
    assert not (tmp_path/"out").exists()


def test_preserve_existing_subject(tmp_path, monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    (tmp_path/"note").write_text("keep")
    with pytest.raises(ValueError, match="nonempty"):
        run_mesh_recon("missing", tmp_path, tmp_path, extended=True)
    assert (tmp_path/"note").read_text() == "keep"


def test_sphere_backtracking_prevents_fold():
    pytest.importorskip("triton")
    from fnit.recon_all.mesh_sphere_gpu import _bounded, _orientation
    points = torch.eye(3)
    faces = torch.tensor([[0, 1, 2]])
    output = _bounded(points, points.flip(0), faces)
    assert _orientation(output, faces).min() >= .10
    torch.testing.assert_close(output.norm(dim=1), torch.ones(3))


def test_periodic_chart_values_and_gradient():
    pytest.importorskip("triton")
    from fnit.recon_all.mesh_sphere_gpu import _sample
    # Test the seam, values inside cells and border clamping against CPU
    # grid_sample, which does not depend on unordered CUDA accumulation.
    points = torch.tensor([[.7, .6, .2], [.9, -.0002, -.1], [.8, .0002, -.4],
                           [.02, .01, -.99999]], dtype=torch.float64, requires_grad=True)
    image = torch.randn(1, 3, 512, 256, dtype=torch.float64,
                        generator=torch.Generator().manual_seed(2))
    image = torch.cat((image, image[:, :, :1]), 2)
    u, v, w = points.unbind(1)
    theta = torch.atan2(v, u + 1e-7).remainder(2*np.pi) / np.pi - 1
    phi = torch.acos(w.clamp(-.999999, .999999)) * (512 / (255*np.pi)) - 1
    grid = torch.stack((phi, theta), 1)
    expected = torch.nn.functional.grid_sample(
        image, grid[None, None], padding_mode="border", align_corners=True)[0, :, 0].T
    actual = _sample(points, image)
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(torch.autograd.grad(actual.sum(), points)[0],
                               torch.autograd.grad(expected.sum(), points)[0])


def test_defects_separate_disconnected_patches():
    pytest.importorskip("triton")
    from fnit.recon_all.mesh_refinement_gpu import _component_labels
    ids = torch.arange(8)
    neighbors = torch.stack([ids.roll(k) for k in (1, -1, 0, 0, 0, 0)], 1)
    graph = SimpleNamespace(neighbors={7: (neighbors, torch.full_like(ids, 6))})
    mask = torch.tensor([1, 1, 0, 1, 1, 1, 0, 0], dtype=torch.bool)
    assert _component_labels(mask, graph).tolist() == [1, 1, 0, 2, 2, 2, 0, 0]
    assert not _component_labels(mask & False, graph).any()


@cuda
def test_oblique_ras_pull_on_device():
    from fnit.synthmorph.pipeline import _pull_ras
    a = np.array([[.98, -.2, 0, 15], [.2, .98, 0, -20], [0, 0, 1.2, 4], [0, 0, 0, 1]])
    src = nib.Nifti1Image(np.zeros((5, 6, 7), np.uint8), a)
    dst = nib.Nifti1Image(np.zeros((6, 7, 8), np.uint8), np.diag([-1., 1., 1., 1.]))
    pull = torch.randn((1, 3, *dst.shape), generator=torch.Generator().manual_seed(72))
    np.testing.assert_allclose(_pull_ras(pull.cuda(), src, dst),
                               _pull_ras(pull, src, dst), atol=4e-6, rtol=0)


@cuda
def test_ordered_control_points_and_device_fill():
    pytest.importorskip("triton")
    from fnit.recon_all.mesh_inverse_gpu import splat
    from fnit.recon_all.ca_register_inverse import (
        warp_to_source_voxels, splat_inverse_counts, splat_inverse_coordinate_sums,
    )
    from fnit.recon_all.mni_warp_inverse import fill_inverse_fields
    shape = (9, 7, 11)
    field = np.random.default_rng(82).uniform(-.8, .8, (*shape, 3)).astype("f")
    affine = np.diag([-1., 1., 1., 1.])
    pos = warp_to_source_voxels(field, affine, affine)
    counts = splat_inverse_counts(pos, shape)
    sums = np.stack(splat_inverse_coordinate_sums(pos, shape))
    mask = counts >= np.float32(.1)
    ref = np.divide(sums, counts, where=mask, out=np.zeros_like(sums))
    seeds, ctrl = splat(field, affine, affine, shape, "cuda:0")
    np.testing.assert_array_equal(ctrl.cpu().numpy(), mask)
    np.testing.assert_array_equal(seeds.cpu().numpy(), ref)
    actual, report = fill_inverse_fields(seeds, ctrl, device="cuda")
    expected, baseline = fill_inverse_fields(ref, mask, device="cuda:0")
    assert actual.is_cuda
    assert "CUDA" in report.pop("splat")
    assert "CPU" in baseline.pop("splat")
    assert report == baseline
    np.testing.assert_array_equal(actual.cpu().numpy(), expected)
