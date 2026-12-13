"""White and pial intensity preparation and sampling on the mesh path."""
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from fnit.recon_all import mesh_refinement_gpu as refinement
from fnit.recon_all.mesh_placement_gpu import _pial_volumes, _placement_fields
from fnit.recon_all.place_surface_volume import prepare_placement_volume


def _stats(root, left, right):
    (root / "surf").mkdir()
    for hemisphere, value in (("lh", left), ("rh", right)):
        (root / "surf" / f"autodet.gw.stats.{hemisphere}.dat").write_text(
            f"MAX_GRAY 95.0\nMID_GRAY {value}\n")


def _inputs():
    brain = np.full((11, 11, 11), 101, np.uint8)
    wm = np.zeros_like(brain)
    brain[4:7, 4:7, 4:7] = 144
    brain[5, 5, 5] = 255
    brain[4, 5, 7] = 0
    wm[:2] = 110
    brain[0, 0, 0] = 255
    return brain, wm


def test_pial_intensities_match_full_path_per_hemisphere(tmp_path):
    _stats(tmp_path, 53.5, 50.2)
    brain, wm = _inputs()
    clipped = np.where(wm >= 5, np.minimum(brain, 110), brain)
    expected = [prepare_placement_volume(brain, wm, surface="pial", mid_gray=mid)
                for mid in (53.5, 50.2)]
    labels = expected[0][1]
    assert set(np.unique(labels)) == {0, 100, 130}
    result = _pial_volumes(tmp_path, torch.from_numpy(clipped), torch.from_numpy(labels))
    np.testing.assert_array_equal(result.numpy(), np.stack([v for v, _ in expected]))
    assert result[:, 5, 5, 5].tolist() == [255, 255]
    assert result[:, 0, 0, 0].tolist() == [110, 110]


@pytest.mark.parametrize("invalid", ["nan", "inf", "-1", "256", "50\nMID_GRAY 49"])
def test_pial_rejects_invalid_or_duplicate_mid_gray(tmp_path, invalid):
    _stats(tmp_path, 53.5, invalid)
    image = torch.zeros((3, 3, 3), dtype=torch.uint8)
    with pytest.raises(ValueError, match="MID_GRAY"):
        _pial_volumes(tmp_path, image, image)


def test_pial_sampling_keeps_hemispheres_separate():
    volumes = torch.arange(2 * 4 * 5 * 6, dtype=torch.uint8).reshape(2, 4, 5, 6)
    points = torch.tensor([[[[0., 0., 0.], [1., -3., 7.]]]]).expand(2, 3, 2, 3)
    result = refinement._sample(volumes, points)
    expected = torch.cat([refinement._sample(volumes[i], points[i:i+1]) for i in range(2)])
    assert torch.equal(result, expected)
    assert not torch.equal(result[0], result[1])
    with pytest.raises(ValueError, match="batches"):
        refinement._sample(volumes, points[:1])


def test_both_refinement_rounds_use_separate_images(monkeypatch):
    calls = []

    def sample(image, points):
        calls.append(image)
        return torch.linspace(90, 50, points.shape[2]).expand(points.shape[:-1])

    monkeypatch.setattr(refinement, "_sample", sample)
    monkeypatch.setattr(refinement, "normals", lambda xyz, graph: torch.ones_like(xyz))
    solver = SimpleNamespace(graph=SimpleNamespace(mean=lambda x, level: x),
                             finish=lambda before, after, refinement: (after, {}))
    white = torch.zeros((2, 4, 3))
    white_image, pial_images = object(), object()
    refinement._refine(white, white + 1., white_image, solver, pial_volumes=pial_images)
    assert calls == [white_image, pial_images, white_image, pial_images]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA placement kernel")
def test_shared_gpu_fields_match_complete_white_and_pial(tmp_path):
    _stats(tmp_path, 53.5, 50.2)
    brain, wm = _inputs()
    white, labels, clipped = _placement_fields(
        torch.from_numpy(brain).cuda(), torch.from_numpy(wm).cuda())
    expected, bright = prepare_placement_volume(brain, wm, surface="white", mid_gray=0.)
    np.testing.assert_array_equal(white.cpu().numpy(), expected)
    np.testing.assert_array_equal(labels.cpu().numpy(), bright)
    pial = _pial_volumes(tmp_path, clipped, labels)
    for index, mid in enumerate((53.5, 50.2)):
        expected, _ = prepare_placement_volume(brain, wm, surface="pial", mid_gray=mid)
        np.testing.assert_array_equal(pial[index].cpu().numpy(), expected)
