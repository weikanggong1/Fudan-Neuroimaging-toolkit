"""Analytic checks on the registration metric. No external assets required."""
import pytest
import torch

pytest.importorskip("triton")
from fnit.recon_all.mesh_sphere_gpu import _anatomical_metric


def metric(xyz):
    triangles = torch.tensor([[0, 1, 2], [0, 2, 3]])
    start = triangles.flatten()
    end = triangles.roll(-1, 1).flatten()
    return _anatomical_metric(xyz, triangles, start, end, xyz.new_ones(len(start)))


def test_smoothwm_metric_uses_relative_geometry_and_preserves_vertex_order():
    xyz = torch.tensor([[0., 0., 0.], [2., 0., 0.], [0., 2., 0.], [-1., 0., 0.]])
    edge, area = metric(xyz)
    assert edge.shape == (6,) and edge[2] == edge[3] and edge[0] > edge[-1]
    torch.testing.assert_close(area, .65 + .35 * torch.tensor([4 / 3, 2 / 3]))
    # A change of units, translation or rigid rotation must not change targets.
    y = (xyz[:, [1, 2, 0]] + 3) * 8.
    torch.testing.assert_close(metric(y), (edge, area))


def test_smoothwm_metric_bounds_extreme_stretch():
    xyz = torch.tensor([[0., 0., 0.], [1.e5, 0., 0.], [0., 1., 0.], [-1., 0., 0.]])
    edge, area = metric(xyz)
    assert torch.all((edge >= .77999) & (edge <= 1.34001))
    assert torch.all((area >= .75499) & (area <= 1.35001))


@pytest.mark.parametrize("value", [0., float("nan"), float("inf")])
def test_unusable_smoothwm_is_rejected(value):
    with pytest.raises(ValueError, match="invalid smoothwm metric"):
        metric(torch.full((4, 3), value))
