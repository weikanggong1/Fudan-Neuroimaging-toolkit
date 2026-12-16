"""Geometry invariants of the subject-specific sphere and its multiscale metric."""
import pytest
import torch

pytest.importorskip("triton")
from fnit.recon_all.mesh_sphere_gpu import _orient_native, _surface_paths


def _edge_chain():
    # Two levels. Endpoint 1 is close to endpoint 0 in 3D but the surface
    # travels around the fold. Child edge order and direction are arbitrary.
    xyz = torch.tensor([[0., 0., 0.], [0., 1., 0.], [2., 1., 0.],
                        [1., 1., 0.], [1., 0., 0.]])
    parents = [None, None, torch.tensor([[1, 0]]), torch.tensor([[2, 1], [0, 2]])]
    return xyz, parents


def test_intrinsic_length_uses_the_ordered_child_paths():
    xyz, parents = _edge_chain()
    result = _surface_paths(xyz, parents)
    torch.testing.assert_close(result[3], torch.tensor([2., 1. + 2.**.5]))
    torch.testing.assert_close(result[2], torch.tensor([3. + 2.**.5]))
    assert result[2].item() > (xyz[0] - xyz[1]).norm()
    other = _surface_paths(3 * xyz[:, [2, 0, 1]] + 2, parents)
    for k, values in result.items():
        torch.testing.assert_close(other[k], 3 * values)


@pytest.mark.parametrize("v", [0., float("nan"), float("inf")])
def test_degenerate_smooth_surface_fails(v):
    xyz, parents = _edge_chain()
    with pytest.raises(ValueError, match="smoothwm"):
        _surface_paths(torch.full_like(xyz, v), parents)


def test_inflated_frame_changes_only_the_global_proper_rotation():
    sphere = torch.cat((torch.eye(3), -torch.eye(3)))
    inflated = sphere[:, [2, 0, 1]] * torch.tensor([1., 2., 3.]) + 10
    out = _orient_native(sphere, inflated)
    torch.testing.assert_close(out, sphere[:, [2, 0, 1]])
    for data in (inflated, -inflated):
        out = _orient_native(sphere, data)
        torch.testing.assert_close(out @ out.T, sphere @ sphere.T)
        assert torch.det(out[:3]) > .999


def test_a_missing_half_edge_cannot_use_the_next_higher_sorted_key():
    xyz, parents = _edge_chain()
    parents[-1] = torch.tensor([[2, 1], [1, 2]])
    with pytest.raises(ValueError, match="child edge"):
        _surface_paths(xyz, parents)


@pytest.mark.parametrize("kind", ["constant", "flat", "nonfinite", "missing"])
def test_invalid_inflated_surface_is_rejected(kind):
    sphere = torch.cat((torch.eye(3), -torch.eye(3)))
    bad = sphere.clone()
    if kind == "constant":
        bad.fill_(12.)
    elif kind == "flat":
        bad[:, 2] = 0
    elif kind == "nonfinite":
        bad[0, 0] = float("nan")
    else:
        bad = bad[:-1]
    with pytest.raises(ValueError, match="inflated"):
        _orient_native(sphere, bad)
