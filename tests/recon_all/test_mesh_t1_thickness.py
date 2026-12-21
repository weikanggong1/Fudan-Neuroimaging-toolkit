"""Numerical checks for local thickness, small-patch repair and edge counting."""
import numpy as np
import pytest
import torch

from fnit.recon_all.mesh_metrics_gpu import _profile_thickness, _sample_thickness
from fnit.recon_all.mesh_pair_repair_gpu import _face_normals, _preserve_orientation
from fnit.recon_all.native_free import _edge_incidence


def _profiles(center, t=None, areas=None, graph=None):
    center = torch.as_tensor(center, dtype=torch.float32)
    if t is None:
        t = torch.full_like(center, 2.5)
    if areas is None:
        areas = torch.ones_like(center)
    if graph is None:
        graph = torch.arange(len(t))[:, None].expand(-1, 6)
    return _profile_thickness(t, areas, graph, center + 10., center, center - 10.)


def test_damped_t1_displacement_and_subject_specific_target():
    # Dark edges retain the area correction only. A median of 77.5 gives
    # the local intensity term half weight and sets its own target.
    torch.testing.assert_close(_profiles([69., 73., 77.]), torch.full((3,), 2.5))
    t = _profiles([73.5, 77.5, 81.5])
    torch.testing.assert_close(t, 2.5 - torch.tensor([-4., 0., 4.]) * 10. / (400 + 784))
    # The target saturates at 80 for a brighter white boundary.
    torch.testing.assert_close(_profiles([86.]), torch.tensor([2.5 - 120. / 1184]))


def test_invalid_column_neither_votes_nor_changes_neighbors():
    graph = torch.tensor([[0, 1, 2, 3, 4, 5]] * 6)
    t = torch.tensor([.8, 2., 2., 2., 2., 3.])
    out = _profiles([100., 80., 80., 80., 80., 255.], t=t, graph=graph)
    torch.testing.assert_close(out, t)
    # Even a valid isolated column needs sufficient neighbor support.
    few = _profiles([90., 0., 0., 0., 0., 0.], graph=graph)
    torch.testing.assert_close(few, torch.full_like(few, 2.5))
    torch.testing.assert_close(_profiles([0., 255.]), torch.tensor([2.5, 2.5]))


def test_density_correction_and_displacement_bounds():
    graph = torch.stack([torch.arange(7)[torch.arange(7) != i] for i in range(7)])
    area = torch.tensor([1., 1., 1., 1., 1., 1., 4.])
    t = torch.tensor([2., 2., 2., 2., 2., 2., 2.5])
    out = _profiles([80.] * 7, t, area, graph)
    torch.testing.assert_close(out - t, ((t * area).sum() / area.sum() - t.mean()).expand_as(t))
    t[-1] = 5.
    out = _profiles([80.] * 7, t, area, graph)
    assert out.max() == 5.
    assert float((out - t).abs().max()) <= .350001


def test_sampling_uses_conformed_lia_and_outward_normal():
    v = torch.zeros((256, 256, 256), dtype=torch.uint8)
    # A planar gradient avoids a discontinuity at the neighboring voxels
    # when grid_sample rounds the normalized coordinates to float32.
    v[125:128, 124:127, 126:129] = torch.tensor([70, 90, 110], dtype=torch.uint8)[:, None, None]
    white = torch.tensor([[2., -1., 3.]])
    n = torch.tensor([[1., 0., 0.]])
    t = torch.tensor([2.5])
    adj = torch.zeros((1, 6), dtype=torch.long)
    result = _sample_thickness(white, n, v, t, torch.ones(1), adj)
    torch.testing.assert_close(result, _profiles([90.]), atol=1.e-5, rtol=0)
    torch.testing.assert_close(_sample_thickness(white, -n, v, t, torch.ones(1), adj), t)


def test_repair_fixes_turn_without_moving_stationary_vertices():
    target = torch.tensor([[[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]]]).repeat(2, 1, 1)
    f = torch.tensor([[0, 1, 2]])
    state = target.clone()
    state[0, 2, 1] = -.1
    # A non-defect face must regain a positive projected area.
    out = _preserve_orientation(state, target, f, torch.zeros(3, dtype=torch.bool))
    assert (_face_normals(out, f) * _face_normals(target, f)).sum(-1).min() > 0
    torch.testing.assert_close(out[1], target[1])
    torch.testing.assert_close(out[0, :2], target[0, :2])
    # Existing defect faces are handled by the collision solver.
    same = _preserve_orientation(state, target, f, torch.tensor([False, False, True]))
    torch.testing.assert_close(same, state)


@pytest.mark.parametrize("device", ["cpu"] + (["cuda"] if torch.cuda.is_available() else []))
def test_two_adjacent_inverted_triangles_share_a_moving_corner(device):
    # Both triangles need to move corner 0. Every other point is stationary.
    target = torch.tensor([[[0., 0., 0.], [1., 0., 0.], [1., 1., 0.],
                            [0., 1., 0.]]], device=device).repeat(2, 1, 1)
    faces = torch.tensor([[0, 1, 2], [0, 2, 3]], device=device)
    mask = torch.zeros(4, dtype=torch.bool, device=device)
    state = target.clone()
    state[:, 0, :2] = 1.1
    ref = _face_normals(target, faces)
    assert ((_face_normals(state, faces) * ref).sum(-1) < 0).all()
    out = _preserve_orientation(state, target, faces, mask)
    assert ((_face_normals(out, faces) * ref).sum(-1) > 0).all()
    assert torch.equal(out[:, 1:], target[:, 1:])
    for _ in range(3):
        assert torch.equal(out, _preserve_orientation(state, target, faces, mask))


@pytest.mark.parametrize("dtype", [np.int32, np.int64, np.uint32, ">i4"])
def test_packed_edges_match_unordered_pairs(dtype):
    tetra = np.array([[0, 1, 2], [2, 1, 3], [1, 3, 0], [2, 0, 3]], dtype=dtype)
    for f in (tetra, tetra[:-1], np.vstack([tetra, tetra[:1]])):
        edges = np.sort(np.stack((f, np.roll(f, -1, axis=1)), axis=-1).reshape(-1, 2), axis=1)
        _, counts = np.unique(edges, axis=0, return_counts=True)
        assert _edge_incidence(f, 4) == (len(counts), int(np.count_nonzero(counts != 2)))
    with pytest.raises(ValueError):
        _edge_incidence(tetra, 3)
    with pytest.raises(ValueError):
        _edge_incidence(tetra.astype(float), 4)
