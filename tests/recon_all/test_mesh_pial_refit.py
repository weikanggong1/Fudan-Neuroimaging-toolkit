from types import SimpleNamespace

import pytest
import torch

from fnit.recon_all import mesh_refinement_gpu as refinement


def test_damped_pial_update_sign_width_and_local_scale():
    value = torch.tensor([[30., 32., 34., 90., 30.], [45., 43., 41., 11., 25.]])
    slope = torch.tensor([[20., 20., 20., 0., 20.], [10., 10., 10., -5., 10.]])
    distance = torch.tensor([[2., 2., 2., 2., .3]]).expand(2, -1)
    graph = SimpleNamespace(mean=lambda x, level: x)
    step = refinement._pial_profile_step(
        value + slope*.5, value, value - slope*.5, distance, graph)
    expected = torch.tensor([[-.05, 0., .05, 0., 0.], [.1, 0., -.1, 0., 0.]])
    torch.testing.assert_close(step[..., 0], expected)


def test_pial_profile_detects_missing_support_in_one_hemisphere():
    value = torch.full((2, 6), 45.)
    inner = value.clone()
    inner[0] += 16.
    with pytest.raises(ValueError, match="pial intensity"):
        refinement._pial_profile_step(inner, value, value, torch.ones_like(value)*2., None)


def test_final_pial_refit_rechecks_intersections(monkeypatch):
    white = torch.zeros(2, 3, 3)
    pial = white.clone()
    pial[..., 2] = 2.
    samples = torch.tensor([[40., 30., 20.], [40., 30., 20.], [70., 60., 50.]])
    monkeypatch.setattr(refinement, "_sample", lambda image, coords: samples.expand(2, -1, -1))
    monkeypatch.setattr(refinement, "normals", lambda x, graph: pial * .5)
    graph = SimpleNamespace(mean=lambda x, level: x)

    def check(base, proposed, *, refinement):
        assert refinement and proposed[0] is white and base[1] is pial
        assert torch.equal(base[1][..., :2], proposed[1][..., :2])
        torch.testing.assert_close(proposed[1][:, 2, 2], torch.full((2,), 2.18))
        return base, {"rolled_back": True}

    result, qc = refinement._refit_pial((white, pial), None, SimpleNamespace(graph=graph, finish=check))
    assert qc["rolled_back"] and result[1] is pial
