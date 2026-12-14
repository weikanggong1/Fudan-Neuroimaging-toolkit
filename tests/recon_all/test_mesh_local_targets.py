from types import SimpleNamespace

import pytest
import torch

from fnit.recon_all import mesh_refinement_gpu as refinement


class Ring:
    @staticmethod
    def mean(x, level):
        assert level == 7
        return .5 * (x.roll(1, 1) + x.roll(-1, 1))


def test_local_t1_step_excludes_unmarked_profiles_per_side():
    value = torch.tensor([[30., 30., 255., 30., 30.], [75., 75., 75., 0., 75.]])
    distance = torch.full_like(value, 2.)
    step = refinement._local_target_step(value + 10., value, value - 10., distance, Ring)
    torch.testing.assert_close(step, torch.zeros_like(step), rtol=0, atol=1.e-6)


def test_local_t1_step_respects_direction_thin_ribbon_and_bounds():
    value = torch.tensor([[35., 35., 80., 35., 35., 35., 35.]])
    distance = torch.full_like(value, 2.)
    distance[0, 1] = .5
    step = refinement._local_target_step(value + 10., value, value - 10., distance, Ring)
    assert step[0, 1] == 0 and step[0, 2] > 0 and step[0, 4] < 0
    assert step.abs().max() <= .18


def test_local_t1_step_requires_reliable_profiles_on_both_sides():
    value = torch.tensor([[45., 45., 45.], [0., 0., 0.]])
    with pytest.raises(ValueError, match="no usable local"):
        refinement._local_target_step(value + 10., value, value - 10., value, Ring)


def test_local_t1_pair_has_fresh_intersection_screen(monkeypatch):
    white = torch.zeros(2, 7, 3)
    pial = white.clone()
    pial[..., 2] = 2.
    profiles = torch.tensor([[35., 35., 40., 35., 35., 35., 35.]]).expand(2, -1)
    samples = torch.stack((profiles + 10., profiles, profiles - 10.), dim=2)
    monkeypatch.setattr(refinement, "_sample", lambda image, pos: image)
    monkeypatch.setattr(refinement, "normals", lambda xyz, graph: pial*.5)

    def screen(base, proposed, *, refinement):
        assert refinement and base[0] is white and base[1] is pial
        for xyz, candidate in zip(base, proposed):
            assert torch.equal(xyz[..., :2], candidate[..., :2])
            assert torch.all(candidate[:, 2, 2] > xyz[:, 2, 2])
        return base, {"screened": True}

    solver = SimpleNamespace(graph=Ring, finish=screen)
    result, qc = refinement._refit_local_targets((white, pial), samples, samples, solver)
    assert qc["screened"] and result[0] is white
