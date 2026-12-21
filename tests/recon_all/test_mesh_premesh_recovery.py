"""Exercise the single-surface rollback schedule without a CUDA query kernel."""
from types import SimpleNamespace

import pytest
import torch

pytest.importorskip("triton")
from fnit.recon_all.mesh_topology_gpu import _checked_premesh_fit


def _case(clear_at, n=800):
    # A ring for controlled graph distances and one triangle to test orientation.
    index = torch.arange(n)
    adjacent = torch.stack((index.roll(1), index.roll(-1)), dim=1)
    ctx = SimpleNamespace(one=adjacent, one_valid=torch.ones_like(adjacent, dtype=torch.bool))
    prior = torch.zeros((n, 3))
    prior[1, 0] = prior[2, 1] = 1.
    faces = torch.tensor([[0, 1, 2]])
    shift = torch.zeros_like(prior)
    shift[:, 2] = .25
    solver = SimpleNamespace(checks=0)

    def intersections(proposed):
        assert proposed.shape == prior.shape
        solver.checks += 1
        mask = torch.zeros(n, dtype=torch.bool)
        if clear_at is not None:
            mask[0] = proposed[clear_at, 2] != 0.
        return mask

    solver.intersections = intersections
    return prior, faces, shift, ctx, solver


@pytest.mark.parametrize("radius,steps", [(1, 4), (2, 8), (4, 16), (5, 20), (6, 21), (11, 26)])
def test_premesh_only_reverts_local_patch_and_checks_last_update(radius, steps):
    prior, faces, shift, ctx, solver = _case(radius)
    expected = prior + shift
    expected[:radius+1] = prior[:radius+1]
    expected[-radius:] = prior[-radius:]
    result, stats = _checked_premesh_fit(prior, faces, shift, ctx, solver)
    assert torch.equal(result, expected)
    assert solver.checks == steps + 1
    assert stats["backtracks"] == steps
    if steps < 20:
        assert "extra_rollback_vertices" not in stats
    else:
        assert stats["extra_rollback_vertices"] == 2 * (radius - 5)


def test_premesh_accepts_clean_fit_without_extra_passes():
    prior, faces, shift, ctx, solver = _case(None)
    expected = prior + shift
    result, stats = _checked_premesh_fit(prior, faces, shift, ctx, solver)
    assert torch.equal(result, expected)
    assert solver.checks == 1
    assert stats == {"backtracks": 0, "mean_shift_mm": .25}


def test_premesh_backtracks_reversed_and_collapsed_faces():
    prior, faces, shift, ctx, solver = _case(None)
    shift[1, 0] = -2.
    result, stats = _checked_premesh_fit(prior, faces, shift, ctx, solver)
    assert stats["backtracks"] == 2
    assert result[1, 0] == .5
    assert result[3, 2] == .25


@pytest.mark.parametrize("radius,n", [(12, 800), (6, 99), (7, 199)])
def test_premesh_rejects_unresolved_or_excessive_rollback(radius, n):
    # Radius 12 exceeds the step limit. The other cases would revert more
    # than two percent of vertices in one pass or across two passes.
    with pytest.raises(ValueError, match="could not resolve intersections in premesh fit"):
        _checked_premesh_fit(*_case(radius, n))


def test_premesh_requires_nonzero_fit_even_when_crossings_clear():
    prior, faces, shift, ctx, solver = _case(5)
    shift[6:-5] = 0.
    with pytest.raises(ValueError, match="no template support"):
        _checked_premesh_fit(prior, faces, shift, ctx, solver)
