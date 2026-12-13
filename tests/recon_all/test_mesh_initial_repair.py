"""Regression checks for rejected pre-refinement cortical shells."""
import pytest
import torch

pytest.importorskip("triton")
from fnit.recon_all.mesh_collisions_gpu import Solver


@pytest.mark.parametrize("recover", [True, False])
def test_initial_shells_can_only_be_replaced_by_a_screened_patch(recover):
    w = torch.arange(24, dtype=torch.float32).reshape(2, 4, 3)
    p = w + 1
    solver = object.__new__(Solver)
    solver.intersections = lambda x: torch.zeros(4, dtype=torch.bool)
    zeros = [0, 0, 0, 0]
    residual = [2, 3, 1, 0]
    attempts = []

    def separate(x, y, previous):
        if x[0, 0] == 0:
            return x, y, [zeros], 0
        return x+3, y+3, [zeros, residual], 0

    def repair(x, y):
        attempts.append(True)
        assert torch.equal(x, w[1]) and torch.equal(y, p[1])
        if not recover:
            return None, {"passes": 24}
        return (x+.25, y+.25), {"passes": 3, "final": zeros}

    solver.separate = separate
    solver._untangle_initial = repair
    (white, pial), report = solver.finish((w, p), (w, p))
    assert len(attempts) == 1
    assert torch.equal(white[0], w[0]) and torch.equal(pial[0], p[0])
    assert torch.equal(white[1], w[1]+(.25 if recover else 3.))
    assert report["rh.initial_repair"]["passed"] is recover
    assert report["rh.initial_repair"]["original_residual"] == residual
    assert report["rh.between"]["final"] == (zeros if recover else residual)
    assert report["rh.between"]["passes"] == (4 if recover else 25)


def test_refinement_cannot_apply_initial_repair():
    solver = object.__new__(Solver)
    solver.intersections = lambda x: torch.zeros(len(x), dtype=torch.bool)
    solver.separate = lambda x, y, previous: (x, y, [[1, 2, 0, 0]], 0)
    solver._untangle_initial = lambda *args: pytest.fail("invalid refinement repair")
    shells = (torch.zeros(2, 4, 3), torch.ones(2, 4, 3))
    _, report = solver.finish(shells, shells, refinement=True)
    assert report["lh.between"]["final"] == [1, 2, 0, 0]
