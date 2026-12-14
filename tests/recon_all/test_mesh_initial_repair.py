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


@pytest.mark.parametrize("clear_after", [0, 24, 25, None])
def test_crossing_repair_switches_only_for_persistent_contacts(monkeypatch, clear_after):
    """Script the hit masks and check both the update and whole-pair rescreen."""
    from fnit.recon_all import mesh_collisions_gpu as collision
    from fnit.recon_all import mesh_deform_gpu as deformation

    class Graph:
        def mean(self, x, level):
            assert level == 7
            return x

    solver = object.__new__(Solver)
    solver.graph = Graph()
    solver.faces = None
    solver._smooth = lambda x, mask: x
    monkeypatch.setattr(collision, "Grid", lambda x, faces: x)
    # With the columns already separated along z, the first 24 signed
    # updates make no change. Different shell normals must be used next.
    def normal(x, graph):
        direction = (0., 0., 1.) if x[0, 2] < .9 else (0., 1., 0.)
        return x.new_tensor(direction).expand_as(x)

    monkeypatch.setattr(deformation, "normals", normal)
    checks = []

    def intersections(x, grid, same=True):
        step = len(checks) // 4
        checks.append(same)
        hit = torch.zeros(len(x), dtype=torch.bool)
        if not same and (clear_after is None or step < clear_after):
            hit[0] = True
        return hit if same else (hit, hit)

    solver.intersections = intersections
    white = torch.zeros(4, 3)
    pial = white + torch.tensor([0., 0., 1.])
    result, details = solver._untangle_initial(white, pial)
    n = clear_after if clear_after is not None else 48
    assert checks == [False, False, True, True] * (n + 1)
    assert details["passes"] == n
    if clear_after is None:
        assert result is None
        return
    assert details["final"] == [0, 0, 0, 0]
    w, p = result
    if clear_after <= 24:
        assert torch.equal(w, white) and torch.equal(p, pial)
    else:
        assert torch.equal(w[1:], white[1:]) and torch.equal(p[1:], pial[1:])
        torch.testing.assert_close(w[0], torch.tensor([0., 0., -.1]))
        torch.testing.assert_close(p[0], torch.tensor([0., .1, 1.]))
        assert details["touched"] == 1


@pytest.mark.parametrize("folded", [False, True])
def test_separation_preserves_unmarked_vertices_and_damps_folded_patches(monkeypatch, folded):
    from fnit.recon_all import mesh_collisions_gpu as collision
    from fnit.recon_all import mesh_deform_gpu as deformation

    class Graph:
        def mean(self, x, level):
            return x

    solver = object.__new__(Solver)
    solver.graph = Graph()
    solver.faces = None
    smooth = []
    checks = []

    def relax(x, mask):
        smooth.append(mask.clone())
        return x

    def intersections(x, grid, same=True):
        step = len(checks) // 4
        checks.append(same)
        hit = torch.zeros(len(x), dtype=torch.bool)
        if step < 25 and (not same or (folded and step == 24)):
            hit[0] = True
        return hit if same else (hit, hit)

    solver._smooth = relax
    solver.intersections = intersections
    monkeypatch.setattr(collision, "Grid", lambda x, faces: x)
    monkeypatch.setattr(deformation, "normals", lambda x, g: x.new_tensor([0., 0., 1.]).expand_as(x))
    white = torch.zeros(4, 3)
    pial = white + torch.tensor([0., 0., 1.])
    (w, p), record = solver._untangle_initial(white, pial)
    assert record["passes"] == 25 and record["final"] == [0] * 4
    assert checks == [False, False, True, True] * 26
    assert len(smooth) == 2 * 24 + (6 if folded else 4)
    assert not any(mask[1:].any() for mask in smooth)
    step = .08 if folded else .10
    torch.testing.assert_close(w[0, 2], torch.tensor(-step))
    torch.testing.assert_close(p[0, 2], torch.tensor(1. + step))
    assert torch.equal(w[1:], white[1:]) and torch.equal(p[1:], pial[1:])
