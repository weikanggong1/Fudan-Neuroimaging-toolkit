"""Local recovery control flow on CPU. These fixtures are not benchmark data."""
from types import SimpleNamespace

import pytest
import torch

pytest.importorskip("triton")
from fnit.recon_all import mesh_pair_repair_gpu as repair
from fnit.recon_all.mesh_collisions_gpu import Solver


CLEAR = [0, 0, 0, 0]
CROSSING = [1, 2, 0, 0]
RESIDUAL = [2, 3, 1, 0]


def _case(*, enable=True, moved=True):
    graph = SimpleNamespace(faces=torch.tensor([[0, 1, 2]]))
    solver = Solver(graph, local_mesh_repair=enable)
    white = torch.arange(24, dtype=torch.float32).reshape(2, 4, 3)
    pial = white + 1
    solver.intersections = lambda x: torch.zeros(len(x), dtype=torch.bool)

    def separate(x, y, *, previous):
        if torch.equal(x, white[0]):
            return x, y, [CLEAR], 0
        # Simulate a local separation that moved just the outer shell.
        return x, y + (.5 if moved else 0.), [CROSSING, RESIDUAL], 0

    solver.separate = separate
    solver._untangle_initial = lambda *args: (None, {"passes": 48})
    return solver, (white, pial)


@pytest.mark.parametrize("success_at", [1, 2, None])
def test_accept_only_successful_repair_and_preserve_diagnostics(monkeypatch, success_at):
    solver, pair = _case()
    w, p = pair
    calls = []

    def attempt(current, white, pial):
        assert current is solver
        calls.append(len(calls) + 1)
        assert torch.equal(white, w[1])
        assert torch.equal(pial, p[1] + (.5 if len(calls) == 1 else 0.))
        if len(calls) == success_at:
            return (white + .1, pial + .1), {"passed": True, "final": CLEAR}
        return None, {"passed": False, "reason": "no_clear_seed"}

    monkeypatch.setattr(repair, "repair_remaining_pair", attempt)
    (out_w, out_p), report = solver.finish(pair, pair)
    assert len(calls) == (1 if success_at == 1 else 2)
    assert torch.equal(out_w[0], w[0]) and torch.equal(out_p[0], p[0])
    assert "lh.initial_repair" not in report
    assert report["rh.post_separation_retry"]["passed"] is (success_at == 1)
    if success_at == 1:
        assert "rh.pre_separation_retry" not in report
    else:
        assert report["rh.pre_separation_retry"]["passed"] is (success_at == 2)
    assert report["rh.initial_repair"]["original_residual"] == RESIDUAL
    assert report["rh.between"]["final"] == (CLEAR if success_at else RESIDUAL)
    assert report["rh.white"]["residual_vertices"] == (0 if success_at else 1)
    assert torch.equal(out_w[1], w[1] + (.1 if success_at else 0.))
    expected = p[1] if success_at == 2 else p[1] + .5
    assert torch.equal(out_p[1], expected + (.1 if success_at else 0.))


@pytest.mark.parametrize("moved,reason", [
    (False, "geometry"), (True, "nonfinite"), (True, "incomplete_working_set"),
])
def test_do_not_retry_identical_or_unreliable_inputs(monkeypatch, moved, reason):
    solver, pair = _case(moved=moved)
    attempts = []

    def decline(*args):
        attempts.append(True)
        return None, {"passed": False, "reason": reason}

    monkeypatch.setattr(repair, "repair_remaining_pair", decline)
    _, report = solver.finish(pair, pair)
    assert len(attempts) == 1
    assert "rh.pre_separation_retry" not in report
    assert report["rh.between"]["final"] == RESIDUAL


@pytest.mark.parametrize("refinement", [True, False])
def test_no_local_retry_during_refinement_or_when_disabled(monkeypatch, refinement):
    solver, pair = _case(enable=refinement)
    monkeypatch.setattr(repair, "repair_remaining_pair", lambda *args: pytest.fail("unexpected retry"))
    _, report = solver.finish(pair, pair, refinement=refinement)
    assert report["rh.between"]["final"] == RESIDUAL
