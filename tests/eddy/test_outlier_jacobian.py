"""Check the common validity rule for prediction and slice replacement."""

import pytest
import torch

from fnit.eddy.fsl2111_strict import pipeline


@pytest.mark.parametrize("device", ["cpu"] + (["cuda:0"] if torch.cuda.is_available() else []))
def test_prediction_and_replacement_use_same_inverse_jacobian_limit(device, monkeypatch):
    shape = (9, 1, 2)
    jac = torch.tensor([-1, 0, 0.01, 1, 3, 3.001, torch.nan, torch.inf, 2],
                       device=device).view(9, 1, 1).expand(shape)
    inside = torch.ones_like(jac, dtype=torch.bool)
    inside[-1] = False
    coords = torch.zeros((3, *shape), device=device)
    prediction = jac * 5
    monkeypatch.setattr(pipeline, "model_to_scan",
                        lambda *a, **kw: (prediction, inside, jac, coords))
    monkeypatch.setattr(pipeline, "sample_linear_mask",
                        lambda mask, *a, **kw: mask)

    values, valid, _ = pipeline._outlier_prediction()
    selected = torch.zeros_like(inside)
    selected[2:5] = True
    assert torch.equal(valid, selected)
    assert torch.equal(values, torch.where(selected, prediction, 0))
    assert torch.isfinite(values).all()

    class GP:
        def predict(self, local, exclude):
            assert local == 0 and exclude
            return prediction

    work = torch.full((2, *shape), 7.0, device=device)
    expected = work.clone()
    expected[1, 2:4, :, 1] = prediction[2:4, :, 1]
    common = torch.ones_like(inside)
    common[4] = False
    flags = torch.tensor([[False, True]], device=device)
    params = torch.zeros((2, 16), device=device)
    touched = pipeline._replace_outliers(
        flags, [1], work, GP(), params, None, [0, 0], [1, 1],
        (1, 1, 1), 1e-8, common, {}, 0.99)
    assert touched == {0: [1]}
    assert torch.equal(work, expected)


@pytest.mark.parametrize("step", [0.5, 1.0])
def test_shell_simplex_starts_at_b0_with_physical_units(monkeypatch, step):
    import math
    from types import SimpleNamespace
    import numpy as np
    from fnit.eddy.fsl2111_strict import shell_alignment

    def inspect(cost, x0, method, options):
        assert method == "Nelder-Mead"
        vertices = options["initial_simplex"]
        np.testing.assert_array_equal(vertices[0], np.zeros(6))
        np.testing.assert_allclose(vertices[1:], np.diag([step] * 3 + [math.radians(step)] * 3))
        return SimpleNamespace(x=x0)

    monkeypatch.setattr(shell_alignment, "minimize", inspect)
    data = torch.arange(12**3, dtype=torch.float32).reshape(12, 12, 12)
    fit = shell_alignment.register_shell_mean(
        data, data, data > 0, (2, 2, 2), step=step)
    assert torch.equal(fit, torch.zeros(6))
