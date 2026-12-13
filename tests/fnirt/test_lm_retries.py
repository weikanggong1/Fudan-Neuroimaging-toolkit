"""LM retries must change damping while preserving the accepted objective."""

import nibabel as nib
import numpy as np
import torch

import fnit.fnirt.registration as reg
from fnit.fnirt.optimizer import PCGReport


def test_lm_retries_keep_value_only_cost_and_freeze_linearization(monkeypatch):
    x, y, z = np.indices((10, 11, 12))
    image = nib.Nifti1Image((1 + x + y + z).astype(np.float32), np.diag([-2., 2., 2., 1.]))
    config = reg.GMFNIRTConfig(
        subsampling=(1,), maximum_iterations=(1,), input_fwhm_mm=(0.,),
        reference_fwhm_mm=(0.,), regularization=(30.,),
        estimate_intensity=(False,), apply_reference_mask=(False,),
    )
    objective = iter((10., 11., 9.))
    damping_diagonals = []
    weights = []
    evaluate = reg._LevelSystem.evaluate

    def observed(self, *args, **kwargs):
        state = evaluate(self, *args, **kwargs)
        if kwargs.get("derivatives", False):
            weights.append(state["effective_lambda"])
            # Distinguish the cost of derivative interpolation from the
            # accepted value-only objective without relying on a tie.
            state["cost"] = state["cost"].new_tensor(12.)
        else:
            cost = next(objective)
            state["ssd"] = state["ssd"].new_tensor(cost)
            state["cost"] = state["cost"].new_tensor(cost)
        return state

    def solve(matvec, rhs, *, diagonal, **kwargs):
        damping_diagonals.append(diagonal.clone())
        return torch.zeros_like(rhs), PCGReport(1, True, 0.)

    monkeypatch.setattr(reg._LevelSystem, "evaluate", observed)
    monkeypatch.setattr(reg, "preconditioned_conjugate_gradient", solve)
    result = reg.TorchFNIRT(device="cpu", config=config)(image, image, np.eye(4))
    level = result.qc["levels"][0]
    assert level["attempts"] == 2
    assert level["accepted_iterations"] == 1
    assert level["cost"] == 9.
    assert weights == [300.]
    assert len(damping_diagonals) == 2
    torch.testing.assert_close(damping_diagonals[1], damping_diagonals[0] * (2. / 1.1))


def test_first_level_of_each_process_has_five_topology_attempts(monkeypatch):
    image = nib.Nifti1Image(np.ones((10, 11, 12), dtype=np.float32), np.diag([-2., 2., 2., 1.]))
    config = reg.GMFNIRTConfig(
        subsampling=(1,) * 4, maximum_iterations=(0,) * 4, input_fwhm_mm=(0.,) * 4,
        reference_fwhm_mm=(0.,) * 4, regularization=(30.,) * 4,
        estimate_intensity=(False,) * 4, apply_reference_mask=(False,) * 4,
        process_stages=(1, 1, 2, 3),
    )
    limits = []
    force = reg._force_jacobian_range
    calls = []
    jacobian = reg._spline_jacobian

    def trace(*args, **kwargs):
        calls.append(1)
        return jacobian(*args, **kwargs)

    def record(*args, **kwargs):
        limits.append(args[7])
        return force(*args, **kwargs)

    monkeypatch.setattr(reg, "_force_jacobian_range", record)
    monkeypatch.setattr(reg, "_spline_jacobian", trace)
    reg.TorchFNIRT(device="cpu", config=config)(image, image, np.eye(4))
    assert limits == [5, 10, 5, 5]
    assert len(calls) == 5  # Four topology checks plus the output nonlinear Jacobian.
