"""Test the joint intensity model in physical polynomial coordinates."""

import nibabel as nib
import numpy as np
import pytest
import torch

import fnit.fnirt.registration as reg
from fnit.fnirt.optimizer import preconditioned_conjugate_gradient as pcg


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA unavailable"))])
def test_joint_pcg_matches_unscaled_parameter_system(device):
    rng = torch.Generator().manual_seed(123)
    n = 12
    a = torch.randn(n, n, dtype=torch.float64, generator=rng)
    h = (a.T @ a + 5 * torch.eye(n, dtype=torch.float64)).to(device)
    b = torch.randn(n, dtype=torch.float64, generator=rng).to(device)
    scale = reg._joint_residual_scale(b, 5)
    expected = torch.ones_like(b)
    expected[-5:] = b.new_tensor([.01, 1., 100., 10000., 1000000.])
    assert torch.equal(scale, expected)
    # Compute the reference solution in the original monomial coordinates.
    original = h * expected[:, None] * expected[None, :]
    step, raw = pcg(lambda v: original @ v, b * expected, diagonal=original.diag())
    _, legacy = pcg(lambda v: h @ v, b, diagonal=h.diag())
    kwargs = {"cuda_graph": True} if device == "cuda" else {}
    new_step, report = pcg(lambda v: h @ v, b, diagonal=h.diag(),
                           residual_scale=scale, **kwargs)
    assert raw.converged and report.converged
    assert raw.iterations == report.iterations != legacy.iterations
    assert report.relative_residual == pytest.approx(raw.relative_residual, abs=1e-10)
    torch.testing.assert_close(new_step, expected * step, atol=1e-11, rtol=1e-11)


@pytest.mark.parametrize("fitting", [False, True])
def test_only_variable_bias_has_regularization_cost(monkeypatch, fitting):
    class StopAfterAssembly(Exception):
        pass

    def record(deformation, bias_bases, bias_bending, bias_lambda, polynomial_order):
        assert bias_lambda == (10000. if fitting else 0.)
        raise StopAfterAssembly

    monkeypatch.setattr(reg, "_JointT1System", record)
    config = reg.FNIRTConfig(estimate_intensity=(fitting, False, False, False))
    image = nib.Nifti1Image(np.ones((12, 13, 14), dtype=np.float32), np.diag([-2., 2., 2., 1.]))
    with pytest.raises(StopAfterAssembly):
        reg.TorchFNIRT(config=config)(image, image, np.eye(4))
