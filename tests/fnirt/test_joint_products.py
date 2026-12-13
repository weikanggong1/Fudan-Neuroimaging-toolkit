"""Check the two mixed-precision intensity paths and joint normal equations."""

import numpy as np
import pytest
import torch

from fnit.fnirt.registration import _JointT1System, _LevelSystem
from fnit.fnirt.spline import BendingOperator, fsl_control_shape, spline_bases


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA unavailable"))])
def test_joint_normal_against_explicit_polynomial_columns(device):
    shape = (6, 5, 6)
    spacing = (3, 3, 3)
    options = {"device": device, "dtype": torch.float64}
    axes = torch.stack(torch.meshgrid(*(torch.arange(n) for n in shape), indexing="ij")).float()
    fixed = (34.135 + 15.122 * axes[0] + 9.89 * axes[1] + 3.47 * axes[2]).to(device)
    moving = (fixed * 0.87 + 9.56).float()
    mask = (axes[0] < 5).to(device)
    bases = spline_bases(shape, spacing, (1, 1, 1), **options)
    bending = BendingOperator(shape, spacing, (1, 1, 1), **options)
    level = _LevelSystem(
        moving, fixed, mask, None, torch.eye(4, device=device), axes.to(device),
        torch.eye(4, device=device), bases, bending, 0.0, False, False,
    )
    joint = _JointT1System(level, bases, bending, 0.0, 5)
    coefficients = torch.zeros((3, *fsl_control_shape(shape, spacing)), **options)
    beta = torch.linspace(0.68, 1.15, coefficients[0].numel(), **options).reshape_as(coefficients[:1])
    poly = torch.tensor([0.03, 1.024, -0.051, 0.056, -0.011], **options)
    state, gradient, matvec, diagonal = joint.linearize(coefficients, poly, beta, fit_intensity=True)

    # Explicit voxel-by-coefficient matrix in x-fastest coefficient order.
    b = np.einsum("xi,yj,zk->xyzkji", *(axis.cpu().numpy() for axis in bases))
    b = b.reshape(-1, beta.numel())
    bias64 = b @ beta.cpu().numpy().transpose(0, 3, 2, 1).ravel()
    bias = bias64.astype(np.float32)
    reference = fixed.cpu().numpy().ravel()
    scale = np.array([100.0, 1.0, 0.01, 0.0001, 0.000001])
    physical = scale * poly.cpu().numpy()
    mapped = np.full_like(reference, physical[0])
    derivative = mapped.copy()
    powers = [np.ones_like(reference)]
    power64 = np.ones_like(reference, dtype=float)
    for coefficient in physical[1:]:
        power64 *= reference
        mapped = (mapped.astype(float) + coefficient * power64).astype(np.float32)
        powers.append(powers[-1] * reference)
        derivative += np.float32(coefficient) * powers[-1]
    mapped = (mapped * bias64).astype(np.float32)
    residual = (moving.cpu().numpy().ravel() - mapped) * mask.cpu().numpy().ravel()
    np.testing.assert_array_equal(state["residual"].cpu().numpy().ravel(), moving.cpu().numpy().ravel() - mapped)
    count = state["count"]
    rhs = [(bias * residual).sum(dtype=float)]
    for power in powers[1:]:
        rhs.append((power.astype(float) * bias * residual).sum())
    np.testing.assert_allclose(gradient[-5:].cpu().numpy(), -scale * rhs / count, rtol=2e-12)
    np.testing.assert_allclose(gradient[-5-beta.numel():-5].cpu().numpy(),
                               -(b.T @ (derivative * residual)) / count, atol=1e-11, rtol=2e-12)

    voxels = mask.cpu().numpy().ravel()
    image_gradient = state["gradient_fsl"].cpu().numpy().reshape(3, -1)
    monomials = np.stack([reference.astype(float)**k for k in range(5)])
    features = monomials * bias * scale[:, None]
    gram = (features * voxels) @ features.T / count
    columns = []
    for k, power in enumerate(powers):
        parts = [-(b.T @ (row * (bias * power) * voxels)) for row in image_gradient]
        parts.append(b.T @ (derivative * bias * power * voxels))
        columns.append(np.concatenate(parts) * scale[k] / count)
    expected = np.vstack((np.stack(columns, axis=1), gram))
    actual = torch.stack([matvec(row) for row in torch.eye(5, gradient.numel(), **options).roll(-5, 1)], dim=1)
    np.testing.assert_allclose(actual.cpu().numpy(), expected, atol=5e-11, rtol=5e-12)
    np.testing.assert_allclose(diagonal[-5:].cpu().numpy(), gram.diagonal(), rtol=2e-12)
    probe = torch.linspace(-0.13, 0.06, gradient.numel(), **options)
    np.testing.assert_allclose(matvec(probe)[-5:].cpu().numpy(), probe.cpu().numpy() @ expected,
                               atol=5e-11, rtol=5e-12)
