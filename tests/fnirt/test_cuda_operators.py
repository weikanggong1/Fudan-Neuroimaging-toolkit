"""Check CUDA arithmetic and ordered updates. No benchmark uses these fixtures."""

import numpy as np
import pytest
import torch

from fnit.fnirt import registration, topology


pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


@pytest.mark.parametrize("derivatives", [False, True])
@pytest.mark.parametrize("retain", [False, True])
def test_cuda_sample_handles_noncontiguous_data_and_edges(derivatives, retain):
    rng = np.random.default_rng(332)
    data = torch.tensor(rng.normal(size=(11, 12, 9)), dtype=torch.float32, device="cuda").mT
    coords = torch.tensor(rng.uniform(-1., 13., size=(3, 2, 1000)),
                          dtype=torch.float32, device="cuda")
    coords[:, 0, :5] = torch.tensor([[0, 10, 10.1, -1e-8, -2e-8],
                                      [0, 8, 7.4, 0.1, 3],
                                      [0, 11, 1, 2, 4]], device=data.device)
    actual = registration._trilinear_sample(data, coords, derivatives=derivatives, retain_extrapolated=retain)
    # A differentiable volume selects the uncompiled PyTorch oracle.
    expected = registration._trilinear_sample(data.requires_grad_(), coords, derivatives=derivatives, retain_extrapolated=retain)
    for a, b in zip(actual, expected):
        if b is None:
            assert a is None
        else:
            torch.testing.assert_close(a, b, rtol=0, atol=0)


@pytest.mark.parametrize("scale", [False, True])
def test_cuda_normal_product_preserves_weight_and_spatial_precision(scale):
    from fnit.fnirt._cuda import available
    if not available("cuda"):
        pytest.skip("NVRTC unavailable")
    from fnit.fnirt._registration_cuda import normal_product

    rng = torch.Generator().manual_seed(117)
    field = torch.randn((3, 8, 5, 9), generator=rng, dtype=torch.float64).cuda().mT
    gradient = torch.randn(field.shape, generator=rng, dtype=torch.float32).cuda()
    weights = torch.stack([gradient[i]*gradient[j] for i in range(3) for j in range(i, 3)])
    cross = gradient.double() if scale else None
    step = field.new_tensor(-0.041) if scale else None
    result = normal_product(field, weights, cross, step, 127)
    expected = torch.zeros_like(field)
    for i in range(3):
        for j in range(3):
            expected[i] += (gradient[i]*gradient[j]).double() * field[j]
        if scale:
            expected[i] += cross[i] * step
    torch.testing.assert_close(result, expected/127, rtol=1.e-15, atol=1.e-17)


def test_cuda_limiter_keeps_serial_order_on_overlapping_corners():
    rng = torch.Generator().manual_seed(71)
    gradient = torch.rand((9, 6, 7, 5), generator=rng) - .5
    jacobians = torch.ones(8, 5, 6, 4)
    jacobians[:, 1:3, 2:4, 2] = 0.
    jacobians[::2, 3, 3, 1] = 4.
    expected = topology.limit_gradient(gradient.clone(), jacobians, .2, 3.)
    actual = topology.limit_gradient(gradient.cuda(), jacobians.cuda(), .2, 3.)
    torch.testing.assert_close(actual.cpu(), expected, atol=2e-7, rtol=0)
    untouched = topology.limit_gradient(gradient.cuda(), torch.ones_like(jacobians).cuda(), .2, 3.)
    assert torch.equal(untouched.cpu(), gradient)


@pytest.mark.parametrize("channels", [1, 3])
def test_banded_bending_and_baseline_use_same_derivative_axes(channels):
    from fnit.fnirt.spline import BendingOperator
    args = ((29, 28, 19), (2, 3, 1), (2.1, 1.3, 3.2))
    op = BendingOperator(*args, device="cuda", dtype=torch.float64, execution="optimized")
    oracle = BendingOperator(*args, device="cuda", dtype=torch.float64, execution="reference")
    coeff = torch.randn((channels, *op.control_shape), dtype=torch.float64, device="cuda")
    torch.testing.assert_close(op.normal(coeff), oracle.normal(coeff), atol=1.e-12, rtol=1.e-12)


def test_cuda_physical_topology_check_and_projection():
    rng = torch.Generator().manual_seed(87)
    shape = (16, 18, 10)
    voxels = (4., 4., 4.0001)
    axes = [torch.arange(n) * step for n, step in zip(shape, voxels)]
    warp = torch.stack(torch.meshgrid(*axes, indexing="ij"))
    warp[:, 2:5, 2:5, 2:5] += 4 * torch.randn((3, 3, 3, 3), generator=rng)
    cpu = topology.jacobian_check(warp, voxels)
    gpu = topology.jacobian_check(warp.cuda(), voxels)
    torch.testing.assert_close(gpu.cpu(), cpu, rtol=2e-6, atol=2e-6)
    projected, qc = topology.constrain_topology(warp.cuda(), voxels, .2, 5., 2)
    assert qc["final"] == topology.jacobian_stats(topology.jacobian_check(projected, voxels), .2, 5.)
