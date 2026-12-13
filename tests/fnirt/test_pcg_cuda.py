"""Logical PCG stopping points and CUDA replay must agree with eager execution."""

import os

import pytest
import torch

from fnit.fnirt._pcg_cuda import _advance
from fnit.fnirt.optimizer import preconditioned_conjugate_gradient as pcg

from .test_lossless_execution import _case


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("failure", [None, 0., -1., float("nan"), float("inf")])
def test_queued_steps_freeze_first_stop_and_ignore_bad_denominators(dtype, failure):
    rhs = torch.tensor([2., -1., 3., 5.], dtype=dtype)
    diagonal = torch.tensor([2., 5., 9., 11.], dtype=dtype)
    expected, report = pcg(lambda x: diagonal * x, rhs, tolerance=1.e-4,
                           max_iterations=20 if failure is None else 1)
    solution, residual = torch.zeros_like(rhs), rhs.clone()
    direction, rz = rhs.clone(), torch.dot(rhs, rhs)
    status = torch.tensor([0., 1., 1.], dtype=torch.float64)
    for step in range(9):
        op = failure if step == 1 and failure is not None else diagonal
        _advance(lambda x: op * x, solution, residual, direction, rz,
                 torch.ones_like(rhs), torch.linalg.vector_norm(rhs), status, 1.e-4)
    assert status.tolist() == [report.iterations, report.relative_residual, 0.]
    assert torch.equal(solution, expected)


def test_cpu_preserves_callback_count_even_with_graph_requested():
    rhs = torch.arange(1., 65., dtype=torch.float64)
    calls = []

    def operator(x):
        calls.append(x.clone())
        return rhs * x

    actual, report = pcg(operator, rhs, cuda_graph=True, tolerance=1.e-10, max_iterations=31)
    expected, original = pcg(lambda x: rhs*x, rhs, tolerance=1.e-10, max_iterations=31)
    assert report == original
    assert report.iterations == len(calls) == 31
    assert torch.equal(actual, expected)


CUDA = pytest.mark.skipif(
    not torch.cuda.is_available() or "PYTORCH_NO_CUDA_MEMORY_CACHING" in os.environ,
    reason="requires CUDA with allocator caching",
)


@CUDA
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("maximum", [4, 13, 16, 100])
def test_cuda_replay_keeps_full_report_and_solution(dtype, maximum):
    device = torch.device("cuda", torch.cuda.current_device())
    stream = torch.cuda.Stream(device=device)
    with torch.cuda.stream(stream):
        diagonal = torch.linspace(1., 20., 128, dtype=dtype, device=device)
        rhs = torch.linspace(-1., 2., 128, dtype=dtype, device=device)
        expected, original = pcg(lambda x: diagonal*x, rhs, max_iterations=maximum,
                                 tolerance=1.e-5)
        captures = []

        def fixed_operator(x):
            captures.append(torch.cuda.is_current_stream_capturing())
            return diagonal * x

        actual, report = pcg(fixed_operator, rhs, max_iterations=maximum,
                             tolerance=1.e-5, cuda_graph=True)
        assert torch.cuda.current_stream(device) == stream
        assert sum(captures) == int(maximum >= 12)
        assert report == original
        assert torch.equal(actual, expected)


@CUDA
@pytest.mark.parametrize("fit_intensity", [False, True])
def test_capture_covers_deformation_and_joint_bias_normal_equations(fit_intensity):
    _, coefficients, joint, polynomial, bias = _case("cuda")
    joint.deformation.bending.execution = "optimized"
    joint.bias_bending.execution = "optimized"
    _, gradient, matvec, diagonal = joint.linearize(
        coefficients, polynomial, bias, fit_intensity=fit_intensity)
    diagonal = diagonal.clamp_min(torch.finfo(diagonal.dtype).eps * diagonal.abs().mean().clamp_min(1))
    for damping in (0.01, 0.1):
        def damped(x):
            return matvec(x) + damping * diagonal * x

        options = dict(diagonal=(1+damping)*diagonal, max_iterations=29, tolerance=1.e-10)
        expected, original = pcg(damped, -gradient, **options)
        actual, report = pcg(damped, -gradient, cuda_graph=True, **options)
        assert report == original
        assert torch.equal(actual.view(torch.int64), expected.view(torch.int64))


@CUDA
def test_scaled_norm_autograd_avoids_inplace_replay():
    rhs = torch.ones(50, dtype=torch.float64, device="cuda")
    diagonal = torch.arange(1, 51, dtype=rhs.dtype, device=rhs.device)
    scale = rhs.clone().requires_grad_()
    result, report = pcg(lambda x: diagonal*x, rhs, residual_scale=scale,
                         max_iterations=16, tolerance=1e-8, cuda_graph=True)
    assert report.iterations == 16
    assert torch.isfinite(result).all()


@CUDA
def test_repeated_solves_reuse_the_same_graph_pool_and_stream():
    from fnit.fnirt._pcg_cuda import _replay_context

    rhs = torch.ones(50, dtype=torch.float64, device="cuda")
    diagonal = torch.arange(1, 51, dtype=rhs.dtype, device=rhs.device)
    stream, owner = _replay_context(rhs.device)
    for i in range(4):
        matrix = diagonal + i
        expected, previous = pcg(lambda x: matrix*x, rhs, max_iterations=21)
        actual, report = pcg(lambda x: matrix*x, rhs, max_iterations=21, cuda_graph=True)
        assert report == previous and torch.equal(actual, expected)
        assert _replay_context(rhs.device) == (stream, owner)
