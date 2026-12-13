"""Regression checks for ordered EDDY prefiltering and reused sample grids."""
import pytest
import torch

from fnit.eddy.fsl2111_strict import spline


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("precision", [1e-8, 1e-5])
@pytest.mark.parametrize("shape", [(2, 3, 5), (7, 11, 16), (2, 24, 48, 120)])
def test_cuda_recurrence_matches_ordered_tensor_path(monkeypatch, precision, shape):
    pytest.importorskip("triton")
    from fnit.eddy.fsl2111_strict import _spline_cuda

    launched = []
    original = _spline_cuda.prefilter_cuda

    def checked(x, axis, pole, taps):
        launched.append(axis)
        return original(x, axis, pole, taps)

    monkeypatch.setattr(_spline_cuda, "prefilter_cuda", checked)
    generator = torch.Generator().manual_seed(20261213)
    x = torch.randn(shape, generator=generator).transpose(-1, -2).cuda()
    before = x.clone()
    result = x
    for axis in (-3, -2, -1):
        expected = spline._periodic_prefilter_axis_torch(result, axis, precision)
        result = spline._periodic_prefilter_axis(result, axis, precision)
        assert result.dtype == expected.dtype
        assert torch.equal(result, expected)
    assert launched == [-3, -2, -1]
    assert torch.equal(x, before)


@pytest.mark.parametrize("device", ["cpu", pytest.param(
    "cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required"))])
def test_prefilter_preserves_tensor_fallback(monkeypatch, device):
    calls = []
    original = spline._periodic_prefilter_axis_torch

    def checked(*args):
        calls.append(True)
        return original(*args)

    monkeypatch.setattr(spline, "_periodic_prefilter_axis_torch", checked)
    x = torch.arange(60, device=device, dtype=torch.float32).reshape(3, 4, 5)
    for data in (x.double(), x[..., :1], x.clone().requires_grad_()):
        actual = spline._periodic_prefilter_axis(data, -1)
        assert torch.equal(actual, original(data, -1, 1e-8))
        assert actual.dtype == data.dtype
        assert actual.requires_grad == data.requires_grad
    assert len(calls) == 3


@pytest.mark.parametrize("boundary", ["periodic", "mirror"])
def test_normalized_coordinates_reuse_each_axis_pair(monkeypatch, boundary):
    x = torch.arange(60, dtype=torch.float32).reshape(3, 4, 5)
    coordinates = torch.stack(torch.meshgrid(
        *(torch.arange(n, dtype=x.dtype) - 0.25 for n in x.shape), indexing="ij"))
    expected = spline.sample_cubic_periodic_fast(x, coordinates, boundary=boundary)
    count = []
    remainder = torch.remainder

    def wrapped(value, divisor):
        count.append(divisor)
        return remainder(value, divisor)

    monkeypatch.setattr(torch, "remainder", wrapped)
    shifts = torch.as_tensor([n if boundary == "periodic" else 2 * n - 2 for n in x.shape])
    actual = spline.sample_cubic_periodic_fast(
        x, coordinates + shifts[:, None, None, None], boundary=boundary)
    assert len(count) == 6
    torch.testing.assert_close(actual, expected, rtol=2e-6, atol=2e-5)
