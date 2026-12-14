"""Check separate derivative bases and final Jacobian evaluation against the old expressions."""
import numpy as np
import pytest
import torch
import fnit.fnirt.registration as reg


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA required"))])
def test_jacobian_uses_each_spline_matrix_once(monkeypatch, device):
    shape, spacing, sizes = (11, 8, 9), (2, 1, 3), (1.8, 2.0, 1.25)
    coeff = torch.randn((3, *reg.fsl_control_shape(shape, spacing)), dtype=torch.float64,
                        generator=torch.Generator().manual_seed(71)).to(device)
    matrix = coeff.new_tensor([[1., .2, .01], [-.02, 1., 0], [.05, .1, .97]])
    basis = reg.spline_bases
    calls = []

    def record(*args, **kw):
        calls.append(kw.get("derivatives", (0, 0, 0)))
        return basis(*args, **kw)

    monkeypatch.setattr(reg, "spline_bases", record)
    actual = reg._spline_jacobian(coeff, shape, spacing, sizes, affine_pull_linear=matrix)
    assert calls == [(0, 0, 0), (1, 1, 1)]
    cols = []
    for axis in range(3):
        mat = basis(shape, spacing, sizes, device=device, dtype=coeff.dtype,
                    derivatives=tuple(int(i == axis) for i in range(3)))
        cols.append(reg.expand_coefficients(coeff, mat) + matrix[:, axis, None, None, None])
    assert torch.equal(actual, reg._field_determinant(torch.stack(cols, 1)))


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA required"))])
def test_device_jacobian_agrees_with_previous_host_roundtrip(device):
    field = torch.randn((3, 9, 7, 5), generator=torch.Generator().manual_seed(77)).to(device).movedim(0, -1)
    aff = np.diag([-2., 1.75, 2.1, 1.])
    old = reg._pull_jacobian_determinants(field.cpu().numpy().astype(np.float32), aff, np.eye(4), device=device)
    new = reg._pull_jacobian_determinants(field, aff, np.eye(4), device=device)
    for a, b in zip(new, old):
        assert torch.equal(a, b)
