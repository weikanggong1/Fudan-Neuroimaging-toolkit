"""Operator checks only. Human-image comparisons belong in the visit audit."""
import json

import pytest
import torch

from fnit.head_qsm import dipole as solver


def test_largest_contained_sphere_and_harmonic_background():
    i, j, k = torch.meshgrid(*(torch.arange(-10, 11) for _ in range(3)), indexing="ij")
    mask = torch.ones_like(i, dtype=torch.bool)
    # A central impulse, a constant term and a harmonic polynomial.
    field = (10 + i - 2*j + 3*k + i*i - j*j).float()
    field[10, 10, 10] += 100
    local, valid, meta = solver.vsharp(field, mask, (1, 1, 1), max_radius_mm=4)
    assert valid.sum() == 17**3
    assert sum(meta["counts_1mm"]) == int(valid.sum())
    assert meta["counts_1mm"][0] == 13**3
    assert local[10, 10, 10].item() == pytest.approx(100, abs=1e-3)
    neighbours = ((i*i + j*j + k*k <= (4+1/6)**2) & ((i*i + j*j + k*k) > 0)).sum()
    assert local[11, 10, 10].item() == pytest.approx(-100 / neighbours.item(), abs=1e-4)
    assert not local[~valid].any()
    assert local[3, 6, 7].abs() < 1e-3
    json.dumps(meta, allow_nan=False)


def test_vsharp_anisotropic_and_hole():
    mask = torch.ones((24, 28, 17), dtype=torch.bool)
    mask[10:13, 13:17, 7:10] = False
    x = torch.ones_like(mask, dtype=torch.float32)
    local, valid, _ = solver.vsharp(x, mask, (.8, .8, 3), max_radius_mm=6)
    assert not valid[~mask].any()
    assert valid[5, 5, 8] and not valid[0, 0, 0]
    assert local.abs().max() < 1e-4


def test_spectral_and_spatial_adjoint():
    gen = torch.Generator().manual_seed(77)
    x = torch.randn(20, 22, 18, generator=gen)
    y = torch.randn(x.shape, generator=gen)
    d, _ = solver._dipole(x.shape, (.8, .8, 3), (0., .6, .8), x)
    assert d[0, 0, 0] == 0
    assert d[1, 0, 0].item() == pytest.approx(1/3, abs=1e-6)
    assert d[0, 0, 1].item() == pytest.approx(1/3-.8**2, abs=1e-6)
    assert (solver._filter(x, d) * y).sum().item() == pytest.approx(
        (x * solver._filter(y, d)).sum().item(), abs=1.e-4)
    w = torch.rand((3,) + x.shape, generator=gen)
    z = torch.randn(w.shape, generator=gen)
    assert (solver._gradient(x, w) * z).sum().item() == pytest.approx(
        (x * solver._adjoint(z, w)).sum().item(), abs=1.e-4)


def test_lsqr_least_squares_and_normal_stop():
    a = torch.tensor([[1., -2.], [1., 1.], [1., 2.], [1., 3.]])
    b = torch.tensor([2., 5., -1., 6.])
    x, meta = solver._lsqr(lambda z: a @ z, lambda u: a.T @ u, b, 20, 1e-5)
    torch.testing.assert_close(x, torch.linalg.lstsq(a, b).solution, atol=1e-5, rtol=1e-5)
    assert meta["stop"] == "normal_residual"


def test_two_stage_inverse_sign_units_and_mask():
    gen = torch.Generator().manual_seed(11)
    field = torch.randn(14, 12, 10, generator=gen)
    mask = torch.zeros_like(field, dtype=torch.bool)
    mask[1:-1, 1:-1, 1:-1] = True
    def run(x):
        return solver.ilsqr(x, mask, (1., 1., 1.), (0., 0., 1.), pad_mm=0, max_iter=5)
    out, meta = run(field)
    opposite, _ = run(-2 * field)
    assert not out[~mask].any()
    assert out.abs().max() > 0
    torch.testing.assert_close(opposite, -2*out, atol=2e-4, rtol=2e-4)
    assert meta["streaking"]["iterations"] > 1 and meta["artifact_rms_ppb"] > 0
    assert meta["initial"]["iterations"] > 1
    json.dumps(meta, allow_nan=False)


def test_bad_geometry_and_empty_mask():
    x = torch.zeros(8, 8, 8)
    m = torch.ones_like(x, dtype=torch.bool)
    with pytest.raises(ValueError, match="B0"):
        solver.ilsqr(x, m, (1, 1, 1), (0, 0, 0))
    with pytest.raises(ValueError, match="voxel"):
        solver.vsharp(x, m, (1, 0, 1))
    with pytest.raises(ValueError, match="coverage"):
        solver.vsharp(x, ~m, (1, 1, 1))
    with pytest.raises(ValueError, match="float32"):
        solver.vsharp(x.double(), m, (1, 1, 1))
    with pytest.raises(ValueError, match="sphere"):
        solver.vsharp(x, m & (torch.arange(8) == 2), (1, 1, 1))

