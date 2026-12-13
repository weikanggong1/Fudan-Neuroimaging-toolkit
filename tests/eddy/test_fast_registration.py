"""Focused numerical regression checks. Actual timings use public MRI scans."""
import pytest
import torch

from fnit.eddy.fsl2111_strict.geometry import identity_grid, quadratic_ec_basis
from fnit.eddy.fsl2111_strict.registration import parameter_update
from fnit.eddy.fsl2111_strict.warp import (
    _inverse_1d_displacement, _rigid_constants, model_to_scan,
)


@pytest.mark.parametrize("axis", range(3))
@pytest.mark.parametrize("derivative", [False, True])
def test_first_crossing_on_folded_and_flat_lines(axis, derivative):
    # Repeated, descending, negative, out-of-range and constant lines.
    mapped = torch.tensor([[-0.5, 3, -4, 0, 2, 6], [2, 2, 0, 4, 5, 6],
                           [-2, -1, -0.5, -1, -1, -2], [-1, 0, 1, 2, 3, 4],
                           [0, 0, 0, 0, 0, 0]], dtype=torch.float64)
    lines = (mapped - torch.arange(mapped.shape[-1]))[:, None].movedim(-1, axis)
    valid = torch.ones_like(mapped, dtype=torch.bool)
    valid[0, 1] = False
    valid[3, 3] = False
    inv, keep = _inverse_1d_displacement(lines, axis, valid[:, None].movedim(-1, axis), derivative)
    expected = torch.zeros_like(mapped)
    masks = torch.zeros_like(valid)
    for row, line in enumerate(mapped.tolist()):
        start = 0
        covered = []
        for target in range(len(line)):
            if derivative:
                start = 0
            hi = next((j for j in range(start, len(line)) if line[j] >= target), len(line))
            start = max(0, hi - 1)
            if not 0 < hi < len(line):
                continue
            lo = hi - 1
            covered.append(target)
            masks[row, target] = valid[row, lo] and (not derivative or valid[row, hi])
            if not derivative or masks[row, target]:
                expected[row, target] = lo + (target-line[lo])/(line[hi]-line[lo]) - target
        if not derivative and covered:
            expected[row, :covered[0]] = expected[row, covered[0]].item()
            expected[row, covered[-1]+1:] = expected[row, covered[-1]].item()
    assert torch.equal(keep.movedim(axis, -1)[:, 0], masks)
    torch.testing.assert_close(inv.movedim(axis, -1)[:, 0], expected, atol=0, rtol=0)


@pytest.mark.parametrize("axis", range(3))
def test_zero_field_retains_rigid_domain(axis):
    shape = (9, 8, 7)
    generator = torch.Generator().manual_seed(33)
    image = torch.rand(shape, generator=generator)
    pe = torch.eye(3)[axis]
    args = (image, torch.tensor([0.1, 0., -0.1, 0., 0.01, 0.]), torch.zeros(10),
            torch.zeros_like(image), pe, torch.tensor(0.05), (1., 1., 2.))
    saved = model_to_scan(*args, return_inverse=True)
    for template in (None, saved[-2:]):
        opts = dict(inverse_template=template, pe_axis=axis, masked_jacobian=True)
        normal = model_to_scan(*args, **opts)
        fast = model_to_scan(*args, zero_susceptibility=True, **opts)
        for a, b in zip(normal, fast):
            assert torch.equal(a, b)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("zero", [False, True])
def test_derivative_replay_updates_dynamic_inputs(zero):
    device = torch.device("cuda:0")
    shape = (12, 11, 10)
    vs = (1.25, 1.25, 2.0)
    generator = torch.Generator().manual_seed(91)
    pred = torch.rand(shape, generator=generator).to(device)
    field = torch.zeros_like(pred) if zero else 0.03 * pred
    grid = identity_grid(shape, device)
    from fnit.eddy.fsl2111_strict.spline import fsl_cubic_coefficients, _pad_cubic_coefficients
    coeff = fsl_cubic_coefficients(field)
    opts = dict(grid=grid, basis=quadratic_ec_basis(shape, vs, device),
                pe_axis=1, zero_susceptibility=zero, rigid_constants=_rigid_constants(grid, vs),
                susc_coeff=coeff, susc_padded_coeff=_pad_cubic_coefficients(coeff[None], "mirror"))
    cache = {}
    for i, count in enumerate([6, 16, 16]):
        args = (pred + i * 0.01, pred * 0.99, torch.arange(16, device=device)*1e-5*(i+1),
                field, torch.tensor([0., (-1.)**i, 0.], device=device),
                torch.tensor(0.04+0.01*i, device=device), vs, 0., pred > 0.05)
        a, ad = parameter_update(*args, active_indices=range(count), **opts)
        b, bd = parameter_update(*args, active_indices=range(count), derivative_cache=cache, **opts)
        assert torch.equal(a, b)
        assert ad == bd
    assert len(cache) == 1
