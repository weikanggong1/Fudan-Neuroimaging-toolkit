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
@pytest.mark.parametrize("tf32", [False, True])
@pytest.mark.parametrize("axis", [0, 1])
def test_derivative_replay_updates_dynamic_inputs(zero, tf32, axis, monkeypatch):
    import weakref

    monkeypatch.setattr(torch.backends.cuda.matmul, "allow_tf32", tf32)
    monkeypatch.setattr(torch.backends.cudnn, "allow_tf32", tf32)
    device = torch.device("cuda:0")
    shape = (12, 11, 10)
    vs = (1.25, 1.25, 2.0)
    generator = torch.Generator().manual_seed(91)
    pred = torch.rand(shape, generator=generator).to(device)
    field = torch.zeros_like(pred) if zero else 0.03 * pred
    grid = identity_grid(shape, device)
    from fnit.eddy.fsl2111_strict.spline import fsl_cubic_coefficients, _pad_cubic_coefficients
    opts = dict(grid=grid, basis=quadratic_ec_basis(shape, vs, device),
                pe_axis=axis, zero_susceptibility=zero, rigid_constants=_rigid_constants(grid, vs))
    for run in range(2):
        # A new series can change TOPUP coefficients. No replay or mutable
        # scan buffer may escape the previous EDDY invocation.
        field = field.flip(0)
        coeff = fsl_cubic_coefficients(field)
        opts.update(susc_coeff=coeff,
                    susc_padded_coeff=_pad_cubic_coefficients(coeff[None], "mirror"))
        cache = {}
        for i, indices in enumerate((range(6), range(16), [8, 0, 6, 5, 15, 2], range(16))):
            pe = torch.zeros(3, device=device)
            pe[axis] = (-1.) ** i
            motion_and_ec = torch.arange(16, device=device) * (1 + i + run) * 1e-5
            motion_and_ec[:3] += (i - 1) * .12
            args = (pred.roll(i, axis) + i * 0.01, pred * (0.99 - 0.01 * i), motion_and_ec,
                    field, pe, torch.tensor(0.04+0.01*i, device=device), vs,
                    2.0 if i == 1 else 0., pred > 0.05 + i * .03)
            a, ad = parameter_update(*args, active_indices=indices, **opts)
            b, bd = parameter_update(*args, active_indices=indices, derivative_cache=cache, **opts)
            assert torch.equal(a, b)
            assert ad == bd
            assert torch.backends.cuda.matmul.allow_tf32 == tf32
            assert torch.backends.cudnn.allow_tf32 == tf32
        assert set(cache) == ({"render"} if zero else {"ec", "susc"})
        references = [weakref.ref(t) for graph in cache.values()
                      for t in (*graph.buffers, graph.outputs)]
        del cache
        assert all(ref() is None for ref in references)


@pytest.mark.parametrize("axis", [0, 1, 2])
def test_perturbations_reuse_only_the_unchanged_scan_field(monkeypatch, axis):
    from fnit.eddy.fsl2111_strict import warp
    from fnit.eddy.fsl2111_strict.registration import _DEFAULT_STEPS

    generator = torch.Generator().manual_seed(184)
    pred = torch.rand((9, 10, 7), generator=generator)
    field = torch.randn(pred.shape, generator=generator) * 1.3
    pe = torch.zeros(3)
    pe[axis] = -1
    params = torch.arange(16, dtype=torch.float32) * 0.0001
    params[:3] = torch.tensor([.2, -.19, .05])
    scan_args = (field, pe, torch.tensor(.045), (1.5, 1.8, 2.0))
    shared = {}
    base = model_to_scan(pred, params[:6], params[6:], *scan_args,
                         return_inverse=True, masked_jacobian=True, collect_fields=shared)
    assert set(shared) == {"ec", "susc"}
    opts = dict(masked_jacobian=True, inverse_template=base[-2:], pe_axis=axis)

    def unexpected(*args, **kwargs):
        raise AssertionError("unchanged field recomputed")

    for j in range(16):
        p = params.clone()
        p[j] += _DEFAULT_STEPS[j]
        expected = model_to_scan(pred, p[:6], p[6:], *scan_args, **opts)
        with monkeypatch.context() as patch:
            if j < 6:
                patch.setattr(warp, "ec_field", unexpected)
                reuse = {"fixed_ec": shared["ec"]}
            else:
                sample = warp.sample_cubic_periodic_fast

                def sample_prediction(*args, **kwargs):
                    assert kwargs.get("boundary") != "mirror"
                    return sample(*args, **kwargs)

                patch.setattr(warp, "sample_cubic_periodic_fast", sample_prediction)
                reuse = {"fixed_susc": shared["susc"]}
            actual = model_to_scan(pred, p[:6], p[6:], *scan_args, **opts, **reuse)
        for left, right in zip(expected, actual):
            assert torch.equal(left, right)
