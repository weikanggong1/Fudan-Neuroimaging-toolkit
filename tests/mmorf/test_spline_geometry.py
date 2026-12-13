"""World derivatives, matrix calculus and spline interpolation regressions."""

import numpy as np
import pytest
import torch
from scipy.ndimage import map_coordinates, spline_filter

from fnit.mmorf.core import (
    _cofactors,
    _control_shape,
    _cubic_spline_coefficients,
    _det3,
    _registration_coefficients,
    _world_extents,
    _field_and_jacobian,
    _mirror_operator,
    _output_field_and_det,
    _spline_design,
    _spred_regularisation,
)


@pytest.mark.parametrize("size", [2, 3, 20, 51])
def test_mirror_filter_edges_and_interior(size):
    x = np.random.default_rng(size).normal(size=(size, 3))
    expected = np.stack([spline_filter(row, mode="mirror") for row in x.T]).T
    np.testing.assert_allclose(
        _mirror_operator(size) @ x, expected, rtol=1e-12, atol=1e-12
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("shape", [(2, 2, 7, 1), (6, 120, 120, 68)])
def test_cuda_mirror_filter_matches_cpu(shape):
    x = torch.randn(shape, generator=torch.Generator().manual_seed(110))
    torch.testing.assert_close(
        _registration_coefficients(x.cuda()).cpu(),
        _cubic_spline_coefficients(x),
        rtol=2e-6,
        atol=4e-6,
    )


def test_spred_value_and_gradient_near_identity():
    torch.manual_seed(110)
    matrix = (
        torch.eye(3, dtype=torch.float64)
        + 0.01 * torch.randn(3, 4, 2, 3, 3, dtype=torch.float64)
    ).requires_grad_()
    cof, det = _cofactors(matrix)
    inverse = torch.linalg.inv(matrix)
    torch.testing.assert_close(cof, inverse.mT * det[..., None, None])
    torch.testing.assert_close(_det3(matrix), torch.linalg.det(matrix))
    value, _ = _spred_regularisation(matrix, (3, 4, 2), 2)
    expected = (
        0.25
        * (torch.linalg.det(matrix) + 1)
        * (matrix.square().sum((-2, -1)) + inverse.square().sum((-2, -1)) - 6)
    ).sum() * (1000 / (3 * 4 * 2 * 8))
    torch.testing.assert_close(value, expected)
    torch.testing.assert_close(
        torch.autograd.grad(value, matrix)[0],
        torch.autograd.grad(expected, matrix)[0],
    )


def _reference_field(control, world, spacing, lower):
    """Independent cubic evaluation from coefficients without prefiltering."""
    coordinates = (world - np.asarray(lower)[:, None, None, None]) / spacing + 1
    return torch.from_numpy(np.stack([
        map_coordinates(channel, coordinates, order=3, prefilter=False, mode="grid-constant")
        for channel in control.detach().numpy()
    ]))


def test_jacobian_at_interior_and_knots_matches_independent_derivative():
    control = torch.randn(
        (3, 7, 8, 9), dtype=torch.double, generator=torch.Generator().manual_seed(28)
    ).requires_grad_()
    lower = (-0.7, 1.3, -2.0)
    axes = [torch.tensor([0.0, 2.0, 5.31, 6.0], dtype=torch.double) + a for a in lower]
    field, jac = _field_and_jacobian(control, _spline_design(control, axes, 2, lower))
    def evaluate(points):
        return _reference_field(control, np.array(np.meshgrid(*points, indexing="ij")), 2, lower)

    torch.testing.assert_close(field, evaluate(axes))
    for axis in range(3):

        def shifted(delta, axis=axis):
            at = axes.copy()
            at[axis] = at[axis] + delta
            return evaluate(at)

        d = (shifted(1e-5) - shifted(-1e-5)).movedim(0, -1) / 2e-5
        d[..., axis] += 1
        torch.testing.assert_close(jac[..., axis], d, rtol=1e-7, atol=1e-8)
    grad = torch.autograd.grad(_det3(jac).sum(), control)[0]
    assert torch.isfinite(grad).all() and grad.abs().max() > 0


@pytest.mark.parametrize(
    "linear",
    [
        [[0, -2, 0], [0, 0, 3], [1, 0, 0]],
        [[-2, 0.2, 0], [0, 1.5, 0.1], [0.4, 0, 1]],
    ],
)
def test_output_uses_world_units_for_permuted_and_oblique_grids(linear):
    shape = (9, 11, 7)
    affine = np.eye(4)
    affine[:3, :3] = linear
    affine[:3, 3] = [-14, 4, 17]
    controls = _control_shape(shape, (1, 1, 1), 4, affine)
    c = torch.randn(
        (3, *controls), generator=torch.Generator().manual_seed(81), dtype=torch.double
    )
    u, det = _output_field_and_det(c, shape, affine, 4)
    grid = [torch.arange(n, dtype=torch.double) for n in shape]

    def evaluate(at):
        xyz = np.array(np.meshgrid(*at, indexing="ij"))
        world = np.einsum("ij,jxyz->ixyz", affine[:3, :3], xyz) + affine[:3, 3, None, None, None]
        return _reference_field(c, world, 4, _world_extents(shape, affine)[0])

    torch.testing.assert_close(u, evaluate(grid))
    columns = []
    for axis in range(3):

        def shift(h, axis=axis):
            at = grid.copy()
            at[axis] = at[axis] + h
            return evaluate(at)

        columns.append((shift(1e-5) - shift(-1e-5)) / 2e-5)
    du = torch.stack(columns, dim=-1).movedim(0, -2)
    world = du @ torch.from_numpy(np.linalg.inv(affine[:3, :3]))
    torch.testing.assert_close(
        det, torch.linalg.det(torch.eye(3) + world), rtol=1e-7, atol=1e-8
    )


def test_scg_guards():
    from fnit.mmorf import MMORFConfig

    assert not hasattr(MMORFConfig(), "optimizer")
    for rate in [-1.0, 0.0, 1.1, np.nan]:
        with pytest.raises(ValueError, match="learning_rate"):
            MMORFConfig(learning_rate=rate)


@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "cuda",
            marks=pytest.mark.skipif(
                not torch.cuda.is_available(), reason="CUDA required"
            ),
        ),
    ],
)
def test_scg_registration_and_matmul_scope(device):
    import nibabel as nib
    from fnit.mmorf import MMORFConfig, TorchMMORF

    config = MMORFConfig(
        warp_resolution_mm=(8.0, 4.0),
        smoothing_mm=(2.0, 1.0),
        regularization=(0.3, 0.3),
        iterations=(2, 2),
    )
    model = TorchMMORF(device=device, config=config)
    before = torch.backends.cuda.matmul.allow_tf32
    grid = np.mgrid[-5:6, -6:7, -5:6]
    target = np.exp(-0.05 * (grid**2).sum(axis=0))
    moving = np.roll(target, 1, axis=0)
    tensor = np.array([1.3, 0.0, 0.0, 0.5, 0.0, 0.4]) * 1e-3
    affine = np.diag([-2.0, 2.0, 2.0, 1.0])

    def image(x):
        return nib.Nifti1Image(x.astype(np.float32), affine)

    output = model(
        image(moving),
        image(target),
        image(moving[..., None] * tensor),
        image(target[..., None] * tensor),
        auto_linear=False,
    )
    assert torch.backends.cuda.matmul.allow_tf32 == before
    assert min(output.jacobian.get_fdata().ravel()) > 0
    assert np.max(np.abs(output.warp.get_fdata())) > 0
    assert [level["optimizer"] for level in output.qc["levels"]] == ["scg", "scg"]
    assert output.qc["output_backtracks"] == 0
    assert output.qc["solver_target"] == "MMORF CPU 1.0.1 SCG"
    assert output.qc["tf32"] is False
