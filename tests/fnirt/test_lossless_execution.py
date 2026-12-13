"""Unused work must not change FNIRT samples, normal equations or decisions."""

import numpy as np
import pytest
import torch

import fnit.fnirt.registration as registration
from fnit.fnirt.spline import BendingOperator, fsl_control_shape, spline_bases


DEVICES = ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA unavailable"
))]


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_plain_and_partial_keep_boundary_and_validity_contract(device, dtype):
    generator = torch.Generator().manual_seed(73)
    volume = torch.randn((5, 6, 7), generator=generator, dtype=dtype).to(device)
    coordinates = torch.rand((3, 41), generator=generator, dtype=dtype).to(device)
    coordinates *= torch.tensor([5, 6, 7], device=device, dtype=dtype)[:, None]
    coordinates -= 0.5
    coordinates[:, :5] = torch.tensor([
        [0, 4, -5e-9, -2e-8, 4 + 2e-8],
        [0, 5, 0, 0, 5],
        [0, 6, 0, 0, 6],
    ], device=device, dtype=dtype)
    expected, expected_valid, gradient = registration._trilinear_sample(volume, coordinates)
    actual, actual_valid, omitted = registration._trilinear_sample(
        volume, coordinates, derivatives=False
    )
    # Both paths use the same support with different last-bit roundings.
    torch.testing.assert_close(actual, expected, atol=4 * torch.finfo(dtype).eps, rtol=0)
    assert torch.equal(actual_valid, expected_valid)
    assert gradient.shape == coordinates.shape
    assert omitted is None


@pytest.mark.parametrize("device", DEVICES)
def test_plain_and_partial_match_independent_rounding_rules(device):
    # Use coordinates strictly inside one cell. Compute the plain value
    # along x, y, z and the partials from their respective face differences.
    rng = np.random.default_rng(159)
    data = rng.normal(0.0, 60.0, (2, 2, 2)).astype(np.float32)
    points = rng.random((3, 83)).astype(np.float32)
    x, y, z = points
    mix_x = data[0, ..., None] + (data[1] - data[0])[..., None] * x
    mix_y = mix_x[0] + (mix_x[1] - mix_x[0]) * y
    plain = mix_y[0] + (mix_y[1] - mix_y[0]) * z
    by_z = (1 - z) * data[:, :, 0, None] + z * data[:, :, 1, None]
    by_y = (1 - y) * data[:, 0, :, None] + y * data[:, 1, :, None]
    left = 1 - x.astype(np.float64)
    faces = (left * by_y[0] + x * by_y[1]).astype(np.float32)
    partial = (1 - z) * faces[0] + z * faces[1]
    gx = (1 - y) * (by_z[1, 0] - by_z[0, 0]) + y * (by_z[1, 1] - by_z[0, 1])
    gy = (left * (by_z[0, 1] - by_z[0, 0]) + x * (by_z[1, 1] - by_z[1, 0])).astype(np.float32)
    gz = faces[1] - faces[0]
    assert np.any(plain != partial)
    source = torch.from_numpy(data).to(device)
    query = torch.from_numpy(points).to(device)
    for derivatives, expected in ((False, plain), (True, partial)):
        values, valid, gradient = registration._trilinear_sample(source, query, derivatives=derivatives)
        assert valid.all()
        np.testing.assert_array_equal(values.cpu().numpy(), expected)
        if derivatives:
            np.testing.assert_array_equal(gradient.cpu().numpy(), np.stack((gx, gy, gz)))
        else:
            assert gradient is None


def _case(device):
    shape, spacing, bias_spacing = (6, 7, 5), (3, 3, 3), (4, 4, 4)
    axes = torch.meshgrid(*[torch.arange(n, device=device) for n in shape], indexing="ij")
    fixed = (30 + 6 * axes[0] + 4 * axes[1] + 2 * axes[2]).to(torch.float32)
    moving = (8 + 0.9 * fixed + 0.001 * fixed.square()).to(torch.float32)
    mask = torch.ones_like(fixed)
    mask[0] = 0
    dtype = torch.float64
    bases = spline_bases(shape, spacing, (1, 1, 1), device=device, dtype=dtype)
    bending = BendingOperator(shape, spacing, (1, 1, 1), device=device, dtype=dtype)
    affine = torch.eye(4, dtype=dtype, device=device)
    affine[0, 3] = 0.25
    level = registration._LevelSystem(
        moving, fixed, None, mask, torch.eye(4, device=device),
        torch.stack(axes).to(torch.float32), torch.eye(4, device=device),
        bases, bending, 0.1, False, False, affine,
    )
    coefficients = torch.zeros((3, *fsl_control_shape(shape, spacing)), dtype=dtype, device=device)
    joint = registration._JointT1System(
        level, spline_bases(shape, bias_spacing, (1, 1, 1), device=device, dtype=dtype),
        BendingOperator(shape, bias_spacing, (1, 1, 1), device=device, dtype=dtype), 10.0, 5,
    )
    bias = torch.ones((1, *fsl_control_shape(shape, bias_spacing)), dtype=dtype, device=device)
    polynomial = torch.tensor([0.1, 0.9, 0.02, 0, 0], dtype=dtype, device=device)
    return level, coefficients, joint, polynomial, bias


def _same_state(actual, expected):
    assert actual.keys() == expected.keys()
    for key in actual:
        if isinstance(actual[key], torch.Tensor):
            assert torch.equal(actual[key], expected[key]), key
        else:
            assert actual[key] == expected[key], key


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("derivatives", [False, True])
def test_level_skips_unused_mask_and_cost_gradients_without_changing_state(device, derivatives, monkeypatch):
    level, coefficients, _, _, _ = _case(device)
    sample = registration._trilinear_sample
    flags = []

    def record(volume, coordinates, *, derivatives=True):
        flags.append(derivatives)
        return sample(volume, coordinates, derivatives=derivatives)

    monkeypatch.setattr(registration, "_trilinear_sample", record)
    actual = level.evaluate(coefficients, coefficients.new_ones(()), derivatives=derivatives)
    assert flags == [derivatives, False]
    monkeypatch.setattr(registration, "_trilinear_sample", lambda volume, coordinates, **_: sample(volume, coordinates))
    expected = level.evaluate(coefficients, coefficients.new_ones(()), derivatives=derivatives)
    _same_state(actual, expected)


@pytest.mark.parametrize("device", DEVICES)
def test_joint_linearization_reuses_mapping_and_keeps_normal_equations(device, monkeypatch):
    _, coefficients, joint, polynomial, bias = _case(device)
    expand = registration.expand_coefficients
    bias_calls = []
    deformation_calls = []

    def record(value, bases):
        if value is bias:
            bias_calls.append(1)
        if value.shape == coefficients.shape:
            deformation_calls.append(1)
        return expand(value, bases)

    monkeypatch.setattr(registration, "expand_coefficients", record)
    actual = joint.linearize(coefficients, polynomial, bias, fit_intensity=True)
    assert len(bias_calls) == 1
    mapping = joint._mapping

    def repeated_mapping(poly, bias_coefficients):
        mapped, _, _ = mapping(poly, bias_coefficients)
        _, global_map, mapped_bias = mapping(poly, bias_coefficients)
        return mapped, global_map, mapped_bias

    linearize = joint.deformation.linearize

    def repeated_expansion(*args, **kwargs):
        state, gradient, matvec, diagonal = linearize(*args, **kwargs)

        def product(vector, **unused):
            # Frozen path: the deformation block performs its own double
            # expansion rather than consuming the joint block's expansion.
            return matvec(vector)

        return state, gradient, product, diagonal

    monkeypatch.setattr(joint, "_mapping", repeated_mapping)
    monkeypatch.setattr(joint.deformation, "linearize", repeated_expansion)
    expected = joint.linearize(coefficients, polynomial, bias, fit_intensity=True)
    _same_state(actual[0], expected[0])
    assert torch.equal(actual[1], expected[1])
    assert torch.equal(actual[3], expected[3])
    vector = torch.linspace(-0.05, 0.05, actual[1].numel(), dtype=coefficients.dtype, device=device)
    deformation_calls.clear()
    actual_product = actual[2](vector)
    assert len(deformation_calls) == 1
    deformation_calls.clear()
    expected_product = expected[2](vector)
    assert len(deformation_calls) == 2
    assert torch.equal(actual_product.view(torch.int64), expected_product.view(torch.int64))
