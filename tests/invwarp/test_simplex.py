"""Steep fields and boundary cases for piecewise-linear inversion."""

import nibabel as nib
import numpy as np
import pytest
import torch

from fnit.applywarp.core import _fsl_voxel_matrix, _spatial_grid
from fnit.convertwarp.core import _PullField
from fnit.fnirt.io import make_fsl_coefficient_image
from fnit.fnirt.spline import fsl_control_shape
from fnit.invwarp import TorchInvWarp
from fnit.invwarp._simplex import _complete, _repair

DEVICES = ["cpu"] + (["cuda:0"] if torch.cuda.is_available() else [])


def _spline(positive=False, shift=0.75):
    shape = (31, 13, 11)
    ref = nib.Nifti1Image(np.zeros(shape, np.uint8),
                          np.diag([1. if positive else -1., 1.25, 1.5, 1.]))
    spacing = (2, 2, 2)
    count = fsl_control_shape(shape, spacing)
    controls = np.zeros((*count, 3), np.float32)
    controls[..., 0] = 5 * np.tanh((np.arange(count[0])[:, None, None] - 8.4) / 0.9)
    embedded = np.eye(4)
    embedded[0, 3] = shift
    return ref, make_fsl_coefficient_image(controls, shape, (1., 1.25, 1.5), spacing, embedded)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("positive", [False, True])
@pytest.mark.parametrize("mode", ["relative", "absolute"])
def test_steep_spline_matches_monotone_piecewise_inverse(device, positive, mode):
    ref, warp = _spline(positive)
    result = TorchInvWarp(device)(ref, warp, output_convention=mode)
    field = _PullField(warp, torch.device("cpu"), "auto")
    grid = np.arange(ref.shape[0])
    # The embedded translation is inverted on the forward path.
    forward = grid - .75 + field.values[0, :, 6, 5].numpy()
    assert np.all(np.diff(forward) > 0)
    expected = np.interp(grid, forward, grid)
    if mode == "relative":
        expected -= grid
    if positive:
        expected = expected[::-1]
    np.testing.assert_allclose(result.image.dataobj[:, 6, 5, 0], expected, atol=2e-6, rtol=0)
    assert result.qc["solver"] == "simplex"
    assert result.qc["solver_converged"]
    assert result.qc["converged"] == result.qc["returned_field_within_tolerance"]
    assert 4 < result.qc["iterations_used"] <= 30
    assert result.qc["unresolved_voxels"] == 0


@pytest.mark.parametrize("device", DEVICES)
def test_returned_field_qc_uses_saved_coordinates_and_entire_grid(device):
    ref, warp = _spline(shift=6.5)
    # A sloped boundary makes extrapolation measurably different from the
    # exact exterior root. A flat boundary can make them coincide.
    warp.dataobj[-2:, ..., 0] += 0.75
    result = TorchInvWarp(device)(ref, warp)
    field = _PullField(warp, torch.device("cpu"), "auto")
    grid = _spatial_grid(ref.shape, _fsl_voxel_matrix(ref), torch.device("cpu")).reshape(3, *ref.shape)
    displacement = torch.as_tensor(result.image.get_fdata()).movedim(-1, 0)
    mapped, sampled = field.sample(grid + displacement)
    residual = torch.linalg.vector_norm(mapped - grid, dim=0)
    assert result.qc["outside_voxels"] > 0
    assert result.qc["solver_converged"]
    assert result.qc["above_tolerance_before_extrapolation"] == 0
    assert result.qc["above_tolerance_after_extrapolation"] > 0
    assert result.qc["returned_above_tolerance"] > 0
    assert not result.qc["returned_field_within_tolerance"]
    assert not result.qc["converged"]
    assert result.qc["trilinear_max_residual_mm_full_grid"] == pytest.approx(float(residual.max()))
    assert result.valid_fraction == pytest.approx(float(sampled.double().mean()))


@pytest.mark.parametrize("budget", [1, 4, 5])
def test_short_iteration_budget_never_silently_exceeded(budget):
    result = TorchInvWarp("cpu")(*_spline(), iterations=budget, tolerance_mm=1e-10)
    assert result.qc["iterations_used"] <= budget
    assert not result.qc["converged"]
    if budget == 5:
        assert result.qc["unresolved_voxels"] > 0
        assert not result.qc["solver_converged"]


def test_unresolved_queries_are_not_replaced_by_exterior_extension():
    shape = (5, 3, 3)
    mask = torch.ones(shape, dtype=torch.bool)
    mask[2, 1, 1] = False
    offsets = torch.ones((*shape, 3), dtype=torch.float64)
    offsets[2, 1, 1] = 37.
    result, missing, layers = _complete(offsets.view(-1, 3), torch.zeros_like(mask), mask, shape)
    assert layers == 0 and int(missing) == 0
    assert torch.all(result.view_as(offsets)[2, 1, 1] == 37.)


def test_singular_local_cells_are_not_accepted_as_roots():
    coords = torch.arange(-1, 6, dtype=torch.float64)
    volume = -torch.stack(torch.meshgrid(coords, coords, coords, indexing="ij"), dim=-1)
    query = torch.tensor([[2., 2., 2.]], dtype=torch.float64)
    unresolved, used = _repair(volume, query, query.clone(), torch.zeros_like(query, dtype=torch.long),
                               torch.tensor([0]), 1)
    assert used == 1
    assert unresolved.tolist() == [0]
