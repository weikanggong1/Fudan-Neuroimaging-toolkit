"""Single-GPU inverse-GCAM stencil regressions, independent of model weights."""

import numpy as np
import pytest
import torch

from fnit.recon_all.ca_register_inverse_fill import soap_bubble_float, voronoi_fill
from fnit.recon_all.mni_warp_inverse import fill_inverse_fields


cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires one CUDA device")
SHAPE = (17, 13, 11)  # asymmetric strides and a partial final Triton block


def _strided_cuda(array):
    # Exercise the resident-input path with noncontiguous seed and mask views.
    transposed = np.ascontiguousarray(array.swapaxes(-1, -2))
    return torch.as_tensor(transposed, device="cuda:0").transpose(-1, -2)


@cuda
@pytest.mark.parametrize("pattern", ["irregular", "interior", "full"])
def test_resident_three_channel_fill_matches_ordered_cpu(pattern):
    control = np.zeros(SHAPE, dtype=bool)
    if pattern == "irregular":
        # Corners, disjoint edge runs and a notch exercise clamped neighbors.
        control[0, :5, 0] = True
        control[1, 2:5, 1:4] = True
        control[1, 3, 2] = False
        control[-1, -3:, -1] = True
        control[6:14:2, 0, 3] = True
        control[8, 4:10, -1] = True
    elif pattern == "interior":
        # All faces of the initial soap box are interior and expand over time.
        control[4:12:2, 3:10:3, 2:8:2] = True
        control[6, 6, 4] = False
    else:
        control[:] = True

    rng = np.random.default_rng(127)
    seeds = rng.uniform(0, 255, (3, *SHAPE)).astype(np.float32)
    seeds[0] = 16.0  # exactly constant, must stop after one soap iteration
    seeds[1] *= np.float32(0.2)
    seeds[:, ~control] = -999.0  # unmarked cells cannot contribute to the frontier

    expected, soap_counts, shell_counts = [], [], []
    for channel in seeds:
        expanded, shells = voronoi_fill(channel, control)
        smoothed, iterations = soap_bubble_float(expanded, control)
        expected.append(smoothed)
        soap_counts.append(iterations)
        shell_counts.append(shells)

    values, mask = _strided_cuda(seeds), _strided_cuda(control)
    assert not values.is_contiguous() and not mask.is_contiguous()
    result, report = fill_inverse_fields(values, mask, device="cuda:0")
    assert result.device == values.device and result.dtype == torch.float32
    assert shell_counts == [report["voronoi_iterations"]] * 3
    assert report["soap_iterations_xyz"] == soap_counts
    assert soap_counts[0] == 1
    if pattern == "full":
        assert shell_counts[0] == 0 and soap_counts == [1, 1, 1]
    else:
        assert shell_counts[0] > 1 and soap_counts[2] > 1
    actual = result.cpu().numpy()
    np.testing.assert_array_equal(actual, np.stack(expected))
    np.testing.assert_array_equal(actual[:, control], seeds[:, control])
    np.testing.assert_array_equal(values.cpu().numpy(), seeds)
    np.testing.assert_array_equal(mask.cpu().numpy(), control)


@cuda
def test_resident_fill_rejects_invalid_seeds_and_masks():
    values = torch.zeros((3, *SHAPE), dtype=torch.float32, device="cuda:0")
    mask = torch.zeros(SHAPE, dtype=torch.bool, device=values.device)
    with pytest.raises(ValueError, match="nonempty"):
        fill_inverse_fields(values, mask, device="cuda:0")
    mask[0, 0, 0] = True
    with pytest.raises(ValueError, match="coordinates"):
        fill_inverse_fields(values[:2], mask, device="cuda:0")
    with pytest.raises(ValueError, match="coordinates"):
        fill_inverse_fields(values, mask[:-1], device="cuda:0")
    with pytest.raises(ValueError, match="selected CUDA device"):
        fill_inverse_fields(values, mask.cpu(), device="cuda:0")
    for invalid in (float("nan"), float("inf"), -float("inf")):
        values[2, 0, 0, 0] = invalid
        with pytest.raises(ValueError, match="finite"):
            fill_inverse_fields(values, mask, device="cuda:0")


def test_fill_rejects_cpu_instead_of_falling_back():
    with pytest.raises(RuntimeError, match="CUDA"):
        fill_inverse_fields(np.zeros((3, 1, 1, 1), np.float32),
                            np.ones((1, 1, 1), bool), device="cpu")
