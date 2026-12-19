"""Unit checks for post-EDDY geometry, masks and data-dependent initialisation."""
import math
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from fnit.eddy.fsl2111_strict import shell_alignment as sa
from fnit.eddy.fsl2111_strict.geometry import movepar_to_matrix

DEVICES = ["cpu"] + (["cuda:0"] if torch.cuda.is_available() else [])


@pytest.mark.parametrize("device", DEVICES)
def test_shell_soft_mi_keeps_fractional_support_and_zero_mass(device):
    # Two perfectly predictive classes with masses in the ratio 1:2.
    labels = torch.tensor([0.0, 1.0, 1.0], device=device).repeat_interleave(512)
    weights = torch.tensor([0.25, 0.5, 0.0], device=device).repeat_interleave(512)
    bounds = (0.0, 1.0)
    score = sa._soft_mi(labels, 1 - labels, weights, bounds, bounds)
    assert score.item() == pytest.approx(math.log(3) - 2 * math.log(2) / 3, abs=1e-11)
    weights[:25] = 0
    assert sa._soft_mi(labels, labels, weights, bounds, bounds).item() == 0
    assert sa._soft_mi(labels, labels, weights.zero_(), bounds, bounds).item() == 0


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("shift", [0, 1])
def test_shell_objective_prefers_correct_physical_translation(monkeypatch, device, shift):
    ref = torch.rand((15, 14, 13), generator=torch.Generator().manual_seed(519)).to(device)
    moving = ref.roll(-shift, 0)
    expected = ref.new_tensor([2 * shift, 0, 0, 0, 0, 0])

    def inspect(cost, x0, method, options):
        assert options["maxiter"] == 200
        np.testing.assert_allclose(options["initial_simplex"][1], np.array([1, 0, 0, 0, 0, 0]))
        target = expected.cpu().numpy()
        other = target.copy()
        other[0] = 2 * (1 - shift)
        assert cost(target) < cost(other)
        return SimpleNamespace(x=target)

    monkeypatch.setattr(sa, "minimize", inspect)
    pose = sa.register_shell_mean(ref, moving, ref > 0, (2, 2, 2))
    assert torch.equal(pose, expected)


def test_constant_shell_returns_identity():
    ref = torch.arange(2000, dtype=torch.float32).reshape(20, 10, 10)
    pose = sa.register_shell_mean(ref, ref * 0, ref > 0, (1, 1, 1))
    assert torch.equal(pose, torch.zeros(6))


@pytest.mark.parametrize("device", DEVICES)
def test_shell_pose_composition_interleaved_scans(device):
    movement = torch.randn((7, 6), generator=torch.Generator().manual_seed(102)).to(device) / 50
    original = movement.clone()
    groups = [[4, 1, 6], [3, 5]]
    updates = [movement[4], movement[5]]
    shape, sizes = (17, 16, 11), (1.5, 2.0, 2.5)
    actual = sa.update_shell_movements(movement, groups, updates, shape, sizes)
    assert torch.equal(actual[[0, 2]], original[[0, 2]])
    assert torch.equal(movement, original)
    for frames, update in zip(groups, updates):
        after = movepar_to_matrix(actual[frames].double(), shape, sizes)
        before = movepar_to_matrix(original[frames].double(), shape, sizes)
        correction = movepar_to_matrix(update.double(), shape, sizes)
        torch.testing.assert_close(after @ correction, before, rtol=1e-7, atol=2e-7)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("boundary", ["mirror", "periodic"])
def test_shell_cuda_matches_cubic_mask_and_weighted_information(boundary):
    pytest.importorskip("triton")
    from fnit.eddy.fsl2111_strict._shell_cuda import sample_shell

    gen = torch.Generator().manual_seed(27)
    shape = (19, 20, 17)
    coeff = torch.rand(shape, generator=gen).cuda()
    mask = (torch.rand(shape, generator=gen) > 0.3).float().cuda()
    coords = (torch.rand((3, *shape), generator=gen) - 0.03).cuda()
    for axis, size in enumerate(shape):
        coords[axis] *= size + 1
        coords[axis, 0, 0, :5] = coords.new_tensor([0, 0.01, 1, size - 1.01, size - 1])
    padded = sa._pad_cubic_coefficients(coeff[None], boundary)
    image, weights = sample_shell(padded, coords, mask)
    valid = sa.valid_mask(coords[None], shape)[0]
    expected = sa.sample_cubic_periodic_fast(coeff[None], coords[None], boundary=boundary)[0] * valid
    expected_w = sa._linear_sample(mask, coords) * valid
    torch.testing.assert_close(image, expected, rtol=0, atol=5e-6)
    torch.testing.assert_close(weights, expected_w, rtol=0, atol=5e-6)
    assert not image[~valid].any() and not weights[~valid].any()
    bounds = (0.0, 1.0)
    torch.testing.assert_close(sa._soft_mi(coeff, image, weights, bounds, bounds),
                               sa._soft_mi(coeff, expected, expected_w, bounds, bounds),
                               rtol=0, atol=5e-6)
