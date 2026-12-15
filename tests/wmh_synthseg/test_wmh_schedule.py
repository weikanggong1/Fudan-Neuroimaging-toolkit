"""Checks for the bounded full-volume WMH schedule."""
import inspect

import numpy as np
import pytest
import torch
from torch.nn import functional as F

from fnit.wmh_synthseg import WMHSynthSeg, model, pipeline, spatial

DEVICES = ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="requires CUDA"))]


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("channels", [(5, 11), (8, 8), (14, 2)])
def test_parallel_normalization_preserves_independent_groups_and_split(device, channels):
    torch.manual_seed(117)
    a, b = channels
    skip = torch.randn(2, a, 12, 10, 14, device=device)
    deep = torch.randn(2, b, 6, 5, 7, device=device)
    norm = torch.nn.GroupNorm(8, a + b, device=device).eval()
    with torch.no_grad():
        norm.weight.uniform_(0.25, 2)
        norm.bias.uniform_(-1, 1)
        high = F.interpolate(deep, scale_factor=2, mode='nearest')
        expected = norm(torch.cat([skip, high], dim=1))
        model._normalize_pyramid(skip, deep, norm)
        actual = torch.cat([skip, F.interpolate(deep, scale_factor=2, mode='nearest')], dim=1)
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)


@pytest.mark.parametrize("device", DEVICES)
def test_padded_mirror_permutation_with_asymmetric_padding(device):
    logits = torch.randn(1, 39, 24, 14, 18, device=device)
    order = [*range(7), *range(20, 33), *range(7, 20)]
    shape = (17, 13, 11)
    expected = torch.flip(logits, [2])[0, :33, :17, :13, :11][order]
    actual = pipeline._restore_mirror(logits, order, shape)
    assert torch.equal(actual, expected)
    assert actual.is_contiguous()


@pytest.mark.parametrize("device", DEVICES)
def test_vectorized_zoom_keeps_first_double_step_and_axis_rounding(device):
    torch.manual_seed(27)
    data = torch.randn(11, 9, 17, 2, dtype=torch.float64, device=device).transpose(0, 1)
    factors = np.array([1.375, .875, 1.25])
    expected = data
    for axis, factor in enumerate(factors):
        size = round(expected.shape[axis] * factor)
        delta = (1 - factor) / (2 * factor)
        grid = torch.arange(delta, delta + size/factor, 1/factor,
                            dtype=torch.float32, device=device)[:size]
        grid.clamp_(0, expected.shape[axis] - 1)
        values = []
        for point in grid:
            i = int(point)
            j = min(i + 1, expected.shape[axis] - 1)
            w = point - i
            values.append(((1 - w) * expected.select(axis, i)
                           + w * expected.select(axis, j)).float())
        expected = torch.stack(values, dim=axis)
    actual = spatial.myzoom_torch(data, factors, device)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_unblocked_full_view_rejected_before_loading_weights(monkeypatch):
    monkeypatch.setattr(pipeline, "resolve_weights", lambda *a, **kw: pytest.fail("unexpected weights"))
    with pytest.raises(ValueError, match="full_view_blocks must be True"):
        WMHSynthSeg(full_view_blocks=False)


def test_cli_has_one_full_view_mode(monkeypatch, capsys):
    from fnit import cli

    calls = []
    monkeypatch.setattr(cli, "_run_wmh", lambda args: calls.append((args.full_view_blocks, args.crop)))
    base = ["wmh-synthseg", "-i", "input.nii", "-o", "output.nii"]
    cli.main(base)
    cli.main(base + ["--full-view-blocks"])
    cli.main(base + ["--crop"])
    with pytest.raises(SystemExit) as error:
        cli.main(base + ["--no-full-view-blocks"])
    assert error.value.code == 2
    assert "--no-full-view-blocks" in capsys.readouterr().err
    assert calls == [(True, False), (True, False), (True, True)]


def test_default_full_view_and_packed_size():
    assert inspect.signature(WMHSynthSeg).parameters["full_view_blocks"].default is True
    skip = torch.empty(1, 64, 256, 224, 256, device='meta')
    assert model._full_group_width(skip, 8, 24) == 4
    large = torch.empty(1, 64, 256, 288, 288, device='meta')
    assert model._full_group_width(large, 8, 24) == 2


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_retry_starts_at_uncommitted_group(monkeypatch):
    skip = torch.randn(1, 5, 8, 12, 14, device="cuda")
    deep = torch.randn(1, 11, 4, 6, 7, device="cuda")
    norm = torch.nn.GroupNorm(8, 16, device="cuda").eval()
    call = F.group_norm
    counts = []

    def mocked(x, n, *args):
        counts.append(n)
        if len(counts) == 2:
            raise torch.cuda.OutOfMemoryError("test pressure after group four")
        return call(x, n, *args)

    with torch.no_grad():
        norm.bias.uniform_(-1, 1)
        expected = norm(torch.cat((skip, F.interpolate(deep, scale_factor=2)), 1))
        monkeypatch.setattr(F, "group_norm", mocked)
        model._normalize_pyramid(skip, deep, norm)
        assert counts == [4, 4, 2, 2]
        assert torch.equal(torch.cat((skip, F.interpolate(deep, scale_factor=2)), 1), expected)


def test_oblique_anisotropic_grid_scales_columns():
    affine = np.array([[0, -3., .25, 12], [2., .2, 0, -7.5],
                       [.4, 0, 4., 28], [0, 0, 0, 1.]])
    before = affine.copy()
    factor = np.array([1.5, 0.75, 2.25])
    _, new = spatial.myzoom_torch(torch.ones(6, 4, 4), factor, "cpu", aff=affine)
    for xyz in (np.zeros(3), np.array([2, 1, 8]), np.array([5, 2, 3])):
        source = (xyz + 0.5) / factor - 0.5
        np.testing.assert_allclose(new @ np.r_[xyz, 1], affine @ np.r_[source, 1])
    np.testing.assert_array_equal(affine, before)


def test_predict_uses_parameter_dtype_with_nonstandard_global_default():
    segmenter = WMHSynthSeg.__new__(WMHSynthSeg)
    segmenter.device = torch.device("cpu")
    segmenter.model = torch.nn.Conv3d(1, 39, 1, dtype=torch.float32)
    segmenter.labels = torch.tensor(pipeline.LABEL_IDS)
    image = pipeline.nib.Nifti1Image(np.ones((4, 5, 6), dtype=np.float32), np.eye(4))
    before = torch.get_default_dtype()
    try:
        torch.set_default_dtype(torch.float64)
        out = segmenter(image, save_lesion_probabilities=True)
        assert out.segmentation.shape == image.shape
        assert out.lesion_probability.get_data_dtype() == np.dtype(np.float32)
    finally:
        torch.set_default_dtype(before)
