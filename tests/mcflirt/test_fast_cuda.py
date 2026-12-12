"""Unit contracts for the default CUDA optimizer, independent of benchmark images."""

import argparse

import nibabel as nib
import numpy as np
import pytest
import torch

from fnit.flirt.core import _centre_of_gravity, _edge_background
from fnit.mcflirt import TorchMCFLIRT
from fnit.mcflirt._fast_cuda import CudaSeries, _background, _centres
from fnit.mcflirt.cli import add_arguments
from fnit.mcflirt.sampling import sample_motion_frame


def _series(sign=-1):
    random = np.random.default_rng(728)
    base = random.uniform(20., 500., (24, 22, 21)).astype(np.float32)
    data = np.stack([np.roll(base, shift, axis) for shift, axis in
                     [(1, 0), (-1, 1), (0, 2), (1, 2), (-1, 0)]], axis=-1)
    image = nib.Nifti1Image(data, np.diag([sign*3., 3., 2.5, 1.]))
    image.header.set_zooms((3., 3., 2.5, .8))
    image.header.set_xyzt_units("mm", "sec")
    return image


def test_legacy_cuda_flag_requires_cuda():
    parser = add_arguments(argparse.ArgumentParser())
    args = ["-in", "data.nii", "-out", "corrected.nii"]
    assert not parser.parse_args(args).fast_cuda
    assert parser.parse_args(args+["--fast-cuda"]).fast_cuda
    engine = TorchMCFLIRT(device="cpu")
    with pytest.raises(ValueError, match="CUDA device"):
        engine.run(_series(), fast_cuda=True)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_uncompressed_paths(tmp_path):
    engine = TorchMCFLIRT(device="cuda:0")
    image = _series()
    result = engine.run(image, output=tmp_path/"series.nii", meanvol=True,
                        stage_iterations=(0, 0, 0))
    paths = result.output_paths
    assert paths == {"corrected": str(tmp_path/"series.nii"),
                     "mean_reg": str(tmp_path/"series_mean_reg.nii")}
    np.testing.assert_array_equal(nib.load(paths["corrected"]).dataobj, result.corrected.dataobj)
    np.testing.assert_array_equal(nib.load(paths["mean_reg"]).dataobj, result.reference.dataobj)
    with pytest.raises(FileExistsError):
        engine.run(image, output=tmp_path/"series.nii", fast_cuda=False)


@pytest.mark.parametrize("shape", [(5, 24, 22, 21), (2, 3, 3, 4)])
def test_batch_statistics_preserve_boundaries_and_empty_signal(shape):
    values = np.random.default_rng(936).integers(1, 800, size=shape).astype(np.float32)
    values[0] = 0
    frames = torch.from_numpy(values)
    spacing = np.array([2., 2., 2.25])
    sampling = np.diag([*spacing, 1.])
    expected = np.stack([_centre_of_gravity(frame, sampling) for frame in frames])
    np.testing.assert_allclose(_centres(frames, spacing).numpy(), expected, atol=1.e-12)
    torch.testing.assert_close(_background(frames),
                               torch.stack([_edge_background(f) for f in frames]),
                               rtol=0, atol=0)


requires_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


@requires_cuda
@pytest.mark.parametrize("sign", [-1, 1])
def test_batched_linear_matches_single_frame_with_both_orientations(sign):
    image = _series(sign)
    ref = nib.Nifti1Image(image.dataobj[..., 2], image.affine)
    transforms = np.repeat(np.eye(4)[None], image.shape[-1], axis=0)
    transforms[:, 0, 3] = [-3.4, -1.2, 0., .42, 4.1]
    transforms[:, 1, 3] = [.2, .0, -.9, 4.1, -.6]
    device = torch.device("cuda:0")
    with torch.cuda.stream(torch.cuda.Stream(device=device)):
        series = CudaSeries(image, image.dataobj, device)
        series.batch = 2  # Force a final incomplete chunk.
        actual = series.linear(ref, transforms)
        mean = series.linear(image, transforms, mean=True)
        expected = torch.stack([
            sample_motion_frame(image.dataobj[..., t], image, ref, transform,
                                device=device, interpolation="linear")
            for t, transform in enumerate(transforms)
        ]).cpu().numpy()
    np.testing.assert_array_equal(actual.dataobj, np.moveaxis(expected, 0, -1))
    np.testing.assert_array_equal(mean.dataobj, np.add.accumulate(expected)[-1]/len(expected))
    assert actual.header.get_zooms() == image.header.get_zooms()
    assert actual.header.get_xyzt_units() == (ref.header.get_xyzt_units()[0], "sec")


@requires_cuda
def test_internal_anchor_external_mean_and_repeated_calls():
    image = _series()
    engine = TorchMCFLIRT(device="cuda:0")
    single = engine.run(image)
    np.testing.assert_array_equal(single.matrices[2], np.eye(4))
    assert single.cost_evaluations > 0
    assert np.max(np.abs(single.matrices[:, :3, 3])) > 0.1
    mean = engine._mean_reference(image, image.dataobj, single.matrices)
    second = engine.run(image, reference=mean, fast_cuda=False)
    result = engine.run(image, meanvol=True, resample=True)
    np.testing.assert_array_equal(result.reference.dataobj, mean.dataobj)
    np.testing.assert_array_equal(result.matrices, second.matrices)
    assert result.cost_evaluations == single.cost_evaluations+second.cost_evaluations
    assert np.isfinite(result.corrected.dataobj).all()
    np.testing.assert_array_equal(engine.run(image, fast_cuda=True).matrices, single.matrices)


@pytest.mark.parametrize("legacy", [None, False, True])
def test_cuda_dispatch_uses_only_fused_solver(monkeypatch, legacy):
    image = _series()
    calls = []

    class Probe:
        def __init__(self, image, data, device):
            assert device.type == "cuda"

        def estimate(self, reference, index, stages, iterations):
            calls.append((index, stages, iterations))
            return np.repeat(np.eye(4)[None], image.shape[-1], axis=0), 123

    monkeypatch.setattr("fnit.mcflirt._fast_cuda.CudaSeries", Probe)
    kwargs = {} if legacy is None else {"fast_cuda": legacy}
    result = TorchMCFLIRT(device="cuda:0").run(image, **kwargs)
    assert calls == [(image.shape[-1]//2, 3, (1, 1, 1))]
    assert result.cost_evaluations == 123


@requires_cuda
def test_noncontiguous_frames_and_legacy_switches():
    image = _series()
    engine = TorchMCFLIRT(device="cuda:0")
    contiguous = nib.Nifti1Image(np.asfortranarray(image.dataobj), image.affine)
    fit = engine.run(image, stages=1)
    for flag in (False, True):
        other = engine.run(contiguous, stages=1, fast_cuda=flag)
        np.testing.assert_array_equal(other.matrices, fit.matrices)
        assert other.cost_evaluations == fit.cost_evaluations > 0


@pytest.mark.parametrize("anchor", [-1, 0, 5, 10])
@pytest.mark.parametrize("capacity", [1, 2, 4, 11, 20])
def test_coarse_chunks_follow_both_seed_chains(anchor, capacity):
    from fnit.mcflirt._fast_cuda import _frame_ranges

    ranges = list(_frame_ranges(11, capacity, anchor))
    forward = [t for start, stop in ranges for t in range(start, stop) if t > anchor]
    backward = [t for start, stop in ranges for t in reversed(range(start, stop)) if t < anchor]
    assert forward == list(range(anchor + 1, 11))
    assert backward == list(range(anchor - 1, -1, -1))


@requires_cuda
@pytest.mark.parametrize("external,meanvol", [(False, False), (True, False),
                                               (False, True), (True, True)])
def test_streamed_fitting_and_resampling_equal_full_series(monkeypatch, external, meanvol):
    from fnit.mcflirt import _fast_cuda

    short = _series(sign=1)
    data = np.concatenate([short.dataobj, short.dataobj, short.dataobj[..., :1]], axis=-1)
    image = nib.Nifti1Image(data, short.affine, short.header.copy())
    reference = nib.Nifti1Image(data[..., 3], image.affine) if external else None
    engine = TorchMCFLIRT(device="cuda:0")
    expected = engine.run(image, reference=reference, meanvol=meanvol, resample=True)
    # Two input frames per upload, one 4 mm NCC block. This puts both
    # directional seeds and the last frame across chunk boundaries.
    monkeypatch.setattr(_fast_cuda, "_SERIES_BYTES", 2 * data[..., 0].nbytes)
    monkeypatch.setattr(_fast_cuda, "_NCC_BYTES", 24000)
    observed = engine.run(image, reference=reference, meanvol=meanvol, resample=True)
    assert observed.cost_evaluations == expected.cost_evaluations
    np.testing.assert_array_equal(observed.matrices, expected.matrices)
    np.testing.assert_array_equal(observed.parameters, expected.parameters)
    np.testing.assert_array_equal(observed.reference.dataobj, expected.reference.dataobj)
    np.testing.assert_array_equal(observed.corrected.dataobj, expected.corrected.dataobj)
    np.testing.assert_array_equal(observed.corrected.affine, expected.corrected.affine)
    assert observed.corrected.header.get_zooms() == expected.corrected.header.get_zooms()
