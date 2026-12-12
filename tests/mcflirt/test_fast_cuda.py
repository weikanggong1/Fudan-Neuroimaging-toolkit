"""Unit contracts for the opt-in CUDA optimizer, independent of benchmark images."""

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


def test_opt_in_requires_cuda():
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
                        fast_cuda=True, stage_iterations=(0, 0, 0))
    paths = result.output_paths
    assert paths == {"corrected": str(tmp_path/"series.nii"),
                     "mean_reg": str(tmp_path/"series_mean_reg.nii")}
    np.testing.assert_array_equal(nib.load(paths["corrected"]).dataobj, result.corrected.dataobj)
    np.testing.assert_array_equal(nib.load(paths["mean_reg"]).dataobj, result.reference.dataobj)
    with pytest.raises(FileExistsError):
        engine.run(image, output=tmp_path/"series.nii", fast_cuda=True)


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
    single = engine.run(image, fast_cuda=True)
    np.testing.assert_array_equal(single.matrices[2], np.eye(4))
    assert single.cost_evaluations > 0
    assert np.max(np.abs(single.matrices[:, :3, 3])) > 0.1
    mean = engine._mean_reference(image, image.dataobj, single.matrices)
    second = engine.run(image, reference=mean, fast_cuda=True)
    result = engine.run(image, meanvol=True, fast_cuda=True, resample=True)
    np.testing.assert_array_equal(result.reference.dataobj, mean.dataobj)
    np.testing.assert_array_equal(result.matrices, second.matrices)
    assert result.cost_evaluations == single.cost_evaluations+second.cost_evaluations
    assert np.isfinite(result.corrected.dataobj).all()
    np.testing.assert_array_equal(engine.run(image, fast_cuda=True).matrices, single.matrices)
