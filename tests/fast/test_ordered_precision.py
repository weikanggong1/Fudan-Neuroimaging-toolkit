"""FAST4 rounding and exact multiplicities, independent of cohort results."""

import ctypes
from ctypes.util import find_library

import nibabel as nib
import numpy as np
import pytest
import torch

from fnit.fast import _fsl_math, algorithm, pipeline
from fnit.fast._fsl_scan import triton

CUDA = pytest.mark.skipif(
    not torch.cuda.is_available() or triton is None, reason="Needs CUDA and Triton"
)


def _expf(x):
    lib = ctypes.CDLL(find_library("m"))
    fn = lib.expf
    fn.argtypes = [ctypes.c_float]
    fn.restype = ctypes.c_float
    a = np.asarray(x.detach().cpu())
    y = np.asarray([fn(float(v)) for v in a.ravel()], dtype=np.float32)
    return torch.from_numpy(y.reshape(a.shape))


def _voxel_mixture(x, iterations):
    """Full voxel reference. Keep both FP32 products before the FP64 sum."""
    ordered = x.sort().values
    means = torch.stack([ordered[int(len(x) * f)] for f in (0.25, 0.5, 0.75)])
    labels = (x - means[:, None]).square().argmin(0)
    probs = torch.nn.functional.one_hot(labels, 3).T.float()
    dense = x.reshape(-1, 1, 1)
    mask = torch.ones_like(dense, dtype=torch.bool)
    for i in range(max(iterations, 1)):
        means, variances = algorithm._fsl_moments(dense, probs[:, :, None, None], mask)
        if i < iterations:
            values = _expf(-algorithm._fsl_energy(dense, means, variances)).reshape(3, -1)
            total = values[0] + values[1] + values[2]
            probs = torch.where(total > 0, values / total, 0.0)
    return means, variances, probs


@pytest.mark.parametrize("iterations", [0, 1, 19])
@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=CUDA)])
def test_ordered_histogram_preserves_counts_and_source_order(iterations, device):
    levels = torch.arange(1, 240, dtype=torch.float32)
    levels[20] = torch.nextafter(levels[21], levels[20])
    x = torch.repeat_interleave(levels, 1 + torch.arange(len(levels)) % 8)
    x = x[torch.randperm(len(x), generator=torch.Generator().manual_seed(950))]
    expected = _voxel_mixture(x, iterations)
    actual = algorithm._ordered_initial(x.to(device), iterations)
    for found, reference in zip(actual, expected):
        assert found.device.type == device
        assert torch.equal(found.cpu(), reference)


def test_scalar_expf_overload_is_not_double_then_cast():
    x = torch.linspace(-11.0, 2.0, 16385)
    np.testing.assert_array_equal(_fsl_math.ordered_expf(x).numpy(), _expf(x).numpy())
    with pytest.raises(TypeError, match="float32"):
        _fsl_math.ordered_expf(x.double())


@CUDA
def test_many_distinct_intensities_match_serial_float_overloads():
    x = torch.linspace(0.2, 9.8, 16913)
    ref = _voxel_mixture(x, 2)
    actual = algorithm._ordered_initial(x.cuda(), 2)
    for a, b in zip(actual, ref):
        assert torch.equal(a.cpu(), b)


def test_ordered_initial_rejects_degenerate_distribution():
    with pytest.raises(ValueError, match="separable"):
        algorithm._ordered_initial(torch.ones(32), 1)
    with pytest.raises(RuntimeError, match="variance"):
        algorithm._ordered_initial(torch.tensor([1.0, 1.0, 2.0, 2.0, 3.0, 3.0]), 2)


@CUDA
def test_auto_nifti_round_trip_preserves_every_map(tmp_path):
    shape = (19, 17, 14)
    x, y, z = np.indices(shape)
    data = (20 + x * 8 + y * 3 + z).astype(np.float32)
    mask = ((x > 0) & (y > 1) & (z < 13)).astype(np.uint8)
    affine = np.diag([1.0, 1.3, 1.0, 1.0])
    img = nib.Nifti1Image(data, affine)
    msk = nib.Nifti1Image(mask, affine)
    nib.save(img, tmp_path / "img.nii")
    nib.save(msk, tmp_path / "mask.nii")
    data.setflags(write=False)
    config = {
        "device": "cuda",
        "bias_fwhm_mm": 3.0,
        "init_iterations": 4,
        "bias_iterations": 1,
        "fixed_iterations": 1,
    }
    model = pipeline.TorchFAST(**config)
    a = model(img, msk)
    b = model(tmp_path / "img.nii", tmp_path / "mask.nii")
    # NIfTI-1 stores a float32 sform. Compare both paths to their own input.
    saved_affine = nib.load(tmp_path / "img.nii").affine
    for name, vol in vars(a).items():
        if isinstance(vol, tuple):
            assert vol == getattr(b, name)
            continue
        saved = tmp_path / f"{name}.nii"
        getattr(b, name).save(saved)
        actual = nib.load(saved)
        np.testing.assert_array_equal(vol.affine, img.affine)
        np.testing.assert_array_equal(getattr(b, name).affine, saved_affine)
        np.testing.assert_array_equal(actual.affine, saved_affine)
        np.testing.assert_array_equal(vol.dataobj, actual.dataobj)
        assert vol.get_data_dtype() == actual.get_data_dtype()
