"""Analytic checks for extrapolation and guards. No benchmark images."""

import nibabel as nib
import numpy as np
import pytest
import torch

from fnit.applywarp.core import _fsl_voxel_matrix
from fnit.invwarp import TorchInvWarp


def _grid(image):
    return nib.affines.apply_affine(
        _fsl_voxel_matrix(image), np.indices(image.shape[:3]).transpose(1, 2, 3, 0))


@pytest.mark.parametrize("device", ["cpu"] + (["cuda:0"] if torch.cuda.is_available() else []))
@pytest.mark.parametrize("input_mode", ["relative", "absolute"])
@pytest.mark.parametrize("output_mode", ["relative", "absolute"])
@pytest.mark.parametrize("x_step", [-1.25, 1.25])
def test_affine_extrapolation_over_different_grids(device, input_mode, output_mode, x_step):
    native = nib.Nifti1Image(np.zeros((28, 19, 23), np.uint8),
                            np.diag([x_step, 1.5, 2.25, 1.]))
    geometry = np.diag([-2., 2.25, 2.5, 1.])
    template = nib.Nifti1Image(np.zeros((12, 9, 11), np.uint8), geometry)
    forward = np.array([[1.08, -0.07, 0.01, 1.9], [0.02, 1.03, 0.05, -1.2],
                        [-0.03, 0., 0.97, 0.7], [0., 0., 0., 1.]])
    coordinates = _grid(template)
    raw = nib.affines.apply_affine(forward, coordinates)
    if input_mode == "relative":
        raw -= coordinates
    warp = nib.Nifti1Image(raw.astype(np.float32), geometry)
    result = TorchInvWarp(device)(native, warp, warp_convention=input_mode,
                                  output_convention=output_mode)
    expected = nib.affines.apply_affine(np.linalg.inv(forward), _grid(native))
    indices = nib.affines.apply_affine(np.linalg.inv(_fsl_voxel_matrix(template)), expected)
    inside = np.all((indices >= -1e-6) & (indices <= np.array(template.shape)-1+1e-6), -1)
    assert 0 < inside.mean() < 0.5
    assert result.valid_fraction == pytest.approx(inside.mean(), abs=1e-7)
    if output_mode == "relative":
        expected -= _grid(native)
    np.testing.assert_allclose(result.image.dataobj, expected, rtol=0, atol=5e-6)
    np.testing.assert_array_equal(result.image.affine, native.affine)
    assert int(result.image.header["intent_code"]) == (2006 if output_mode == "relative" else 0)
    assert result.qc["solver"] == "analytic_affine"
    assert result.qc["median_residual_mm_in_field"] < 1e-5
    assert result.qc["iterations_used"] == 0


@pytest.mark.parametrize("offset", [1e-8, 0.025, 2.0])
def test_sparse_grid_cannot_hide_local_warp_or_fold(offset):
    grid = np.diag([-1., 1., 1., 1.])
    ref = nib.Nifti1Image(np.zeros((17, 17, 17), np.uint8), grid)
    displacement = np.zeros((*ref.shape, 3), np.float32)
    # All five-by-five-by-five initial probes miss the modified voxel.
    displacement[7, 7, 7, 0] = offset
    warp = nib.Nifti1Image(displacement, grid)
    result = TorchInvWarp("cpu")(ref, warp, warp_convention="relative", iterations=1,
                                 tolerance_mm=1e-10)
    assert result.qc["iterations_used"] == 1
    assert not result.qc["converged"]
    assert float(result.image.dataobj[7, 7, 7, 0]) == pytest.approx(-offset)


@pytest.mark.parametrize("device", ["cpu"] + (["cuda:0"] if torch.cuda.is_available() else []))
def test_empty_overlap_and_independent_float32_storage(device, tmp_path):
    matrix = np.diag([-1., 1., 1., 1.])
    data = np.zeros((9, 11, 13, 3), np.float32)
    data[..., 0] = 80.
    warp = nib.Nifti1Image(data, matrix)
    ref = nib.Nifti1Image(np.zeros(data.shape[:3], np.float32), matrix)
    first = TorchInvWarp(device)(ref, warp, warp_convention="relative")
    second = TorchInvWarp(device)(ref, warp, warp_convention="relative")
    assert first.valid_fraction == 0
    assert first.qc["median_residual_mm_in_field"] is None
    assert not np.shares_memory(first.image.dataobj, data)
    assert not np.shares_memory(first.image.dataobj, second.image.dataobj)
    first.image.dataobj[1, 2, 3, 0] = 100.
    second.save(tmp_path / "inverse.nii")
    stored = nib.load(tmp_path / "inverse.nii")
    assert stored.get_data_dtype() == np.float32
    np.testing.assert_array_equal(stored.get_fdata()[..., 0], -80.)


def test_other_field_callers_keep_an_independent_image():
    from fnit.convertwarp.core import _field_image

    ref = nib.Nifti1Image(np.zeros((3, 4, 5), np.float32), np.eye(4))
    source = torch.ones((3, 3, 4, 5), dtype=torch.float32)
    result = _field_image(ref, source)
    source.zero_()
    np.testing.assert_array_equal(result.dataobj, 1.)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
@pytest.mark.parametrize("input_mode", ["relative", "absolute"])
def test_cuda_intermediate_steps_reuse_source_and_still_check_final_grid(input_mode):
    from fnit.convertwarp.core import _PullField

    shape = (15, 13, 9)
    geometry = np.diag([-1., 1., 1., 1.])
    reference = nib.Nifti1Image(np.zeros(shape, np.uint8), geometry)
    data = np.random.default_rng(23).uniform(-0.2, 0.2, (*shape, 3)).astype(np.float32)
    coordinates = _grid(reference)
    if input_mode == "absolute":
        data += coordinates
    warp = nib.Nifti1Image(data, geometry)
    field = _PullField(warp, torch.device("cuda:0"), input_mode)
    source = field.values[None]
    query = torch.as_tensor(coordinates + 0.25, device="cuda:0").movedim(-1, 0)
    expected, valid = field.sample(query)
    intermediate, missing = field.sample(query, prepared_source=source, calculate_valid=False)
    final, measured = field.sample(query, prepared_source=source)
    assert missing is None and valid.any() and not valid.all()
    assert torch.equal(valid, measured)
    assert torch.equal(intermediate.view(torch.int64), expected.view(torch.int64))
    assert torch.equal(final.view(torch.int64), expected.view(torch.int64))
