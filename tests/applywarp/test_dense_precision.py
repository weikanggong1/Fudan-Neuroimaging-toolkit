"""Numerical checks for dense relative fields, independent of an FSL install."""
import nibabel as nib
import numpy as np
import pytest
import torch

from fnit.applywarp import TorchApplyWarp, core


@pytest.fixture(params=["cpu", "cuda"])
def device(request):
    if request.param == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    return request.param


@pytest.mark.parametrize("intent", [0, 2006])
@pytest.mark.parametrize("handedness", [-1, 1])
def test_aligned_grid_uses_scaled_mm_before_float32_voxel_mapping(device, intent, handedness):
    shape = (13, 12, 11)
    affine = np.diag([2 * handedness, 2.5, 3, 1])
    spacing = np.abs(np.diag(affine)[:3])
    image = nib.Nifti1Image(np.zeros(shape, dtype=np.float32), affine)
    rng = np.random.default_rng(872)
    displacement = rng.normal(0.3, 0.2, (*shape, 3)).astype(np.float32)
    field = nib.Nifti1Image(displacement, affine)
    field.header["intent_code"] = intent
    premat = np.eye(4)
    premat[:3, 3] = (0.161, -0.26, 0.43)
    plan = TorchApplyWarp(device).prepare(
        image, image, warp=field, warp_convention="relative", premat=premat,
    )

    xyz = np.indices(shape).reshape(3, -1).T
    if handedness > 0:
        xyz[:, 0] = (shape[0] - 1) - xyz[:, 0]
    offsets = displacement.reshape(-1, 3)
    if intent == 2006:
        # Independent full design-matrix solution, including the intercept.
        design = np.column_stack((xyz, np.ones(xyz.shape[0])))
        fitted = np.linalg.lstsq(design, offsets, rcond=None)[0]
        offsets = (offsets - design @ fitted).astype(np.float32)
        fitted[:3] += np.diag(spacing)
        a, b, c, shift = fitted.astype(np.float32)
        i, j, k = xyz.astype(np.float32).T
        mm = i[:, None]*a + j[:, None]*b + k[:, None]*c + shift
    else:
        mm = (xyz * spacing).astype(np.float32)
    inverse_scale = (1 / spacing).astype(np.float32)
    translation = (-premat[:3, 3] / spacing).astype(np.float32)
    queries = ((mm + offsets) * inverse_scale + translation).astype(np.float64)
    if handedness > 0:
        queries[:, 0] = shape[0] - 1 - queries[:, 0]
    expected = torch.as_tensor(queries.T.reshape(3, *shape), device=device)
    assert torch.equal(plan._grid, core._to_grid(expected, shape).float())
    assert plan._coordinates.dtype == torch.float64
    assert torch.equal(plan._valid, core._inside(plan._coordinates, shape))


def test_nonidentity_postmat_keeps_field_sampling(monkeypatch):
    def unexpected(*args, **kwargs):
        pytest.fail("A postmat requires sampling the displacement field")

    monkeypatch.setattr(core, "_aligned_relative_queries", unexpected)
    shape = (9, 7, 6)
    image = nib.Nifti1Image(np.zeros(shape, np.float32), np.eye(4))
    field = nib.Nifti1Image(np.zeros((*shape, 3), np.float32), np.eye(4))
    matrix = np.eye(4)
    matrix[1, 3] = 0.25
    result = TorchApplyWarp("cpu")(image, image, warp=field, warp_convention="relative",
                                   postmat=matrix)
    assert not result.valid_mask[:, 0].any()
    assert result.valid_mask[:, 1:].all()


def test_sequential_read_preserves_mapped_and_contiguous_results(device, tmp_path, monkeypatch):
    path = tmp_path / "moving.nii"
    values = np.random.default_rng(17).normal(size=(13, 12, 11)).astype(np.float32)
    image = nib.Nifti1Image(values, np.diag([-2, 2.5, 3, 1]))
    nib.save(image, path)
    matrix = np.eye(4)
    matrix[:3, 3] = (0.33, -0.44, 0.55)
    plan = TorchApplyWarp(device).prepare(image, image, premat=matrix)
    contiguous = plan.apply(image)
    direct = plan.apply(path)
    monkeypatch.setattr(core, "_SEQUENTIAL_READ_LIMIT_BYTES", 0)
    mapped = plan.apply(path)
    for result in (direct, mapped):
        np.testing.assert_array_equal(result.image.dataobj.view(np.uint32),
                                      contiguous.image.dataobj.view(np.uint32))
        np.testing.assert_array_equal(result.valid_mask, contiguous.valid_mask)
        assert result.image.header.binaryblock == contiguous.image.header.binaryblock
