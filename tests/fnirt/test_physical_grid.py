"""Physical derivatives, oblique affine identities and output interpolation."""

import nibabel as nib
import numpy as np
import pytest
import torch

import fnit.fnirt.registration as reg
from fnit.flirt.coordinates import flirt_to_world_affine


DEVICES = ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA unavailable"))]


@pytest.mark.parametrize("device", DEVICES)
def test_gradient_is_float_division_in_millimetres(device):
    sizes = np.array([3.125, 3.125, 3.7], np.float32)
    shape, spacing = (7, 8, 9), (2, 2, 2)
    rng = np.random.default_rng(433)
    values = rng.uniform(0.1, 230., size=shape).astype(np.float32)
    moving = torch.from_numpy(values).to(device)
    opts = dict(device=device, dtype=torch.float64)
    bases = reg.spline_bases(shape, spacing, sizes, **opts)
    bending = reg.BendingOperator(shape, spacing, sizes, **opts)
    mm_to_voxel = torch.diag(moving.new_tensor([*(1 / sizes), 1]))
    coordinates = torch.stack(torch.meshgrid(
        *[torch.arange(n, device=device, dtype=torch.float32) for n in shape], indexing="ij"))
    target = coordinates * moving.new_tensor(sizes)[:, None, None, None]
    affine = torch.diag(torch.tensor([*sizes, 1.], **opts))
    level = reg._LevelSystem(
        moving, moving, None, None, mm_to_voxel, target, torch.eye(4, device=device),
        bases, bending, 0., False, False, coordinate_affine=affine, moving_voxel_sizes=sizes,
    )
    coef = torch.zeros((3, *reg.fsl_control_shape(shape, spacing)), **opts)
    state = level.evaluate(coef, coef.new_ones(()), derivatives=True)
    query = target * mm_to_voxel.diag()[:3, None, None, None]
    _, _, derivative = reg._trilinear_sample(moving, query)
    voxel = derivative.cpu().numpy()
    expected = voxel / sizes[:, None, None, None]
    assert np.any(expected != voxel * (1 / sizes)[:, None, None, None])
    np.testing.assert_array_equal(state["gradient_fsl"].cpu().numpy(), expected)


@pytest.mark.parametrize("mode", ["same", "world", "different", "tiny"])
def test_orthogonal_fsl_grid_does_not_acquire_fictitious_offsets(mode, monkeypatch):
    affine = np.array([[-3.958, .285, .119, 136.3241], [.225, 3.913, .24, -91.1823],
                       [-.011, -.213, 3.992, -32.23472], [0., 0., 0., 1.]])
    volume = np.arange(18*19*20, dtype=np.float32).reshape(18, 19, 20) + 1
    moving = nib.Nifti1Image(volume, affine)
    other = affine.copy()
    if mode == "different":
        other[1, 3] += 17.5
    fixed = nib.Nifti1Image(volume, other)
    sizes = (4., 4., 4.0001)
    moving.header.set_zooms(sizes)
    fixed.header.set_zooms(sizes)
    fit = np.eye(4)
    if mode == "tiny":
        fit[0, 3] = 2e-13
    initial = flirt_to_world_affine(fit, moving.affine, fixed.affine,
                                    moving.shape, fixed.shape,
                                    moving.header.get_zooms(), fixed.header.get_zooms())
    if mode == "world":
        initial = np.eye(4)

    class Done(Exception):
        pass

    def inspect(*args, **kwargs):
        matrix = args[6].cpu().numpy()
        if mode == "tiny":
            assert abs(matrix[0, 3]) > 1.e-13
        else:
            np.testing.assert_array_equal(matrix, np.eye(4))
        raise Done

    monkeypatch.setattr(reg, "_LevelSystem", inspect)
    with pytest.raises(Done):
        reg.TorchFNIRT(config="gm", device="cpu")(moving, fixed, initial)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("shift", [0.25, -0.25])
def test_iout_keeps_partial_edge_outside_fit_support(shift, device):
    image = nib.Nifti1Image(np.ones((10, 11, 12), np.float32), np.diag([-2., 2., 2., 1.]))
    config = reg.GMFNIRTConfig(
        subsampling=(1,), maximum_iterations=(0,), input_fwhm_mm=(0.,),
        reference_fwhm_mm=(0.,), regularization=(30.,),
        estimate_intensity=(False,), apply_reference_mask=(False,),
    )
    initial = np.eye(4)
    initial[0, 3] = -2.0 * shift
    result = reg.TorchFNIRT(config=config, device=device)(image, image, initial)
    expected = np.ones(image.shape, dtype=np.float32)
    expected[0 if shift > 0 else -1] = 0.75
    np.testing.assert_array_equal(result.moved.dataobj, expected)
    np.testing.assert_array_equal(result.modulated_gm.dataobj, expected)
    assert result.qc["levels"][0]["mask_voxels"] == 9 * 11 * 12


@pytest.mark.parametrize("device", DEVICES)
def test_outside_support_matches_zero_padded_values(device):
    volume = torch.ones(4, 4, 4)
    query = torch.tensor([[-.25, -2., 3.5, 3., 3.75], [.5]*5, [-.5, .25, 3.5, .25, .5]])
    value, valid, _ = reg._trilinear_sample(
        volume.to(device), query.to(device), derivatives=False, retain_extrapolated=True)
    assert valid.tolist() == [False, False, False, True, False]
    torch.testing.assert_close(value.cpu(), torch.tensor([.375, 0., .25, 1., .25]))


@pytest.mark.parametrize("spacing, expected", [(2., False), (2.1, True)])
def test_gm_dual_evaluation_uses_only_distinct_derivative_scales(spacing, expected):
    x, y, z = np.indices((12, 13, 14))
    signal = np.exp(-((x-6)**2 + (y-5)**2 + (z-7)**2)/24).astype('f')
    grid = np.diag([-2., spacing, 2., 1.])
    moving = nib.Nifti1Image(np.roll(signal, 1, 0), grid)
    fixed = nib.Nifti1Image(signal, grid)
    config = reg.GMFNIRTConfig(
        subsampling=(1,), maximum_iterations=(1,), input_fwhm_mm=(0.,),
        reference_fwhm_mm=(0.,), regularization=(30.,),
        estimate_intensity=(True,), apply_reference_mask=(False,))
    result = reg.TorchFNIRT(config=config)(moving, fixed, np.eye(4))
    assert bool(result.qc["reciprocal_levels"]) == expected
    assert len(result.qc["gradient_evaluations"]) == (2 if expected else 1)
    assert result.qc["levels"][-1]["topology_projection"]["succeeded"]
    jacobian = reg._spline_jacobian(
        torch.from_numpy(result.coefficients).movedim(-1, 0).double(),
        fixed.shape, result.qc["knot_spacing_voxels"], fixed.header.get_zooms())
    np.testing.assert_allclose(jacobian.numpy(), result.nonlinear_jacobian.dataobj, atol=1e-6)


@pytest.mark.parametrize("device", DEVICES)
def test_t1_merges_parameter_fields_then_recomputes_output(device):
    x, y, z = np.indices((16, 16, 18))
    signal = np.exp(-((x-6)**2 + (y-7)**2 + (z-8)**2) / 35).astype("f")
    grid = np.diag([-1.3, 2., 2., 1.])
    moving = nib.Nifti1Image(np.roll(signal, 1, 0), grid)
    fixed = nib.Nifti1Image(signal, grid)
    config = reg.T1FNIRTConfig(
        subsampling=(2, 1), maximum_iterations=(1, 1), input_fwhm_mm=(2., 0.),
        reference_fwhm_mm=(2., 0.), regularization=(150., 30.),
        estimate_intensity=(True, False), apply_reference_mask=(False, False))
    result = reg.TorchFNIRT(config=config, device=device)(moving, fixed, np.eye(4))
    qc = result.qc
    assert qc["gradient_evaluations"] == ["reciprocal", "division"]
    assert len(qc["reciprocal_levels"]) == len(qc["levels"]) == 2
    assert qc["levels"][0]["direct_before_merge"] is None
    assert np.isfinite(qc["levels"][-1]["direct_before_merge"]["cost"])
    assert qc["topology_projection_required"] == any(
        level["topology_projection_required"] for level in qc["levels"] + qc["reciprocal_levels"])
    jacobian = reg._spline_jacobian(
        torch.from_numpy(result.coefficients).movedim(-1, 0).double(),
        fixed.shape, qc["knot_spacing_voxels"], fixed.header.get_zooms())
    np.testing.assert_allclose(jacobian.numpy(), result.nonlinear_jacobian.dataobj, atol=1e-6)
