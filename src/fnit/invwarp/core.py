"""Invert a FSL pull warp on a specified output grid."""

from numbers import Integral, Real

import numpy as np
import torch

from ..applywarp.core import (FSL_FNIRT_DISPLACEMENT_FIELD, _fsl_voxel_matrix,
                              _load_nifti, _spatial_grid)
from ..convertwarp.core import _PullField, _device, _field_image, WarpFieldResult


def _correction_max_abs(correction):
    """Reduce the CPU stopping scalar without a full absolute-value scratch."""
    if (correction.device.type == "cpu" and not correction.requires_grad
            and correction.dtype in (torch.float32, torch.float64)
            and not torch._C._are_functorch_transforms_active()
            and torch.autograd.forward_ad.unpack_dual(correction).tangent is None):
        minimum, maximum = torch.aminmax(correction)
        value = torch.maximum(minimum.abs(), maximum.abs())
        if not bool(torch.isnan(value)):
            return value
    # Keep exceptional NaN payloads, CUDA, gradients and functional transforms
    # on the original operator path.
    return correction.abs().max()


def _dense_affine(field, design, mapped, fit, tolerance):
    """Recognise an affine only after checking *every* stored vector.

    Fit displacement components directly to avoid cancellation against large
    absolute coordinates. The centred voxel axes on a full lattice are
    orthogonal, so three marginal reductions suffice for the least squares fit.
    """
    if field.embedded_inverse is not None or min(field.shape) < 2:
        return None
    eps = np.finfo(np.float32).eps
    # Only a rejection test. Never infer a global model from sparse samples.
    if np.abs(design @ fit - mapped).max() > 16 * eps * max(1., np.abs(mapped).max()):
        return None
    data = field.values
    axes = [torch.arange(n, dtype=torch.float64, device=data.device) - (n - 1) / 2
            for n in field.shape]
    mean = data.mean((1, 2, 3), dtype=torch.float64)
    slopes = []
    for axis, n in enumerate(field.shape):
        dims = tuple(i+1 for i in range(3) if i != axis)
        margins = data.mean(dims, dtype=torch.float64)
        slopes.append((margins * axes[axis]).mean(1) * (12.0 / (n*n-1)))
    coefficients = torch.stack([*slopes, mean], dim=1)
    # Work in slices for unusually large inputs. Avoid a full N x 4 design.
    plane = mean[:, None, None, None] + slopes[2][:, None, None, None] * axes[2]
    plane = plane + slopes[1][:, None, None, None] * axes[1][:, None]
    step = max(1, 2**21 // (field.shape[1]*field.shape[2]))
    bound = torch.zeros_like(mean)
    for i in range(0, field.shape[0], step):
        predicted = plane + slopes[0][:, None, None, None] * axes[0][i:i+step, None, None]
        discrepancy = (predicted - data[:, i:i+step]).abs().amax((1, 2, 3))
        bound = torch.maximum(bound, discrepancy)
    scale = data.abs().amax((1, 2, 3)).double()
    stats = torch.cat([coefficients, bound[:, None], scale[:, None]], 1).cpu().numpy()
    # Componentwise guard in input storage precision and an independent bound
    # on inverse-coordinate error. Preserve the iterative path for ill-conditioned
    # maps, near folds, excessive displacement errors or very tight tolerances.
    if np.any(stats[:, 4] > eps * stats[:, 5]):
        return None
    model = np.eye(4)
    model[:3] = stats[:, :4]
    model[:3, 3] -= model[:3, :3] @ ((np.asarray(field.shape) - 1) / 2)
    model = model @ np.linalg.inv(field.scaled)
    if field.convention == "relative":
        model[:3, :3] += np.eye(3)
    if np.linalg.det(model[:3, :3]) <= 1e-8:
        return None
    inverse = np.linalg.inv(model)
    max_correction = float((np.abs(inverse[:3, :3]) @ stats[:, 4]).max())
    # Adjacent samples can differ by twice the residual bound. Do not mask
    # a possible local fold on a very fine lattice, even in a near-affine fit.
    lipschitz = 2 * max_correction * np.sum(1 / np.abs(np.diag(field.scaled)[:3]))
    if lipschitz >= 1 or max_correction >= min(tolerance, 1e-4):
        return None
    return inverse, float(stats[:, 4].max())


def _analytic_inverse(field, reference, inverse, output_convention, prepared_source):
    """Evaluate the inverse in NIfTI storage order, including beyond the FOV."""
    device = field.values.device
    scaled = _fsl_voxel_matrix(reference)
    # Reversed spatial layout gives contiguous x rows when saving as NIfTI.
    x, y, z = [torch.arange(n, device=device, dtype=torch.float64) * scaled[i, i]
               + scaled[i, 3] for i, n in enumerate(reference.shape)]
    transform = torch.as_tensor(inverse[:3], dtype=torch.float64, device=device)
    estimate = (transform[:, 3, None, None, None]
                + transform[:, 2, None, None, None] * z[:, None, None]
                + transform[:, 1, None, None, None] * y[:, None]
                + transform[:, 0, None, None, None] * x)
    # Measure actual forward residuals against the original samples, not the
    # model used for inversion. Out-of-field queries never enter the median.
    mapped, valid = field.sample(estimate, prepared_source=prepared_source)
    for i, coord in enumerate((x, y[:, None], z[:, None, None])):
        mapped[i].sub_(coord)
        if output_convention == "relative":
            estimate[i].sub_(coord)
    error = mapped.square_().sum(0).sqrt_()
    output = estimate.float().permute(0, 3, 2, 1)
    return output, error, valid


class TorchInvWarp:
    """Invert FSL fields by affine, fixed-point or spline simplex inversion."""

    def __init__(self, device="cpu"):
        self.device = _device(device)

    @torch.inference_mode()
    def __call__(self, reference, warp, *, warp_convention="auto",
                 output_convention="relative", iterations=30, tolerance_mm=0.01):
        if output_convention not in ("relative", "absolute"):
            raise ValueError("output_convention must be relative or absolute")
        if isinstance(iterations, bool) or not isinstance(iterations, Integral) or iterations < 1:
            raise ValueError("iterations must be a positive integer")
        if (isinstance(tolerance_mm, bool) or not isinstance(tolerance_mm, Real)
                or not np.isfinite(tolerance_mm) or tolerance_mm <= 0):
            raise ValueError("tolerance_mm must be finite and positive")
        reference = _load_nifti(reference, "reference")
        if len(reference.shape) != 3:
            raise ValueError("reference must be a 3D NIfTI image")
        field = _PullField(warp, self.device, warp_convention)
        # This field is fixed throughout one inversion. CPU grid_sample uses
        # channels-last storage; prepare it once instead of copying each call.
        prepared_source = (field.values[None].contiguous(memory_format=torch.channels_last_3d)
                           if self.device.type == "cpu" else None)
        axes = torch.meshgrid(
            *(torch.linspace(0, size - 1, min(size, 5), device=self.device,
                              dtype=torch.float64) for size in field.shape), indexing="ij")
        grid = torch.stack(axes).reshape(3, -1)
        scaled = torch.as_tensor(field.scaled, dtype=torch.float64, device=self.device)
        sample_mm = (scaled[:3, :3] @ grid + scaled[:3, 3:4]).reshape(
            3, *(min(size, 5) for size in field.shape))
        if self.device.type == "cpu":
            mapped, _ = field.sample(sample_mm, prepared_source=prepared_source, calculate_valid=False)
        else:
            mapped, _ = field.sample(sample_mm)
        x = np.column_stack((sample_mm.reshape(3, -1).T.cpu().numpy(),
                             np.ones(sample_mm.numel() // 3)))
        y = mapped.reshape(3, -1).T.cpu().numpy()
        fit, _, _, _ = np.linalg.lstsq(x, y, rcond=None)
        affine = np.eye(4, dtype=np.float64)
        affine[:3, :3] = fit[:3].T
        affine[:3, 3] = fit[3]
        if abs(float(np.linalg.det(affine[:3, :3]))) < 1e-8:
            raise ValueError("warp has a singular global affine component")
        dense = _dense_affine(field, x, y, fit, tolerance_mm)
        if dense is not None:
            output, error, valid = _analytic_inverse(
                field, reference, dense[0], output_convention, prepared_source)
            fraction, residual = torch.stack((
                valid.float().mean().double(), error.masked_fill_(~valid, torch.nan).nanmedian()
            )).cpu().tolist()
            # This new FP32 tensor owns the output. Do not duplicate the entire
            # array after transfer to the CPU; the NumPy view retains its storage.
            image = _field_image(reference, output, copy_data=False, intent_code=(
                FSL_FNIRT_DISPLACEMENT_FIELD if output_convention == "relative" else 0))
            return WarpFieldResult(image, fraction, {
                "device": str(self.device), "output_convention": output_convention,
                "input_convention": field.convention,
                "iterations": iterations, "tolerance_mm": tolerance_mm,
                "iterations_used": 0, "converged": True,
                "solver": "analytic_affine", "max_affine_fit_error_mm": dense[1],
                "median_residual_mm_in_field": residual if fraction else None,
                "matrix_coordinates": "FSL scaled-mm",
            })
        inverse = torch.as_tensor(np.linalg.inv(affine), dtype=torch.float64,
                                  device=self.device)
        target = _spatial_grid(reference.shape, _fsl_voxel_matrix(reference),
                               self.device).reshape(3, *reference.shape)
        flat = target.reshape(3, -1)
        estimate = (inverse[:3, :3] @ flat
                    + inverse[:3, 3:4]).reshape(target.shape)
        # CPU scratch avoids two full FP64 allocations per iteration. CUDA can
        # reuse the unsqueezed source view without changing its memory layout.
        if self.device.type == "cpu":
            residual_buffer = torch.empty_like(flat)
            correction_buffer = torch.empty_like(flat)
        else:
            prepared_source = field.values[None]
        converged = False
        for iteration in range(iterations):
            mapped, _ = field.sample(estimate, prepared_source=prepared_source, calculate_valid=False)
            if self.device.type == "cpu":
                torch.sub(flat, mapped.reshape(3, -1), out=residual_buffer)
                torch.mm(inverse[:3, :3], residual_buffer, out=correction_buffer)
                correction = correction_buffer
                estimate.add_(correction.reshape(target.shape))
            else:
                correction = inverse[:3, :3] @ (target - mapped).reshape(3, -1)
                estimate = estimate + correction.reshape(target.shape)
            if float(_correction_max_abs(correction)) < tolerance_mm:
                converged = True
                break
            # Keep fast convergence and short explicit iteration budgets
            # unchanged. Difficult spline fields can oscillate indefinitely
            # under fixed-point updates. Use the remaining budget for local
            # affine inversion and verify every final point independently.
            if field.embedded_inverse is not None and iteration == 3 and iterations > 4:
                from ._simplex import _inverse_spline
                return _inverse_spline(field, reference, target, output_convention,
                                       iterations, tolerance_mm, iteration + 1, inverse[:3, :3])
        mapped, valid = field.sample(estimate, prepared_source=prepared_source)
        error = (mapped - target).square().sum(dim=0).sqrt()
        output = estimate - target if output_convention == "relative" else estimate
        if self.device.type == "cuda":
            # Cast once into a fresh FP32 buffer ordered for NIfTI x rows.
            output = output.permute(0, 3, 2, 1).to(
                dtype=torch.float32, memory_format=torch.contiguous_format).permute(0, 3, 2, 1)
        image = _field_image(reference, output, copy_data=self.device.type != "cuda", intent_code=(
            FSL_FNIRT_DISPLACEMENT_FIELD if output_convention == "relative" else 0))
        return WarpFieldResult(image, float(valid.float().mean().cpu()), {
            "device": str(self.device), "output_convention": output_convention,
            "input_convention": field.convention,
            "iterations": iterations, "tolerance_mm": tolerance_mm,
            "iterations_used": iteration + 1, "converged": converged,
            "median_residual_mm_in_field": float(error[valid].median().cpu()) if valid.any() else None,
            "matrix_coordinates": "FSL scaled-mm",
        })

    def run(self, reference, warp, output, **kwargs):
        return self(reference, warp, **kwargs).save(output)


def invwarp(reference, warp, **kwargs):
    device = kwargs.pop("device", "cpu")
    return TorchInvWarp(device)(reference, warp, **kwargs)
