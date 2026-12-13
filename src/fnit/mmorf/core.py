"""PyTorch implementation of the MMORF scalar-plus-tensor registration path.

The public transform follows MMORF 0.3.2: the warp is sampled on the common
reference grid and stores millimetre displacement along the reference image
axes. Each input affine is an FSL scaled-mm matrix mapping that input into the
common space. This convention differs from FNIRT/applywarp displacement fields.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache, wraps
import json
import math
import os
from pathlib import Path
import time

import nibabel as nib
import numpy as np
import torch
import torch.nn.functional as F
from scipy.ndimage import spline_filter

from .._dmri import configure_device, image_like
from .._sampling_plan import SamplingGeometry
from ..flirt import flirt_to_world_affine, world_to_flirt_affine
from ..fnirt.spline import BendingOperator


MMORF_VERSION = "0.3.2"
MMORF_COMMIT = "1c1c13b8368f05e1a79a6dafe919d6b61df36bd6"
MMORF_WARP_UNITS = "reference_axis_mm"


@dataclass(frozen=True)
class MMORFConfig:
    """The five-level MMORF 0.3.2 registration schedule.

    ``warp_resolution_mm``, smoothing, regularisation and iteration counts are
    the defaults documented by MMORF.  The deformation uses MMORF's cubic
    B-spline lattice, symmetric scalar/tensor costs, local finite-strain tensor
    reorientation and the later-level SPRED penalty. The parameter update uses
    limited-memory BFGS by default. The optional SCG path compares against
    the CPU v1.0.1 optimiser and uses analytic spline Jacobians. Neither
    path reproduces the sparse CUDA LM/MM solve.
    """

    warp_resolution_mm: tuple[float, ...] = (32.0, 32.0, 16.0, 8.0, 4.0)
    smoothing_mm: tuple[float, ...] = (8.0, 8.0, 4.0, 2.0, 1.0)
    regularization: tuple[float, ...] = (4.0e5, 3.7e-1, 3.1e-1, 2.6e-1, 2.2e-1)
    iterations: tuple[int, ...] = (5, 5, 5, 5, 5)
    scalar_weight: float = 1.0
    tensor_weight: float = 1.0
    learning_rate: float = 1.0
    optimizer: str = "lbfgs"

    def __post_init__(self):
        if self.optimizer not in ("lbfgs", "scg"):
            raise ValueError("optimizer must be 'lbfgs' or 'scg'")
        if self.optimizer == "scg" and not (0 < self.learning_rate <= 1):
            raise ValueError("SCG learning_rate must lie in (0, 1]")
        count = len(self.warp_resolution_mm)
        if count == 0 or any(
            len(value) != count
            for value in (
                self.smoothing_mm,
                self.regularization,
                self.iterations,
            )
        ):
            raise ValueError("all MMORF schedules must have the same non-zero length")
        if any(value <= 0 for value in self.warp_resolution_mm):
            raise ValueError("warp resolutions must be positive")
        if any(value < 0 for value in self.smoothing_mm + self.regularization):
            raise ValueError("smoothing and regularisation must be non-negative")
        if any(value < 1 for value in self.iterations):
            raise ValueError("iteration counts must be positive")


@dataclass(frozen=True)
class MMORFResult:
    warp: nib.Nifti1Image
    jacobian: nib.Nifti1Image
    warped_scalar: nib.Nifti1Image
    warped_tensor: nib.Nifti1Image
    qc: dict
    warped_scalars: tuple[nib.Nifti1Image, ...] = ()

    def save(self, output_dir, *, overwrite=False):
        output_dir = Path(output_dir).expanduser()
        paths = {
            output_dir / "mmorf_warp.nii.gz": self.warp,
            output_dir / "mmorf_jacobian.nii.gz": self.jacobian,
            output_dir / "mmorf_warped_scalar.nii.gz": self.warped_scalar,
            output_dir / "mmorf_warped_tensor.nii.gz": self.warped_tensor,
        }
        paths.update({
            output_dir / f"mmorf_warped_scalar_{index}.nii.gz": image
            for index, image in enumerate(self.warped_scalars[1:], 2)
        })
        report = output_dir / "mmorf_report.json"
        existing = [path for path in (*paths, report) if path.exists()]
        if existing and not overwrite:
            raise FileExistsError(f"output exists: {existing[0]}; pass overwrite=True")
        output_dir.mkdir(parents=True, exist_ok=True)
        for path, image in paths.items():
            nib.save(image, str(path))
        if overwrite:
            for stale in output_dir.glob("mmorf_warped_scalar_*.nii.gz"):
                if stale not in paths:
                    stale.unlink()
        report.write_text(json.dumps(self.qc, indent=2) + "\n", encoding="utf-8")
        return {**{path.name: path for path in paths}, report.name: report}


def _load_image(value, name, *, frames=None):
    image = nib.load(os.fspath(value)) if isinstance(value, (str, os.PathLike)) else value
    if not isinstance(image, (nib.Nifti1Image, nib.Nifti2Image)):
        raise TypeError(f"{name} must be a NIfTI path or image")
    data = np.asarray(image.dataobj, dtype=np.float32)
    if frames is None and data.ndim != 3:
        raise ValueError(f"{name} must be a 3D image")
    if frames is not None and (data.ndim != 4 or data.shape[3] != frames):
        raise ValueError(f"{name} must be a 4D image with {frames} frames")
    if not np.isfinite(data).all():
        raise ValueError(f"{name} contains NaN or infinity")
    return image, data


def _load_matrix(value):
    if value is None:
        return np.eye(4, dtype=np.float64)
    matrix = np.loadtxt(os.fspath(value)) if isinstance(value, (str, os.PathLike)) else value
    matrix = np.asarray(matrix, dtype=np.float64)
    if matrix.shape != (4, 4) or not np.isfinite(matrix).all():
        raise ValueError("an MMORF affine must be one finite 4x4 matrix")
    if not np.allclose(matrix[3], (0, 0, 0, 1), atol=1e-8, rtol=0):
        raise ValueError("an MMORF affine must be homogeneous")
    if abs(float(np.linalg.det(matrix[:3, :3]))) < 1e-10:
        raise ValueError("an MMORF affine must be invertible")
    return matrix


def _items(value):
    return list(value) if isinstance(value, (tuple, list)) else [value]


def _pair_affines(value, count, name):
    if value is None:
        return [None] * count
    if count == 1:
        values = _items(value)
        return values if len(values) == 1 else [value]
    values = _items(value)
    if len(values) != count:
        raise ValueError(f"{name} must contain one affine per scalar pair")
    return values


def _tensor_fa_image(image, data):
    """Calculate an FA contrast for linear registration, without tensor fitting."""
    xx, xy, xz, yy, yz, zz = np.moveaxis(data, -1, 0)
    trace = xx + yy + zz
    squared = xx * xx + yy * yy + zz * zz + 2 * (xy * xy + xz * xz + yz * yz)
    fa = np.sqrt(np.maximum(1.5 * (squared - trace * trace / 3) /
                            np.maximum(squared, 1e-20), 0)).astype(np.float32)
    return image_like(fa, image)


def _auto_affine(moving, fixed, *, device, dof, cost):
    from ..flirt import TorchFLIRT

    return TorchFLIRT(device=device, dof=dof, cost=cost)(moving, fixed).matrix


def _same_grid(left, right):
    return left.shape[:3] == right.shape[:3] and np.allclose(
        left.affine, right.affine, atol=1e-5, rtol=0
    )


def _same_image(left, left_data, right, right_data):
    return _same_grid(left, right) and np.array_equal(left_data, right_data)


def _compose_affine(moving, intermediate, common, first, second):
    forward = _world_forward(second, intermediate, common) @ _world_forward(
        first, moving, intermediate
    )
    return world_to_flirt_affine(
        forward, moving.affine, common.affine, moving.shape[:3],
        common.shape[:3], moving.header.get_zooms()[:3],
        common.header.get_zooms()[:3],
    )


def _world_forward(matrix, image, common):
    return flirt_to_world_affine(
        _load_matrix(matrix),
        image.affine,
        common.affine,
        image.shape[:3],
        common.shape[:3],
        image.header.get_zooms()[:3],
        common.header.get_zooms()[:3],
    )


def _grid(shape, *, device, dtype=torch.float32):
    return torch.stack(
        torch.meshgrid(
            *(torch.arange(size, device=device, dtype=dtype) for size in shape),
            indexing="ij",
        )
    )


def _normalised_grid(coordinates, shape):
    values = []
    for axis, size in enumerate(shape):
        values.append(
            torch.zeros_like(coordinates[axis])
            if size == 1
            else 2 * coordinates[axis] / (size - 1) - 1
        )
    return torch.stack(values, dim=-1).permute(2, 1, 0, 3)[None]


def _sample(data, coordinates, *, mode="bilinear"):
    if data.ndim == 3:
        data = data[None]
    sampled = F.grid_sample(
        data.permute(0, 3, 2, 1)[None],
        _normalised_grid(coordinates, data.shape[1:]).to(data.dtype),
        mode=mode,
        padding_mode="zeros",
        align_corners=True,
    )[0]
    return sampled.permute(0, 3, 2, 1)


@lru_cache(maxsize=16)
def _mirror_operator(size):
    """Inverse of the cubic knot sampling matrix at whole-sample mirror edges."""
    from scipy.linalg import solve_banded

    diagonals = np.ones((3, size), dtype=np.float64)
    diagonals[1] = 4.0
    diagonals[0, 1] = diagonals[2, -2] = 2.0
    return solve_banded((1, 1), diagonals, 6.0 * np.eye(size))


def _cubic_spline_coefficients(data, *, use_cuda_filter=False):
    """Prefilter voxel values into regular cubic B-spline coefficients."""
    if data.ndim == 3:
        data = data[None]
    if use_cuda_filter and data.is_cuda and max(data.shape[1:]) <= 512:
        # As in scipy's float32 spline_filter, round only between axis passes.
        # FP64 here keeps TF32 matrix multiplication from rounding the inverse.
        result = data.detach()
        for axis, size in enumerate(data.shape[1:], 1):
            if size < 2:
                continue
            inverse = torch.as_tensor(_mirror_operator(size), device=data.device)
            lines = result.movedim(axis, -1)
            result = (lines.double() @ inverse.T).to(data.dtype).movedim(-1, axis)
        return result
    array = data.detach().cpu().numpy()
    coefficients = np.stack(
        [
            spline_filter(channel, order=3, output=np.float32, mode="mirror")
            for channel in array
        ]
    )
    return torch.as_tensor(
        coefficients, device=data.device, dtype=data.dtype
    )


def _sample_cubic(coefficients, coordinates):
    """Sample cubic coefficients via the exact eight-trilinear factorisation."""
    if coefficients.ndim == 3:
        coefficients = coefficients[None]

    positions = []
    grouped_weights = []
    for axis in range(3):
        coordinate = coordinates[axis]
        integer = torch.floor(coordinate)
        fraction = coordinate - integer
        one_minus = 1.0 - fraction
        w0 = one_minus.pow(3) / 6.0
        w1 = (3.0 * fraction.pow(3) - 6.0 * fraction.square() + 4.0) / 6.0
        w2 = (
            -3.0 * fraction.pow(3)
            + 3.0 * fraction.square()
            + 3.0 * fraction
            + 1.0
        ) / 6.0
        w3 = fraction.pow(3) / 6.0
        g0 = w0 + w1
        g1 = w2 + w3
        positions.append(
            (
                integer - 1.0 + w1 / g0,
                integer + 1.0 + w3 / g1,
            )
        )
        grouped_weights.append((g0, g1))

    sampled = coefficients.new_zeros(
        (coefficients.shape[0], *coordinates.shape[1:])
    )
    for xo in range(2):
        for yo in range(2):
            for zo in range(2):
                sample_coordinates = torch.stack(
                    (
                        positions[0][xo],
                        positions[1][yo],
                        positions[2][zo],
                    )
                )
                weight = (
                    grouped_weights[0][xo]
                    * grouped_weights[1][yo]
                    * grouped_weights[2][zo]
                )
                sampled = sampled + _sample(
                    coefficients, sample_coordinates
                ) * weight[None]
    return sampled


def _native_pull_coordinates(world_coordinates, image, forward, displacement=None):
    """Map common-world positions through a pull affine into native voxels."""
    transform = torch.as_tensor(
        np.linalg.inv(image.affine) @ np.linalg.inv(forward),
        device=world_coordinates.device,
        dtype=world_coordinates.dtype,
    )
    positions = world_coordinates
    if displacement is not None:
        positions = positions + displacement
    coordinates = torch.einsum(
        "ij,jxyz->ixyz", transform[:3, :3], positions
    )
    return coordinates + transform[:3, 3, None, None, None]


def _affine_coordinates(image, common, forward, *, device):
    common_voxels = _grid(common.shape[:3], device=device, dtype=torch.float64)
    common_affine = torch.as_tensor(common.affine, dtype=torch.float64, device=device)
    input_inverse = torch.as_tensor(
        np.linalg.inv(image.affine), dtype=torch.float64, device=device
    )
    pull = torch.as_tensor(np.linalg.inv(forward), dtype=torch.float64, device=device)
    world = torch.einsum("ij,jxyz->ixyz", common_affine[:3, :3], common_voxels)
    world = world + common_affine[:3, 3, None, None, None]
    input_world = torch.einsum("ij,jxyz->ixyz", pull[:3, :3], world)
    input_world = input_world + pull[:3, 3, None, None, None]
    coordinates = torch.einsum("ij,jxyz->ixyz", input_inverse[:3, :3], input_world)
    return (coordinates + input_inverse[:3, 3, None, None, None]).float()


def _tensor_matrix(channels):
    xx, xy, xz, yy, yz, zz = channels.unbind(0)
    return torch.stack(
        (xx, xy, xz, xy, yy, yz, xz, yz, zz), dim=-1
    ).reshape(*xx.shape, 3, 3)


def _tensor_channels(matrix):
    return torch.stack(
        (
            matrix[..., 0, 0], matrix[..., 0, 1], matrix[..., 0, 2],
            matrix[..., 1, 1], matrix[..., 1, 2], matrix[..., 2, 2],
        )
    )


def _polar_rotation(linear, *, device):
    matrix = torch.as_tensor(linear, dtype=torch.float32, device=device)
    u, _, vh = torch.linalg.svd(matrix)
    # MMORF uses (A A.T)^-1/2 A directly.  Preserve a reflection when A has
    # negative determinant; forcing SO(3) would change FSL radiological tensors.
    return u @ vh


def _rotate_tensor(channels, rotation):
    matrices = _tensor_matrix(channels)
    return _tensor_channels(rotation @ matrices @ rotation.T)


def _mm_to_voxel_axes_rotation(affine, *, device):
    """Return VolumeBSpline::get_mm_to_vox_rotation without voxel scaling."""
    mm_to_voxel = np.linalg.inv(np.asarray(affine, dtype=np.float64))[:3, :3]
    return _polar_rotation(mm_to_voxel, device=device)


def _blur(data, fwhm_mm, voxel_sizes):
    if fwhm_mm <= 0:
        return data
    result = data[None].permute(0, 1, 4, 3, 2)
    normaliser = torch.ones_like(result[:, :1])
    sigma_mm = fwhm_mm / 2.355
    for axis, voxel_size in enumerate(voxel_sizes):
        sigma = sigma_mm / voxel_size
        radius = max(1, int(math.ceil(3 * sigma)))
        points = torch.arange(-radius, radius + 1, device=data.device, dtype=data.dtype)
        kernel = torch.exp(-0.5 * (points / sigma).square())
        kernel /= kernel.sum()
        shape = [1, 1, 1, 1, 1]
        dimension = 4 - axis
        shape[dimension] = kernel.numel()
        padding = [0, 0, 0]
        padding[2 - axis] = radius
        weight = kernel.reshape(shape)
        result = F.conv3d(
            result,
            weight.repeat(data.shape[0], 1, 1, 1, 1),
            padding=tuple(padding),
            groups=data.shape[0],
        )
        normaliser = F.conv3d(normaliser, weight, padding=tuple(padding))
    result = result / normaliser.clamp_min(torch.finfo(result.dtype).eps)
    return result[0].permute(0, 3, 2, 1)


def _resize(data, shape):
    return F.interpolate(
        data.permute(0, 3, 2, 1)[None],
        size=(shape[2], shape[1], shape[0]),
        mode="trilinear",
        align_corners=True,
    )[0].permute(0, 3, 2, 1)


def _robust_normalise(data, mask=None, *, return_scale=False):
    """Scale an MMORF scalar volume so its robust mean is 100.

    This is the two-pass rule in
    ``CostFxnSSDWarpFieldSymmetricMaskedExcluded``: find the global weighted
    mean, then average samples larger than 0.17 times that mean.  It is not a
    percentile/window normalisation.
    """
    if mask is None:
        weights = torch.ones_like(data)
    else:
        weights = mask.to(dtype=data.dtype)
    weighting = weights.sum()
    if not bool(weighting > 0):
        raise ValueError("an MMORF scalar modality has an empty mask")
    global_mean = (data * weights).sum() / weighting
    robust = (data * weights) > (0.17 * global_mean)
    robust_weighting = weights[robust].sum()
    if not bool(robust_weighting > 0):
        raise ValueError("an MMORF scalar modality has no robust-mean samples")
    robust_mean = (data[robust] * weights[robust]).sum() / robust_weighting
    scale = 100.0 / robust_mean.clamp_min(torch.finfo(data.dtype).eps)
    return scale if return_scale else data * scale


def _world_extents(shape, affine):
    corners = np.asarray(
        [
            (x, y, z, 1.0)
            for x in (0, int(shape[0]) - 1)
            for y in (0, int(shape[1]) - 1)
            for z in (0, int(shape[2]) - 1)
        ],
        dtype=np.float64,
    )
    world = corners @ np.asarray(affine, dtype=np.float64).T
    return world[:, :3].min(0), world[:, :3].max(0)


def _control_shape(shape, voxel_sizes, resolution_mm, affine=None):
    # WarpFieldBSpline is an axis-aligned world-mm lattice.  It covers the
    # ordered world extents and adds one coefficient on either side plus the
    # fencepost coefficient (MMORF 0.3.2, WarpFieldBSpline.cu lines 57--69).
    if affine is None:
        extent = np.asarray(
            [(size - 1) * voxel for size, voxel in zip(shape, voxel_sizes)]
        )
    else:
        lower, upper = _world_extents(shape, affine)
        extent = upper - lower
    return tuple(
        max(4, int(math.ceil(float(length) / resolution_mm)) + 3)
        for length in extent
    )


def _cubic_bspline_basis(
    positions,
    *,
    voxel_size,
    resolution_mm,
    control_points,
    extent_min=0.0,
):
    """MMORF cubic B-spline basis for one world-space axis.

    Coefficient zero is centred one knot before the lower world extent.  Rows
    index positions and columns index MMORF coefficients.
    """
    coordinate = (
        positions * float(voxel_size) - float(extent_min)
    ) / float(resolution_mm) + 1.0
    distance = (coordinate[:, None] - torch.arange(
        int(control_points), device=positions.device, dtype=positions.dtype
    )[None]).abs()
    near = (2.0 / 3.0) - distance.square() + 0.5 * distance.pow(3)
    far = (2.0 - distance).clamp_min(0).pow(3) / 6.0
    return torch.where(distance < 1.0, near, torch.where(distance < 2.0, far, 0.0))


def _basis_slope(offset, spacing):
    """Derivative with respect to a world coordinate, in inverse mm."""
    distance = offset.abs()
    return torch.where(
        distance < 1.0,
        offset * (1.5 * distance - 2.0),
        -0.5 * offset.sign() * (2.0 - distance).clamp_min(0).square(),
    ) / float(spacing)


def _spline_design(control, axes, spacing, lower):
    designs = []
    for axis, origin, size in zip(axes, lower, control.shape[1:]):
        basis = _cubic_bspline_basis(
            axis, voxel_size=1.0, resolution_mm=spacing,
            control_points=size, extent_min=origin,
        )
        knots = torch.arange(size, device=axis.device, dtype=axis.dtype)
        offset = ((axis - float(origin)) / float(spacing) + 1)[:, None] - knots
        designs.append((basis, _basis_slope(offset, spacing)))
    return designs


def _field_and_jacobian(control, designs):
    """Compute u and I+du/dx, sharing the tensor products along each axis."""
    (x, dx), (y, dy), (z, dz) = designs
    first = torch.einsum("xi,cijk->cxjk", torch.cat((x, dx)), control)
    first, first_x = first.chunk(2, dim=1)
    second = torch.einsum("yj,cxjk->cxyk", torch.cat((y, dy)), first)
    second, second_y = second.chunk(2, dim=2)
    second_x = torch.einsum("yj,cxjk->cxyk", y, first_x)
    value, grad_z = torch.einsum("zk,cxyk->cxyz", torch.cat((z, dz)), second).chunk(2, 3)
    grad_x = torch.einsum("zk,cxyk->cxyz", z, second_x)
    grad_y = torch.einsum("zk,cxyk->cxyz", z, second_y)
    gradient = torch.stack((grad_x, grad_y, grad_z), -1).movedim(0, -2)
    return value, gradient + torch.eye(3, device=control.device, dtype=control.dtype)


def _axis_mapping(linear):
    """Return world axis per voxel axis for a signed-permutation affine."""
    matrix = np.asarray(linear, dtype=np.float64)
    mapping = tuple(int(np.argmax(np.abs(matrix[:, axis]))) for axis in range(3))
    if len(set(mapping)) != 3:
        return None
    kept = np.zeros_like(matrix)
    for voxel_axis, world_axis in enumerate(mapping):
        kept[world_axis, voxel_axis] = matrix[world_axis, voxel_axis]
    tolerance = 1.0e-6 * max(1.0, float(np.abs(matrix).max()))
    return mapping if np.allclose(matrix, kept, atol=tolerance, rtol=0) else None


def _cubic_indices_and_weights(coordinate, control_points):
    integer = torch.floor(coordinate).to(torch.long)
    offsets = torch.arange(-1, 3, device=coordinate.device)
    indices = integer[..., None] + offsets
    distance = (coordinate[..., None] - indices.to(coordinate.dtype)).abs()
    near = (2.0 / 3.0) - distance.square() + 0.5 * distance.pow(3)
    far = (2.0 - distance).clamp_min(0).pow(3) / 6.0
    weights = torch.where(
        distance < 1.0, near, torch.where(distance < 2.0, far, 0.0)
    )
    valid = (indices >= 0) & (indices < int(control_points))
    return indices.clamp(0, int(control_points) - 1), weights * valid


def _expand_control(
    control,
    shape,
    voxel_sizes,
    resolution_mm,
    *,
    positions=None,
    affine=None,
):
    """Evaluate MMORF's axis-aligned world-mm cubic coefficient lattice."""
    if positions is None:
        positions = tuple(
            torch.arange(
                size, device=control.device, dtype=control.dtype
            )
            for size in shape
        )
    if affine is None:
        affine = np.diag((*[float(value) for value in voxel_sizes], 1.0))
    affine = np.asarray(affine, dtype=np.float64)
    lower, _ = _world_extents(shape, affine)
    mapping = _axis_mapping(affine[:3, :3])
    if mapping is not None:
        bases = []
        for voxel_axis, world_axis in enumerate(mapping):
            world_positions = (
                float(affine[world_axis, voxel_axis]) * positions[voxel_axis]
                + float(affine[world_axis, 3])
            )
            bases.append(
                _cubic_bspline_basis(
                    world_positions,
                    voxel_size=1.0,
                    resolution_mm=resolution_mm,
                    control_points=control.shape[1 + world_axis],
                    extent_min=lower[world_axis],
                )
            )
        # Coefficient spatial axes are world x/y/z.  Reorder them into voxel
        # x/y/z before applying the three separable design matrices.
        reordered = control.permute(0, *(1 + axis for axis in mapping))
        bx, by, bz = bases
        field = torch.einsum("xi,cijk->cxjk", bx, reordered)
        field = torch.einsum("yj,cxjk->cxyk", by, field)
        return torch.einsum("zk,cxyk->cxyz", bz, field)

    # Oblique warp spaces are uncommon for MMORF templates but are valid.
    # Evaluate their non-separable world lattice directly using the 4^3 local
    # support, without materialising a dense design matrix.
    voxels = torch.stack(torch.meshgrid(*positions, indexing="ij"))
    linear = torch.as_tensor(
        affine[:3, :3], device=control.device, dtype=control.dtype
    )
    translation = torch.as_tensor(
        affine[:3, 3], device=control.device, dtype=control.dtype
    )
    world = torch.einsum("ij,jxyz->ixyz", linear, voxels)
    world = world + translation[:, None, None, None]
    lower_tensor = torch.as_tensor(
        lower, device=control.device, dtype=control.dtype
    )
    coordinate = (
        (world - lower_tensor[:, None, None, None]) / float(resolution_mm)
        + 1.0
    )
    indices_weights = [
        _cubic_indices_and_weights(coordinate[axis], control.shape[1 + axis])
        for axis in range(3)
    ]
    (ix, wx), (iy, wy), (iz, wz) = indices_weights
    field = control.new_zeros((3, *voxels.shape[1:]))
    for x_offset in range(4):
        for y_offset in range(4):
            for z_offset in range(4):
                values = control[
                    :,
                    ix[..., x_offset],
                    iy[..., y_offset],
                    iz[..., z_offset],
                ]
                weight = (
                    wx[..., x_offset]
                    * wy[..., y_offset]
                    * wz[..., z_offset]
                )
                field = field + values * weight[None]
    return field


def _output_field_and_det(control, shape, affine, spacing):
    """Evaluate displacement and analytic determinant on the reference grid."""
    affine = np.asarray(affine, dtype=np.float64)
    lower, _ = _world_extents(shape, affine)
    mapping = _axis_mapping(affine[:3, :3])
    opts = dict(device=control.device, dtype=control.dtype)
    if mapping is not None:
        axes = [None] * 3
        for i, j in enumerate(mapping):
            axes[j] = torch.arange(shape[i], **opts) * float(affine[j, i]) + float(affine[j, 3])
        field, jac = _field_and_jacobian(control, _spline_design(control, axes, spacing, lower))
        return field.permute(0, *(1 + j for j in mapping)), _det3(jac).permute(*mapping)

    # Oblique grids cannot be factored into three independent world axes.
    # Limit temporary storage to a slab, evaluating the four z neighbours together.
    matrix = torch.as_tensor(affine[:3, :3], **opts)
    origin = torch.as_tensor(affine[:3, 3] - lower, **opts)
    slab = max(1, 524288 // (shape[1] * shape[2]))
    field = control.new_empty((3, *shape))
    det = control.new_empty(shape)
    axes = [torch.arange(n, **opts) for n in shape]
    for start in range(0, shape[0], slab):
        region = slice(start, start + slab)
        voxels = torch.stack(torch.meshgrid(axes[0][region], *axes[1:], indexing="ij"))
        coords = ((matrix @ voxels.flatten(1)) + origin[:, None]) / float(spacing) + 1.0
        support = []
        for coord, n in zip(coords, control.shape[1:]):
            index, weight = _cubic_indices_and_weights(coord, n)
            offsets = coord[:, None] - index
            slope = _basis_slope(offsets, spacing) * (weight != 0)
            support.append((index, weight, slope))
        (ix, wx, sx), (iy, wy, sy), (iz, wz, sz) = support
        result = control.new_zeros((4, 3, coords.shape[1]))
        for i in range(4):
            for j in range(4):
                values = control[:, ix[:, i, None], iy[:, j, None], iz]
                along_z = (values * wz).sum(-1)
                weight = wx[:, i] * wy[:, j]
                result[0].addcmul_(along_z, weight)
                result[1].addcmul_(along_z, sx[:, i] * wy[:, j])
                result[2].addcmul_(along_z, wx[:, i] * sy[:, j])
                result[3].addcmul_((values * sz).sum(-1), weight)
        field[:, region] = result[0].reshape_as(voxels)
        gradient = result[1:].permute(2, 1, 0)
        det[region] = _det3(gradient + torch.eye(3, **opts)).reshape(voxels.shape[1:])
    return field, det


def _refinement_mask(factor, *, device, dtype):
    """Return the cardinal cubic refinement mask for an integer scale."""
    factor = int(factor)
    if factor < 2:
        raise ValueError("the B-spline refinement factor must be at least two")
    kernel = torch.ones(factor, device=device, dtype=dtype)
    result = kernel
    for _ in range(3):
        result = F.conv1d(
            result[None, None],
            kernel.flip(0)[None, None],
            padding=factor - 1,
        )[0, 0]
    return result / float(factor**3)


def _refine_control(control, old_resolution_mm, new_resolution_mm, new_shape):
    """Exactly refine a cardinal cubic lattice for MMORF's integer scaling."""
    ratio = float(old_resolution_mm) / float(new_resolution_mm)
    factor = int(round(ratio))
    if factor < 1 or not math.isclose(ratio, factor, rel_tol=0, abs_tol=1e-6):
        raise ValueError("MMORF warp resolutions must differ by an integer factor")
    if factor == 1:
        if tuple(control.shape[1:]) != tuple(new_shape):
            raise ValueError("unchanged MMORF resolution changed the control shape")
        return control
    mask = _refinement_mask(factor, device=control.device, dtype=control.dtype)
    radius = 2 * (factor - 1)
    transforms = []
    for old_points, new_points in zip(control.shape[1:], new_shape):
        old_index = torch.arange(old_points, device=control.device)
        new_index = torch.arange(new_points, device=control.device)
        # Both cropped lattices put coefficient 1 at reference position zero.
        centre = factor * old_index - (factor - 1)
        mask_index = new_index[:, None] - centre[None] + radius
        valid = (mask_index >= 0) & (mask_index < mask.numel())
        transform = control.new_zeros((new_points, old_points))
        transform[valid] = mask[mask_index[valid]]
        transforms.append(transform)
    rx, ry, rz = transforms
    refined = torch.einsum("xi,cijk->cxjk", rx, control)
    refined = torch.einsum("yj,cxjk->cxyk", ry, refined)
    return torch.einsum("zk,cxyk->cxyz", rz, refined)


def _sampling_frequency(knot_spacing_mm, smoothing_mm, max_resolution_mm):
    """Match RegistrationCoordinatorMultimodal's modality sampling rule."""
    if smoothing_mm > 0:
        frequency = int(math.floor(2.0 * knot_spacing_mm / smoothing_mm))
    else:
        frequency = 0
    frequency = min(max(frequency, 1), 4)
    if float(frequency) > knot_spacing_mm / max_resolution_mm:
        frequency = int(math.ceil(knot_spacing_mm / max_resolution_mm))
    return max(frequency, 1)


def _robust_world_axes(
    control_shape,
    extent_min,
    knot_spacing_mm,
    sampling_frequency,
    *,
    device,
    dtype,
):
    """Return WarpFieldBSpline::get_robust_sample_positions as 1-D axes."""
    step = float(knot_spacing_mm) / int(sampling_frequency)
    return tuple(
        float(lower)
        + step
        * torch.arange(
            (int(controls) - 3) * int(sampling_frequency) + 1,
            device=device,
            dtype=dtype,
        )
        for controls, lower in zip(control_shape, extent_min)
    )


def _expand_control_world(control, world_axes, knot_spacing_mm, extent_min):
    """Evaluate MMORF coefficients on ordered world x/y/z sample axes."""
    bases = tuple(
        _cubic_bspline_basis(
            axis,
            voxel_size=1.0,
            resolution_mm=knot_spacing_mm,
            control_points=control.shape[spatial_axis + 1],
            extent_min=extent_min[spatial_axis],
        )
        for spatial_axis, axis in enumerate(world_axes)
    )
    bx, by, bz = bases
    field = torch.einsum("xi,cijk->cxjk", bx, control)
    field = torch.einsum("yj,cxjk->cxyk", by, field)
    return torch.einsum("zk,cxyk->cxyz", bz, field)


def _bending_regularisation(
    control,
    knot_spacing_mm,
    sampling_frequency,
    operator=None,
):
    """MMORF Bkk energy and normalization on the full cubic support."""
    frequency = int(sampling_frequency)
    sample_shape = tuple(
        (int(controls) - 3) * frequency + 1 for controls in control.shape[1:]
    )
    if operator is None:
        operator = BendingOperator(
            sample_shape,
            (frequency,) * 3,
            (float(knot_spacing_mm) / frequency,) * 3,
            device=control.device,
            dtype=control.dtype,
        )
    norm = 1.0 / float(
        np.prod([int(value) * frequency for value in control.shape[1:]])
    )
    return norm * operator.energy(control), operator


def _jacobian(field, spacing=(1.0, 1.0, 1.0)):
    # Components and derivative axes must use the same coordinate system.
    derivatives = []
    for component in range(3):
        rows = []
        value = field[component]
        for axis in range(3):
            if value.shape[axis] == 1:
                rows.append(torch.zeros_like(value))
                continue
            left = torch.roll(value, 1, axis)
            right = torch.roll(value, -1, axis)
            derivative = 0.5 * (right - left)
            start = [slice(None)] * 3
            end = [slice(None)] * 3
            start[axis] = 0
            end[axis] = -1
            derivative[tuple(start)] = torch.diff(value, dim=axis)[tuple(start)]
            derivative[tuple(end)] = torch.diff(value, dim=axis)[tuple(end)]
            rows.append(derivative / float(spacing[axis]))
        derivatives.append(torch.stack(rows, dim=-1))
    matrix = torch.stack(derivatives, dim=-2)
    identity = torch.eye(3, dtype=field.dtype, device=field.device)
    return matrix + identity


def _world_jacobian_from_voxel_field(field_world, voxel_to_world):
    """Return I + du_world/dworld for samples laid out in voxel order."""
    identity = torch.eye(3, device=field_world.device, dtype=field_world.dtype)
    derivative_voxel = _jacobian(field_world) - identity
    inverse_linear = torch.as_tensor(
        np.linalg.inv(np.asarray(voxel_to_world, dtype=np.float64)[:3, :3]),
        device=field_world.device,
        dtype=field_world.dtype,
    )
    return identity + torch.einsum(
        "...ij,jk->...ik", derivative_voxel, inverse_linear
    )


def _cofactors(matrix):
    """Rows of the 3x3 cofactor matrix and the scalar triple product."""
    a, b, c = matrix.unbind(-2)
    bc = torch.linalg.cross(b, c)
    rows = torch.stack((bc, torch.linalg.cross(c, a), torch.linalg.cross(a, b)), -2)
    return rows, (a * bc).sum(-1)


def _det3(matrix):
    a, b, c = matrix.unbind(-2)
    return (a * torch.linalg.cross(b, c)).sum(-1)


def _finite_strain_rotation(jacobian, world_linear=None, iterations=5, *, use_cofactors=False):
    """Return MMORF's local finite-strain factor (JJ.T)^-1/2 J.

    A Newton polar iteration is used instead of differentiating an SVD.  It is
    stable at the identity deformation, where SVD gradients are undefined, and
    converges quadratically for the diffeomorphic fields accepted by MMORF.
    """
    matrix = jacobian
    if world_linear is not None:
        linear = torch.as_tensor(
            world_linear, device=matrix.device, dtype=matrix.dtype
        )
        inverse = torch.linalg.inv(linear)
        matrix = torch.einsum("ij,...jk,kl->...il", linear, matrix, inverse)
    scale = (
        torch.linalg.matrix_norm(matrix, ord="fro", dim=(-2, -1))
        / math.sqrt(3.0)
    ).clamp_min(torch.finfo(matrix.dtype).eps)
    rotation = matrix / scale[..., None, None]
    for _ in range(int(iterations)):
        if use_cofactors:
            cofactor, det = _cofactors(rotation)
            inverse_transpose = cofactor / det[..., None, None]
        else:
            inverse_transpose = torch.linalg.inv(rotation).transpose(-2, -1)
        rotation = 0.5 * (rotation + inverse_transpose)
    return rotation


def _rotate_tensor_field(channels, rotation):
    matrices = _tensor_matrix(channels)
    rotated = torch.matmul(rotation, matrices)
    rotated = torch.matmul(rotated, rotation.transpose(-2, -1))
    return _tensor_channels(rotated)


def _symmetric_weight(jacobian, *, use_cofactors=False):
    """Return MMORF's fixed symmetric volume quadrature weight."""
    determinant = _det3(jacobian) if use_cofactors else torch.linalg.det(jacobian)
    return (0.5 * (1.0 + determinant)).detach()


def _spred_regularisation(jacobian, control_shape, sampling_frequency, *, use_cofactors=False):
    """Return the analytic SPRED cost approximation used by MMORF 0.3.2.

    The CUDA kernel evaluates 0.25*(det(J)+1) times the sum of the squared
    Frobenius norms of J and inverse(J), minus six.  The coordinator scales its
    sum by 1000/prod(control_shape*sampling_frequency).
    """
    if use_cofactors:
        cofactor, determinant = _cofactors(jacobian)
        # ||J - J^-T||^2 = ||J||^2 + ||J^-1||^2 - 6. This avoids subtracting
        # two nearly equal float32 numbers for small deformations.
        delta = jacobian - cofactor / determinant[..., None, None]
        per_sample = 0.25 * (determinant + 1.0) * delta.square().sum((-2, -1))
    else:
        determinant = torch.linalg.det(jacobian)
        inverse = torch.linalg.inv(jacobian)
        per_sample = 0.25 * (determinant + 1.0) * (
            jacobian.square().sum(dim=(-2, -1))
            + inverse.square().sum(dim=(-2, -1))
            - 6.0
        )
    norm = 1000.0 / float(
        np.prod([int(value) * int(sampling_frequency) for value in control_shape])
    )
    return norm * per_sample.clamp_min(1.0e-20).sum(), determinant


def _make_warp(field, reference):
    data = field.permute(1, 2, 3, 0).detach().cpu().numpy().astype(np.float32)
    header = reference.header.copy()
    header.set_data_dtype(np.float32)
    return nib.Nifti1Image(data, reference.affine, header)


def _validate_warp(warp, reference):
    warp_image, field = _load_image(warp, "warp", frames=3)
    if field.shape[:3] != reference.shape[:3] or not np.allclose(
        warp_image.affine, reference.affine, atol=1e-5, rtol=0
    ):
        raise ValueError("MMORF warp and reference must use the same grid")
    return warp_image, field


@dataclass(frozen=True)
class MMORFWarpPlan:
    """Reusable MMORF pull geometry with one independent call per image."""

    device: torch.device
    input_geometry: SamplingGeometry
    reference_geometry: SamplingGeometry
    interpolation: str
    _reference: object
    _coordinates: torch.Tensor
    _grid: torch.Tensor | None

    def apply(self, image, *, reference=None):
        source = nib.load(os.fspath(image)) if isinstance(image, (str, os.PathLike)) else image
        common = self._reference if reference is None else (
            nib.load(os.fspath(reference)) if isinstance(reference, (str, os.PathLike)) else reference
        )
        if not isinstance(source, (nib.Nifti1Image, nib.Nifti2Image)) or not isinstance(
            common, (nib.Nifti1Image, nib.Nifti2Image)
        ):
            raise TypeError("image and reference must be NIfTI paths or images")
        self.input_geometry.require(source, "image")
        self.reference_geometry.require(common, "reference")
        data = np.asarray(source.dataobj, dtype=np.float32)
        tensor = torch.as_tensor(
            np.moveaxis(data, -1, 0) if data.ndim == 4 else data,
            dtype=torch.float32, device=self.device,
        )
        if self.interpolation == "cubic":
            sampled = _sample_cubic(_cubic_spline_coefficients(tensor), self._coordinates)
        else:
            if tensor.ndim == 3:
                tensor = tensor[None]
            mode = "nearest" if self.interpolation in ("nearest", "nn") else "bilinear"
            sampled = F.grid_sample(
                tensor.permute(0, 3, 2, 1)[None], self._grid,
                mode=mode, padding_mode="zeros", align_corners=True,
            )[0].permute(0, 3, 2, 1)
        output = sampled.detach().cpu().numpy()
        output = np.moveaxis(output, 0, -1) if data.ndim == 4 else output[0]
        return image_like(output.astype(np.float32), common)


def prepare_mmorf_warp(
    image, reference, warp, *, affine=None, device=None, interpolation="linear",
):
    """Capture MMORF warp/affine once for images sharing exact geometry.

    The reference-axis mm field is converted in float64 with the original
    operation order. A changed transform or image grid needs another plan.
    """
    source = nib.load(os.fspath(image)) if isinstance(image, (str, os.PathLike)) else image
    common = nib.load(os.fspath(reference)) if isinstance(reference, (str, os.PathLike)) else reference
    if not isinstance(source, (nib.Nifti1Image, nib.Nifti2Image)) or not isinstance(
        common, (nib.Nifti1Image, nib.Nifti2Image)
    ):
        raise TypeError("image and reference must be NIfTI paths or images")
    _, field = _validate_warp(warp, common)
    selected_device = configure_device(device)
    forward = _world_forward(affine, source, common)
    base = _affine_coordinates(source, common, forward, device=selected_device)
    reference_axes = _mm_to_voxel_axes_rotation(
        common.affine, device=selected_device
    ).to(torch.float64)
    pull_linear = torch.as_tensor(
        np.linalg.inv(source.affine)[:3, :3] @ np.linalg.inv(forward)[:3, :3],
        dtype=torch.float64,
        device=selected_device,
    )
    field_t = torch.as_tensor(np.moveaxis(field, -1, 0), device=selected_device)
    world_displacement = torch.einsum(
        "ij,jxyz->ixyz", reference_axes.T, field_t.to(torch.float64)
    )
    input_displacement = torch.einsum("ij,jxyz->ixyz", pull_linear, world_displacement)
    coordinates = base + input_displacement.float()
    grid = (
        None if interpolation == "cubic"
        else _normalised_grid(coordinates, source.shape[:3]).to(torch.float32)
    )
    return MMORFWarpPlan(
        device=selected_device,
        input_geometry=SamplingGeometry.capture(source),
        reference_geometry=SamplingGeometry.capture(common, output_header=True),
        interpolation=interpolation,
        _reference=common,
        _coordinates=coordinates,
        _grid=grid,
    )


def apply_mmorf_warp(
    image, reference, warp, *, affine=None, device=None, interpolation="linear",
):
    """Apply an MMORF reference-axis millimetre pull field."""
    return prepare_mmorf_warp(
        image, reference, warp, affine=affine, device=device,
        interpolation=interpolation,
    ).apply(image)


def _restore_matmul_precision(method):
    """SCG resolves a small gradient difference. Scope FP32 to this solve."""
    @wraps(method)
    def run(self, *args, **kwargs):
        if self.config.optimizer != "scg" or self.device.type != "cuda":
            return method(self, *args, **kwargs)
        previous = torch.backends.cuda.matmul.allow_tf32
        try:
            return method(self, *args, **kwargs)
        finally:
            torch.backends.cuda.matmul.allow_tf32 = previous
    return run


class TorchMMORF:
    """Register ordered scalar pairs and one FSL tensor pair with a shared warp."""

    def __init__(self, device=None, *, config=None):
        self.device = configure_device(device)
        self.config = MMORFConfig() if config is None else config

    @_restore_matmul_precision
    def __call__(
        self,
        moving_scalar,
        reference_scalar,
        moving_tensor,
        reference_tensor,
        *,
        moving_scalar_affine=None,
        reference_scalar_affine=None,
        moving_tensor_affine=None,
        reference_tensor_affine=None,
        scalar_weights=None,
        auto_linear=True,
    ):
        moving_inputs = _items(moving_scalar)
        reference_inputs = _items(reference_scalar)
        if not moving_inputs or len(moving_inputs) != len(reference_inputs):
            raise ValueError("moving_scalar and reference_scalar need equally many pairs")
        scalar_pairs = [
            (
                _load_image(moving, f"moving_scalar[{index}]"),
                _load_image(reference, f"reference_scalar[{index}]"),
            )
            for index, (moving, reference) in enumerate(
                zip(moving_inputs, reference_inputs), 1
            )
        ]
        ref_s = scalar_pairs[0][1][0]
        pair_count = len(scalar_pairs)
        moving_affines = _pair_affines(
            moving_scalar_affine, pair_count, "moving_scalar_affine"
        )
        reference_affines = _pair_affines(
            reference_scalar_affine, pair_count, "reference_scalar_affine"
        )
        if reference_affines[0] is not None and not np.allclose(
            _load_matrix(reference_affines[0]), np.eye(4), atol=1e-8
        ):
            raise ValueError("the first reference scalar defines warp space; its affine must be identity")
        if scalar_weights is None:
            scalar_weights = [1.0 / pair_count] * pair_count
        elif len(scalar_weights) != pair_count or any(
            not np.isfinite(weight) or weight < 0 for weight in scalar_weights
        ):
            raise ValueError("scalar_weights needs one non-negative finite weight per pair")
        scalar_weights = tuple(float(weight) for weight in scalar_weights)
        mov_t, mov_t_data = _load_image(moving_tensor, "moving_tensor", frames=6)
        ref_t, ref_t_data = _load_image(reference_tensor, "reference_tensor", frames=6)
        if self.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(self.device)
        linear_started = time.perf_counter()
        linear_methods = []
        for index, ((mov_s, mov_data), (ref_pair, ref_data)) in enumerate(scalar_pairs):
            if index == 0:
                reference_affines[index] = np.eye(4)
                reference_method = "warp_space"
            elif reference_affines[index] is not None:
                reference_method = "provided"
            elif _same_grid(ref_pair, ref_s):
                reference_affines[index] = np.eye(4)
                reference_method = "same_grid"
            elif auto_linear:
                reference_affines[index] = _auto_affine(
                    ref_pair, ref_s, device=self.device, dof=6, cost="normmi"
                )
                reference_method = "pytorchflirt_6_normmi"
            else:
                reference_method = "identity"
            if moving_affines[index] is not None:
                moving_method = "provided"
            elif _same_image(mov_s, mov_data, ref_pair, ref_data):
                moving_affines[index] = reference_affines[index]
                moving_method = "same_image"
            elif auto_linear:
                pair_matrix = _auto_affine(
                    mov_s, ref_pair, device=self.device, dof=12, cost="corratio"
                )
                moving_affines[index] = _compose_affine(
                    mov_s, ref_pair, ref_s, pair_matrix, reference_affines[index]
                )
                moving_method = "pytorchflirt_12_corratio"
            else:
                moving_method = "identity"
            linear_methods.append((moving_method, reference_method))
        tensor_methods = ["provided" if moving_tensor_affine is not None else "identity",
                          "provided" if reference_tensor_affine is not None else "identity"]
        if reference_tensor_affine is None and _same_grid(ref_t, ref_s):
            tensor_methods[1] = "same_grid"
        elif reference_tensor_affine is None and auto_linear:
            reference_tensor_affine = _auto_affine(
                _tensor_fa_image(ref_t, ref_t_data), ref_s,
                device=self.device, dof=6, cost="normmi"
            )
            tensor_methods[1] = "pytorchflirt_fa_6_normmi"
        if moving_tensor_affine is None and _same_image(mov_t, mov_t_data, ref_t, ref_t_data):
            moving_tensor_affine = reference_tensor_affine
            tensor_methods[0] = "same_image"
        elif moving_tensor_affine is None and auto_linear:
            moving_tensor_affine = _auto_affine(
                _tensor_fa_image(mov_t, mov_t_data), ref_s,
                device=self.device, dof=6, cost="normmi"
            )
            tensor_methods[0] = "pytorchflirt_fa_6_normmi"
        linear_elapsed = time.perf_counter() - linear_started
        linear_peak_cuda = (
            int(torch.cuda.max_memory_allocated(self.device))
            if self.device.type == "cuda" else None
        )
        forwards = {
            "moving_tensor": _world_forward(moving_tensor_affine, mov_t, ref_s),
            "reference_tensor": _world_forward(reference_tensor_affine, ref_t, ref_s),
        }
        scalar_forwards = [
            (
                _world_forward(moving_affines[index], moving[0], ref_s),
                _world_forward(reference_affines[index], reference[0], ref_s),
            )
            for index, (moving, reference) in enumerate(scalar_pairs)
        ]
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
            torch.cuda.reset_peak_memory_stats(self.device)
        started = time.perf_counter()
        scalar_tensors = [
            (
                torch.as_tensor(moving[1], device=self.device, dtype=torch.float32)[None],
                torch.as_tensor(reference[1], device=self.device, dtype=torch.float32)[None],
            )
            for moving, reference in scalar_pairs
        ]
        ref_tensor = torch.as_tensor(
            np.moveaxis(ref_t_data, -1, 0),
            device=self.device,
            dtype=torch.float32,
        )
        mov_tensor = torch.as_tensor(
            np.moveaxis(mov_t_data, -1, 0),
            device=self.device,
            dtype=torch.float32,
        )
        ref_rotation = (
            _polar_rotation(forwards["reference_tensor"][:3, :3], device=self.device)
            @ _polar_rotation(ref_t.affine[:3, :3], device=self.device)
        )
        mov_rotation = (
            _polar_rotation(forwards["moving_tensor"][:3, :3], device=self.device)
            @ _polar_rotation(mov_t.affine[:3, :3], device=self.device)
        )
        # VolumeTensor converts FSL diffusivity units to order-one values.
        ref_tensor = 1.0e6 * _rotate_tensor(ref_tensor, ref_rotation)
        mov_tensor = 1.0e6 * _rotate_tensor(mov_tensor, mov_rotation)
        voxel_sizes = tuple(float(value) for value in ref_s.header.get_zooms()[:3])
        world_to_reference_axes = _mm_to_voxel_axes_rotation(
            ref_s.affine, device=self.device
        )
        scg = self.config.optimizer == "scg"
        if scg and self.device.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = False

        def prefilter(data):
            return _cubic_spline_coefficients(data, use_cuda_filter=scg)

        control = None
        previous_resolution = None
        levels = []
        cfg = self.config
        extent_min, _ = _world_extents(ref_s.shape[:3], ref_s.affine)
        scalar_resolutions = tuple(min(
            abs(float(value))
            for (image, _) in (moving, reference)
            for value in image.header.get_zooms()[:3]
        ) for moving, reference in scalar_pairs)
        tensor_resolution = min(
            *(abs(float(value)) for value in ref_t.header.get_zooms()[:3]),
            *(abs(float(value)) for value in mov_t.header.get_zooms()[:3]),
        )
        maximum_resolution = min(*scalar_resolutions, tensor_resolution)
        for level, (resolution, smoothing, penalty, steps) in enumerate(
            zip(
                cfg.warp_resolution_mm,
                cfg.smoothing_mm,
                cfg.regularization,
                cfg.iterations,
            ),
            1,
        ):
            control_shape = _control_shape(
                ref_s.shape[:3], voxel_sizes, resolution, affine=ref_s.affine
            )
            if control is None:
                control = torch.zeros((3, *control_shape), device=self.device)
            elif tuple(control.shape[1:]) != control_shape:
                control = _refine_control(
                    control.detach(),
                    previous_resolution,
                    resolution,
                    control_shape,
                )
            control = control.detach().contiguous().requires_grad_(True)
            scalar_frequencies = tuple(
                _sampling_frequency(resolution, smoothing, pair_resolution)
                for pair_resolution in scalar_resolutions
            )
            tensor_frequency = _sampling_frequency(
                resolution, smoothing, tensor_resolution
            )
            regulariser_frequency = min(
                max(int(math.floor(resolution / maximum_resolution)), 1), 4
            )
            scalar_grids = {}
            for frequency in set(scalar_frequencies):
                axes = _robust_world_axes(
                    control_shape, extent_min, resolution, frequency,
                    device=self.device, dtype=control.dtype,
                )
                scalar_grids[frequency] = (
                    axes, torch.stack(torch.meshgrid(*axes, indexing="ij"))
                )
            tensor_axes = _robust_world_axes(
                control_shape,
                extent_min,
                resolution,
                tensor_frequency,
                device=self.device,
                dtype=control.dtype,
            )
            regulariser_axes = _robust_world_axes(
                control_shape,
                extent_min,
                resolution,
                regulariser_frequency,
                device=self.device,
                dtype=control.dtype,
            )
            tensor_world = torch.stack(torch.meshgrid(*tensor_axes, indexing="ij"))
            scalar_levels = []
            for index, ((moving, reference), (moving_data, reference_data)) in enumerate(
                zip(scalar_pairs, scalar_tensors)
            ):
                mov_image, ref_image = moving[0], reference[0]
                frequency = scalar_frequencies[index]
                scalar_world = scalar_grids[frequency][1]
                mov_coefficients = prefilter(
                    _blur(moving_data, smoothing, mov_image.header.get_zooms()[:3])
                )
                ref_coefficients = prefilter(
                    _blur(reference_data, smoothing, ref_image.header.get_zooms()[:3])
                )
                moving_forward, reference_forward = scalar_forwards[index]
                ref_level = _sample_cubic(
                    ref_coefficients,
                    _native_pull_coordinates(scalar_world, ref_image, reference_forward),
                )[0]
                mov_level = _sample_cubic(
                    mov_coefficients,
                    _native_pull_coordinates(scalar_world, mov_image, moving_forward),
                )[0]
                scalar_levels.append((
                    mov_image,
                    mov_coefficients * _robust_normalise(mov_level, return_scale=True),
                    ref_level * _robust_normalise(ref_level, return_scale=True),
                    moving_forward,
                    scalar_weights[index],
                    frequency,
                ))
            ref_t_smooth = _blur(
                ref_tensor, smoothing, ref_t.header.get_zooms()[:3]
            )
            mov_t_smooth = _blur(
                mov_tensor, smoothing, mov_t.header.get_zooms()[:3]
            )
            ref_t_coefficients = prefilter(ref_t_smooth)
            mov_t_coefficients = prefilter(mov_t_smooth)
            ref_t_level = _sample_cubic(
                ref_t_coefficients,
                _native_pull_coordinates(
                    tensor_world, ref_t, forwards["reference_tensor"]
                ),
            )
            bending_operator = None
            scalar_cost_scales = None
            scalar_raw_costs = []

            designs = {}

            def evaluate_terms():
                nonlocal bending_operator
                scalar_raw_costs.clear()
                scalar_cost = control.new_zeros(())
                scalar_fields = {}
                samples = {}

                def sample(axes, frequency):
                    # Only constant bases survive an optimizer step. Never reuse
                    # a displacement or autograd graph for a new control vector.
                    if not scg:
                        field = _expand_control_world(control, axes, resolution, extent_min)
                        return field, _jacobian(field, (resolution / frequency,) * 3)
                    if frequency not in designs:
                        designs[frequency] = _spline_design(control, axes, resolution, extent_min)
                    if frequency not in samples:
                        samples[frequency] = _field_and_jacobian(control, designs[frequency])
                    return samples[frequency]

                for mov_image, mov_coefficients, ref_norm, moving_forward, pair_weight, frequency in scalar_levels:
                    if frequency not in scalar_fields:
                        axes, scalar_world = scalar_grids[frequency]
                        scalar_field_world, scalar_jacobian = sample(axes, frequency)
                        # MMORF treats this quadrature weight as fixed in data derivatives.
                        scalar_fields[frequency] = (
                            scalar_world, scalar_field_world,
                            _symmetric_weight(scalar_jacobian, use_cofactors=scg),
                        )
                    scalar_world, scalar_field_world, scalar_weight = scalar_fields[frequency]
                    warped_scalar = _sample_cubic(
                        mov_coefficients,
                        _native_pull_coordinates(
                            scalar_world, mov_image, moving_forward, scalar_field_world
                        ),
                    )[0]
                    raw_cost = (
                        scalar_weight * (warped_scalar - ref_norm).square()
                    ).mean()
                    scalar_raw_costs.append(raw_cost)
                    scale = 1.0 if scalar_cost_scales is None else scalar_cost_scales[len(scalar_raw_costs) - 1]
                    scalar_cost = scalar_cost + pair_weight * scale * raw_cost

                tensor_field_world, tensor_jacobian = sample(tensor_axes, tensor_frequency)
                warped_tensor = _sample_cubic(
                    mov_t_coefficients,
                    _native_pull_coordinates(
                        tensor_world,
                        mov_t,
                        forwards["moving_tensor"],
                        tensor_field_world,
                    ),
                )
                tensor_weight = _symmetric_weight(tensor_jacobian, use_cofactors=scg)
                rotation = _finite_strain_rotation(tensor_jacobian, use_cofactors=scg)
                rotated_reference_tensor = _rotate_tensor_field(
                    ref_t_level, rotation
                )
                tensor_error = (
                    _tensor_matrix(warped_tensor)
                    - _tensor_matrix(rotated_reference_tensor)
                )
                tensor_cost = (
                    tensor_weight
                    * tensor_error.square().sum(dim=(-2, -1))
                ).mean()

                _, regulariser_jacobian = sample(regulariser_axes, regulariser_frequency)
                if level == 1:
                    determinant = _det3(regulariser_jacobian) if scg else torch.linalg.det(regulariser_jacobian)
                    regulariser, bending_operator = _bending_regularisation(
                        control,
                        resolution,
                        regulariser_frequency,
                        bending_operator,
                    )
                    regulariser_name = "bending_bkk"
                else:
                    regulariser, determinant = _spred_regularisation(
                        regulariser_jacobian,
                        control_shape,
                        regulariser_frequency,
                        use_cofactors=scg,
                    )
                    # The official Levenberg loop rejects a non-diffeomorphic
                    # candidate and increases damping.  The barrier supplies a
                    # finite line-search objective when that mechanism is absent.
                    regulariser = regulariser + (
                        (1.0e-3 - determinant).clamp_min(0).square().sum()
                        * 1.0e6
                    )
                    regulariser_name = "spred"
                return (
                    scalar_cost,
                    tensor_cost,
                    regulariser,
                    determinant,
                    regulariser_name,
                )

            with torch.no_grad():
                _, initial_tensor, _, _, _ = evaluate_terms()
                scalar_cost_scales = tuple(
                    cost.new_zeros(()) if float(cost) <= 1.0e-8 else 50.0 / cost
                    for cost in scalar_raw_costs
                )
                tensor_cost_scale = (
                    initial_tensor.new_zeros(())
                    if float(initial_tensor) <= 1.0e-8
                    else 50.0 / initial_tensor
                )
            closure_evaluations = 0

            def closure():
                nonlocal closure_evaluations
                optimiser.zero_grad(set_to_none=True)
                scalar_cost, tensor_cost, regulariser, _, _ = evaluate_terms()
                loss = (
                    cfg.scalar_weight * scalar_cost
                    + cfg.tensor_weight * tensor_cost_scale * tensor_cost
                    + penalty * regulariser
                )
                loss.backward()
                closure_evaluations += 1
                return loss

            def scg_step(rate):
                # Møller SCG. The reference CPU schedule re-estimates the
                # modality scales at accepted minima, keeping their weights
                # fixed for each trial and for the curvature measurement.
                nonlocal scalar_cost_scales, tensor_cost_scale, closure_evaluations

                def evaluate_at(x, update=False, limit=None):
                    nonlocal scalar_cost_scales, tensor_cost_scale, closure_evaluations
                    with torch.no_grad():
                        control.copy_(x)
                    scalar, tensor, regulariser, det, _ = evaluate_terms()
                    closure_evaluations += 1
                    cost = (cfg.scalar_weight * scalar
                            + cfg.tensor_weight * tensor_cost_scale * tensor
                            + penalty * regulariser)
                    value = cost.detach()
                    if limit is not None and not (value <= limit and det.min() > 0):
                        return value
                    if update:
                        scales = torch.stack([*scalar_raw_costs, tensor]).detach()
                        scales = torch.where(scales > 1e-8, 50 / scales, 0.0)
                        scalar_cost_scales = tuple(scales[:-1])
                        tensor_cost_scale = scales[-1]
                        weighted = sum(c * w * scale for c, w, scale in zip(
                            scalar_raw_costs, scalar_weights, scalar_cost_scales
                        ))
                        cost = (cfg.scalar_weight * weighted
                                + cfg.tensor_weight * tensor_cost_scale * tensor
                                + penalty * regulariser)
                    (gradient,) = torch.autograd.grad(cost, control)
                    return value, cost.detach(), -gradient

                x = control.detach().clone()
                _, current, descent = evaluate_at(x)
                direction = descent
                damping = 1.0e-6
                curvature = None
                for _ in range(steps):
                    if not (descent.abs().max() > 1.0e-6):
                        break
                    size = direction.square().sum()
                    dot = (direction * descent).sum()
                    if not (torch.isfinite(dot) & (dot.abs() > 1e-18) & (size > 0)):
                        break
                    if curvature is None:
                        # Normalise the probe by the direction norm. A 1e-4
                        # global perturbation can vanish on float32 voxel grids.
                        step = 1.0e-2 / size.sqrt()
                        residual = evaluate_at(x + step * direction)[2]
                        curvature = ((descent - residual) * direction).sum() / step
                    q = curvature + damping * size
                    if q <= 0:
                        damping = -2 * curvature / size
                        q = -curvature
                    if not (torch.isfinite(q) & (q > 0)):
                        break
                    trial = x + rate * (dot / q) * direction
                    result = evaluate_at(trial, update=True, limit=current)
                    if torch.is_tensor(result):
                        gap = torch.nan_to_num(result - current, nan=1.0, posinf=1.0).clamp_min(0)
                        damping = damping + (1.0 + 2.0 * gap * q / dot.square()) * q / size
                        continue
                    value, new_cost, residual = result
                    gain = 2 * (current - value) * q / dot.square()
                    damping = torch.where(gain >= 0.75, 0.25 * damping,
                                torch.where(gain < 0.25, damping + (1 - gain) * q / size, damping))
                    beta = (residual * (residual - descent)).sum() / dot
                    direction = residual + beta * direction
                    x, current, descent = trial, new_cost, residual
                    curvature = None
                with torch.no_grad():
                    control.copy_(x)

            starting_control = control.detach().clone()
            nonfinite_level_rejected = False
            for retry in range(4):
                with torch.no_grad():
                    control.copy_(starting_control)
                if scg:
                    scg_step(cfg.learning_rate * 0.25 ** retry)
                else:
                    optimiser = torch.optim.LBFGS(
                        [control],
                        lr=cfg.learning_rate * (0.25 ** retry),
                        max_iter=steps,
                        max_eval=max(20, 4 * steps),
                        tolerance_grad=1.0e-7,
                        tolerance_change=1.0e-9,
                        history_size=10,
                        line_search_fn="strong_wolfe",
                    )
                    optimiser.step(closure)
                with torch.no_grad():
                    (
                        scalar_cost,
                        tensor_cost,
                        regulariser,
                        determinant,
                        regulariser_name,
                    ) = evaluate_terms()
                    loss = (
                        cfg.scalar_weight * scalar_cost
                        + cfg.tensor_weight * tensor_cost_scale * tensor_cost
                        + penalty * regulariser
                    )
                if torch.isfinite(control).all() and torch.isfinite(loss) and torch.isfinite(determinant).all():
                    break
            else:
                nonfinite_level_rejected = True
                with torch.no_grad():
                    control.copy_(starting_control)
                    scalar_cost, tensor_cost, regulariser, determinant, regulariser_name = evaluate_terms()
                    loss = (cfg.scalar_weight * scalar_cost
                            + cfg.tensor_weight * tensor_cost_scale * tensor_cost
                            + penalty * regulariser)
                if not torch.isfinite(loss) or not torch.isfinite(determinant).all():
                    raise RuntimeError(f"MMORF level {level} has no finite candidate")
            latest = {
                "total": float(loss.detach()),
                "scalar": float(scalar_cost.detach()),
                "tensor": float(tensor_cost.detach()),
                "scalar_cost_scale": (
                    float(scalar_cost_scales[0]) if pair_count == 1
                    else [float(scale) for scale in scalar_cost_scales]
                ),
                "tensor_cost_scale": float(tensor_cost_scale),
                "regulariser": float(regulariser.detach()),
                "regulariser_name": regulariser_name,
                "jacobian_min": float(determinant.detach().min()),
                "jacobian_max": float(determinant.detach().max()),
                "optimizer": "scg" if scg else "lbfgs_strong_wolfe",
                "closure_evaluations": closure_evaluations,
                "nonfinite_retries": retry,
                "nonfinite_level_rejected": nonfinite_level_rejected,
            }
            levels.append(
                {
                    "level": level,
                    "warp_resolution_mm": resolution,
                    "smoothing_mm": smoothing,
                    "scalar_sampling_frequency": (
                        scalar_frequencies[0] if pair_count == 1
                        else scalar_frequencies
                    ),
                    "tensor_sampling_frequency": tensor_frequency,
                    "regulariser_sampling_frequency": regulariser_frequency,
                    "scalar_sample_shape": (
                        tuple(axis.numel() for axis in scalar_grids[scalar_frequencies[0]][0])
                        if pair_count == 1 else [
                            tuple(axis.numel() for axis in scalar_grids[frequency][0])
                            for frequency in scalar_frequencies
                        ]
                    ),
                    "tensor_sample_shape": tuple(axis.numel() for axis in tensor_axes),
                    "iterations": steps,
                    "control_shape": control_shape,
                    **latest,
                }
            )
            control = control.detach()
            previous_resolution = resolution
        backtracks = 0
        if scg:
            # The final (possibly oblique) voxel grid is distinct from the
            # optimisation grid. Check its determinant too before writing.
            while True:
                field_world, jacobian = _output_field_and_det(
                    control, ref_s.shape[:3], ref_s.affine, previous_resolution
                )
                if torch.isfinite(jacobian).all() and jacobian.min() > 0:
                    break
                if backtracks == 6:
                    raise RuntimeError("MMORF invalid voxel-grid Jacobian after backtracking")
                control = 0.5 * control
                backtracks += 1
        else:
            field_world = _expand_control(
                control, ref_s.shape[:3], voxel_sizes, previous_resolution, affine=ref_s.affine,
            )
            jacobian = torch.linalg.det(_world_jacobian_from_voxel_field(field_world, ref_s.affine))
        field = torch.einsum(
            "ij,jxyz->ixyz", world_to_reference_axes, field_world
        )
        warp = _make_warp(field, ref_s)
        jacobian_image = image_like(
            jacobian.detach().cpu().numpy().astype(np.float32), ref_s
        )
        warped_scalars = tuple(
            apply_mmorf_warp(
                moving[0], ref_s, warp, affine=moving_affines[index],
                device=self.device, interpolation="cubic",
            )
            for index, (moving, _) in enumerate(scalar_pairs)
        )
        warped_tensor = apply_mmorf_warp(
            mov_t,
            ref_s,
            warp,
            affine=moving_tensor_affine,
            device=self.device,
            interpolation="cubic",
        )
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        elapsed = time.perf_counter() - started
        return MMORFResult(
            warp,
            jacobian_image,
            warped_scalars[0],
            warped_tensor,
            {
                "device": str(self.device),
                "dtype": "float32",
                "tf32": bool(self.device.type == "cuda" and not scg),
                "output_backtracks": backtracks,
                "solver_target": "MMORF CPU 1.0.1 SCG" if scg else "MMORF 0.3.2 schedule",
                "reference_implementation": "FSL MMORF CPU 1.0.1" if scg else f"FSL MMORF {MMORF_VERSION}",
                "reference_commit": "362d89429cce520c919c84d65fb3391e865cb28d" if scg else MMORF_COMMIT,
                "warp_units": MMORF_WARP_UNITS,
                "fsl_affine_contract": True,
                "scalar_pair_count": pair_count,
                "scalar_pair_weights": scalar_weights,
                "linear_alignment": {
                    "moving_scalar": [
                        {"method": methods[0], "matrix": _load_matrix(moving_affines[index]).tolist()}
                        for index, methods in enumerate(linear_methods)
                    ],
                    "reference_scalar": [
                        {"method": methods[1], "matrix": _load_matrix(reference_affines[index]).tolist()}
                        for index, methods in enumerate(linear_methods)
                    ],
                    "moving_tensor": {"method": tensor_methods[0], "matrix": _load_matrix(moving_tensor_affine).tolist()},
                    "reference_tensor": {"method": tensor_methods[1], "matrix": _load_matrix(reference_tensor_affine).tolist()},
                },
                "mmorf_warp_contract": True,
                "mmorf_numerically_equivalent": False,
                "implemented_mmorf_semantics": {
                    "control_lattice": (
                        "axis-aligned world-mm cardinal cubic B-spline lattice"
                    ),
                    "sample_lattice": (
                        "ordered robust world grid with source-derived modality "
                        "and regulariser sampling frequencies"
                    ),
                    "image_sampling": (
                        "native-image world pull with cubic B-spline coefficient "
                        "prefiltering and zero-border 64-neighbour sampling"
                    ),
                    "cost": (
                        "robust scalar normalisation, fixed symmetric 0.5*(1+detJ) "
                        "quadrature weighting and full tensor Frobenius cost"
                    ),
                    "regularizer": (
                        "full-support Bkk bending energy at level one and SPRED "
                        "at later levels"
                    ),
                    "jacobian": ("analytic cubic derivatives in world millimetres"
                                 if scg else "dense finite differences"),
                    "tensor_reorientation": (
                        "header/affine and local nonlinear finite-strain rotations"
                    ),
                },
                "algorithm_difference": {
                    "optimizer": (
                        "SCG uses a normalised 1e-2 probe, a positivity check and float32 "
                        "matrix products for the nonlinear solve" if scg else
                        "limited-memory BFGS with strong-Wolfe line search remains in "
                        "place of MMORF's sparse CUDA full/diagonal "
                        "Gauss-Newton solve, damping and candidate rejection"
                    ),
                    "image_prefilter": (
                        "Whole-sample mirror-boundary coefficient prefiltering has not "
                        "yet been shown coefficient-identical to the official "
                        "Danny Ruijters CUDA prefilter"
                    ),
                    "smoothing": (
                        "separable PyTorch Gaussian smoothing uses a finite "
                        "three-sigma kernel rather than NEWIMAGE's implementation"
                    ),
                },
                "elapsed_seconds": elapsed,
                "linear_alignment_seconds": linear_elapsed,
                "linear_peak_cuda_memory_bytes": linear_peak_cuda,
                "total_registration_seconds": linear_elapsed + elapsed,
                "peak_cuda_memory_bytes": (
                    int(torch.cuda.max_memory_allocated(self.device))
                    if self.device.type == "cuda"
                    else None
                ),
                "total_peak_cuda_memory_bytes": (
                    max(linear_peak_cuda, int(torch.cuda.max_memory_allocated(self.device)))
                    if self.device.type == "cuda" else None
                ),
                "levels": levels,
            },
            warped_scalars,
        )

    def run(self, *args, output_dir, overwrite=False, **kwargs):
        if not overwrite:
            destination = Path(output_dir).expanduser()
            existing = next((
                path for path in (
                    destination / "mmorf_warp.nii.gz",
                    destination / "mmorf_jacobian.nii.gz",
                    destination / "mmorf_warped_scalar.nii.gz",
                    destination / "mmorf_warped_tensor.nii.gz",
                    destination / "mmorf_report.json",
                    *destination.glob("mmorf_warped_scalar_*.nii.gz"),
                ) if path.exists()
            ), None)
            if existing is not None:
                raise FileExistsError(f"output exists: {existing}; pass overwrite=True")
        result = self(*args, **kwargs)
        result.save(output_dir, overwrite=overwrite)
        return result


__all__ = [
    "MMORF_COMMIT",
    "MMORF_VERSION",
    "MMORFConfig",
    "MMORFResult",
    "MMORFWarpPlan",
    "TorchMMORF",
    "apply_mmorf_warp",
    "prepare_mmorf_warp",
]
