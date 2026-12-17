"""Cubic image values and voxel gradients for the optional FNIRT spline mode."""
from __future__ import annotations

import torch


def cubic_coefficients(volume):
    """Fit a separable cubic with mirrored initial conditions once per level."""
    from ..eddy.fsl2111_strict.spline import _periodic_prefilter_axis

    if volume.ndim != 3 or min(volume.shape) < 2:
        raise ValueError("spline sampling requires a 3D image with at least two voxels per axis")
    data = volume
    for axis, size in enumerate(volume.shape):
        # A reflected period has the same causal and anti-causal boundary
        # conditions as whole-sample mirror filtering, up to filter precision.
        tail = data.narrow(axis, 1, size - 2).flip((axis,))
        extended = torch.cat((data, tail), dim=axis)
        data = _periodic_prefilter_axis(extended, axis).narrow(axis, 0, size).contiguous()

    # The zero-extrapolation sampler reflects coefficient indices about
    # half voxels for *in-bounds* queries. Give the existing periodic kernel
    # two ghost coefficients at each end, without shifting float coordinates.
    for axis, size in enumerate(volume.shape):
        high = data.narrow(axis, size - 2, 2).flip((axis,))
        low = data.narrow(axis, 0, 2).flip((axis,))
        data = torch.cat((data, high, low), dim=axis)
    return data


def sample_cubic(coefficients, coordinates, *, derivatives):
    """Return values, all-axis validity and optional explicit voxel derivatives."""
    if coefficients.is_cuda:
        from ..topup._sampling_cuda import _sample
        values, gradients, _ = _sample(
            coefficients, coordinates, 0, with_derivatives=derivatives
        )
    else:
        from ..topup.core import _sample_cubic_with_derivatives
        values = coordinates.new_empty(coordinates.shape[1:])
        gradients = torch.empty_like(coordinates, memory_format=torch.contiguous_format) if derivatives else None
        flat = coordinates.reshape(3, -1)
        for start in range(0, flat.shape[1], 131072):
            part = slice(start, start + 131072)
            value, gradient, _ = _sample_cubic_with_derivatives(coefficients, flat[:, part], 0)
            values.view(-1)[part] = value
            if derivatives:
                gradients.view(3, -1)[:, part] = gradient

    # Recompute validity for the unpadded geometry, including every axis.
    valid = torch.ones_like(values, dtype=torch.bool)
    for coord, size in zip(coordinates, coefficients.shape):
        valid &= (coord >= -1e-8) & (coord <= size - 5 + 1e-8)
    values.masked_fill_(~valid, 0.0)
    if derivatives:
        gradients.masked_fill_(~valid[None], 0.0)
    return values, valid, gradients
