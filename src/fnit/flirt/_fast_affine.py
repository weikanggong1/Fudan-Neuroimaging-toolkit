"""Small CPU batches of scaled-mm FLIRT matrices for the cost optimizers."""

import numpy as np
import torch
from numba import njit, types
from numba.extending import intrinsic


@intrinsic
def _fma(typingctx, x, y, addend):
    """Match the double addcmul accumulation in affine_batch._matrix_product."""
    def codegen(context, builder, signature, args):
        return builder.fma(*args)
    return types.float64(types.float64, types.float64, types.float64), codegen


@njit(cache=True)
def _linear_parts(parameters, theta, sine, cosine, dof):
    count = len(parameters)
    parts = np.zeros((3 if dof == 6 else 5, count, 3, 3), np.float64)
    for i in range(count):
        for axis in range(3):
            angle = np.float64(theta[i, axis])
            if angle < 1e-8:
                parts[axis, i, 0, 0] = 1.
                parts[axis, i, 1, 1] = 1.
                parts[axis, i, 2, 2] = 1.
                continue
            # In the FSL basis, two unit vectors are normalized in double.
            # The remaining axis uses the rounded float32 length instead.
            direction = parameters[i, axis] / angle
            j, k = (axis + 1) % 3, (axis + 2) % 3
            s = sine[i, axis] if direction > 0 else -sine[i, axis]
            parts[axis, i, axis, axis] = direction * direction
            parts[axis, i, j, j] = parts[axis, i, k, k] = cosine[i, axis]
            parts[axis, i, j, k] = s
            parts[axis, i, k, j] = -s
        if dof > 6:
            for j in range(3):
                parts[3, i, j, j] = 1.
                parts[4, i, j, j] = parameters[i, 6 + j if dof >= 9 else 6]
            if dof >= 10:
                parts[3, i, 0, 1] = parameters[i, 9]
            if dof >= 11:
                parts[3, i, 0, 2] = parameters[i, 10]
            if dof >= 12:
                parts[3, i, 1, 2] = parameters[i, 11]
    return parts


@njit(inline="always")
def _dot(a, b, c, t, x, y, z):
    # The final homogeneous zero preserves the sign of exact zero results.
    return _fma(t, 0., _fma(c, z, _fma(b, y, a * x)))


@njit(cache=True)
def _product(parameters, parts, offsets):
    matrix = np.zeros((len(parameters), 4, 4), np.float64)
    for i in range(len(parameters)):
        matrix[i, 3, 3] = 1.
        for row in range(3):
            a = parts[0, i, row, 0]
            b = parts[0, i, row, 1]
            c = parts[0, i, row, 2]
            t = offsets[0, i, row]
            for p in range(1, len(parts)):
                shift = _fma(c, offsets[p, i, 2],
                             _fma(b, offsets[p, i, 1], a * offsets[p, i, 0]))
                a, b, c = (
                    _dot(a, b, c, t, parts[p, i, 0, 0], parts[p, i, 1, 0], parts[p, i, 2, 0]),
                    _dot(a, b, c, t, parts[p, i, 0, 1], parts[p, i, 1, 1], parts[p, i, 2, 1]),
                    _dot(a, b, c, t, parts[p, i, 0, 2], parts[p, i, 1, 2], parts[p, i, 2, 2]),
                )
                t += shift
                if p == 2:
                    t += parameters[i, 3 + row]
            matrix[i, row, 0] = a
            matrix[i, row, 1] = b
            matrix[i, row, 2] = c
            matrix[i, row, 3] = t
    return matrix


def compose(parameters, centre, dof=12):
    """Compose CPU NumPy parameters [B,12] about centre [3] into [B,4,4]."""
    parameters = np.asarray(parameters, dtype=np.float64)
    centre = np.asarray(centre, dtype=np.float64)
    if parameters.ndim != 2 or parameters.shape[1] != 12 or centre.shape != (3,):
        raise ValueError("parameters and centre must have shapes [B,12] and [3]")
    if dof not in (6, 7, 9, 10, 11, 12):
        raise ValueError("dof must be one of 6, 7, 9, 10, 11, or 12")
    theta = np.abs(parameters[:, :3]).astype(np.float32)
    angles = torch.from_numpy(theta)
    parts = _linear_parts(parameters, theta, angles.sin().numpy(), angles.cos().numpy(), dof)
    # Preserve PyTorch's BLAS rounding for the centre of each linear part.
    c = torch.from_numpy(centre)
    offsets = (c - torch.from_numpy(parts) @ c).numpy()
    return _product(parameters, parts, offsets)
