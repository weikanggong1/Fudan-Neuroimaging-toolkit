"""CPU lookup for RF-ANTs nearest-vertex projection onto a reference grid."""

import numpy as np
from numba import njit, prange


@njit(cache=True, fastmath=False, parallel=True)
def project_surface_layer(indices, mask, left_vertices, right_vertices,
                          left_values, right_values):
    """Project one output plane; vertex maps retain MATLAB row-column order."""
    result = np.zeros((indices.shape[0], left_values.shape[1]), np.float32)
    for row in prange(indices.shape[0]):
        x, y, z = indices[row]
        if (x < 0 or y < 0 or z < 0 or x >= mask.shape[0]
                or y >= mask.shape[1] or z >= mask.shape[2]):
            continue
        if not (mask[x, y, z] > np.float32(0.5)):
            continue
        # MRIread/MATLAB uses (row, column, depth); NIfTI uses (x, y, z).
        left = int(left_vertices[y, x, z])
        right = int(right_vertices[y, x, z])
        for frame in range(left_values.shape[1]):
            value = np.float32(0)
            if left > 0:
                value = np.float32(value + left_values[left - 1, frame])
            if right > 0:
                value = np.float32(value + right_values[right - 1, frame])
            result[row, frame] = value
    return result
