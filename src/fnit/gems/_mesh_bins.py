"""Stable counting sort for repeatedly refreshed tetrahedral block indices."""

import math

import numpy as np
from numba import njit


@njit(cache=True, nogil=True)
def cell_bins(vertices, tetrahedra, shape, size, margin):
    """Produce CSR rows in cell order, without expanding or sorting box pairs."""
    nx, ny, nz = ((shape[0] + size - 1) // size, (shape[1] + size - 1) // size,
                  (shape[2] + size - 1) // size)
    offsets = np.zeros(nx * ny * nz + 1, dtype=np.int64)
    boxes = np.empty((len(tetrahedra), 6), dtype=np.int64)
    for cell in range(len(tetrahedra)):
        for axis in range(3):
            lo = hi = vertices[tetrahedra[cell, 0], axis]
            for corner in range(1, 4):
                value = vertices[tetrahedra[cell, corner], axis]
                lo = min(lo, value)
                hi = max(hi, value)
            lower = max(0, math.floor(lo - margin))
            upper = min(shape[axis] - 1, math.ceil(hi + margin))
            boxes[cell, axis] = lower // size
            boxes[cell, axis + 3] = upper // size + 1 if upper >= lower else 0
        for x in range(boxes[cell, 0], boxes[cell, 3]):
            for y in range(boxes[cell, 1], boxes[cell, 4]):
                base = (x * ny + y) * nz
                for z in range(boxes[cell, 2], boxes[cell, 5]):
                    offsets[base + z + 1] += 1
    for i in range(1, len(offsets)):
        offsets[i] += offsets[i - 1]
    ids = np.empty(offsets[-1], dtype=np.int64)
    cursor = offsets[:-1].copy()
    for cell in range(len(tetrahedra)):
        for x in range(boxes[cell, 0], boxes[cell, 3]):
            for y in range(boxes[cell, 1], boxes[cell, 4]):
                base = (x * ny + y) * nz
                for z in range(boxes[cell, 2], boxes[cell, 5]):
                    row = base + z
                    ids[cursor[row]] = cell
                    cursor[row] += 1
    return ids, offsets
