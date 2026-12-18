"""Lee 3D thinning on a C-ordered voxel grid, implemented with cubical incidence.

The foreground is a union of closed cubes. At each boundary, remove only
Euler-invariant simple candidates and recheck their connectivity in order.
See docs/head_fnit/LEE.md for validation and reference definitions.
"""
from itertools import product

import numpy as np
from numba import njit


# Every position of the 3 x 3 x 3 stencil, including the unused centre bit,
# has a fixed index. Bit shifts by 1, 3 and 9 then follow the three axes.
_GRID = tuple(product((-1, 0, 1), repeat=3))


def _make_tables():
    # For a face, edge or vertex of the centre cube, list all other cubes
    # that can keep that feature present when the centre is removed.
    incidence = []
    sign = []
    for feature in _GRID:
        rank = sum(v != 0 for v in feature)
        if rank:
            shared = sum(1 << j for j, q in enumerate(_GRID) if j != 13
                         and all(v == 0 or v == f for v, f in zip(q, feature)))
            incidence.append(shared)
            sign.append(1 if rank % 2 else -1)
    # Bit positions that can advance by one grid step without wrapping.
    shifts = []
    for axis, step in enumerate((9, 3, 1)):
        lo = sum(1 << j for j, q in enumerate(_GRID) if q[axis] > -1)
        hi = sum(1 << j for j, q in enumerate(_GRID) if q[axis] < 1)
        shifts.append((step, lo, hi))
    return np.array(incidence), np.array(sign), np.array(shifts)


_SHARING, _SIGN, _STEPS = _make_tables()


@njit(inline="always")
def _neighbors(data, i, offsets):
    bits = 0
    for j in range(27):
        if j != 13:
            bits |= int(data[i + offsets[j]]) << j
    return bits


@njit(inline="always")
def _unchanged_euler(bits):
    # Removal loses one cube plus only those features not shared with a
    # remaining neighbour. Test V - E + F - C before minus after removal.
    delta = -1
    for j in range(26):
        if bits & _SHARING[j] == 0:
            delta += _SIGN[j]
    return delta == 0


@njit(inline="always")
def _connected(bits):
    # Flood from the least significant foreground bit. One separable
    # dilation followed by the mask intersection reaches all 26 neighbours.
    seen = bits & -bits
    while seen != bits:
        wave = seen
        for axis in range(3):
            shift = _STEPS[axis, 0]
            wave |= ((wave & _STEPS[axis, 1]) >> shift) | ((wave & _STEPS[axis, 2]) << shift)
        wave &= bits
        if wave == seen:
            return False
        seen = wave
    return True


# Numba persists the import name with the code. Only the package import
# can be restored in both a worker subprocess and a normal Python session.
@njit(nogil=True, cache=__name__ == "fnit.head_fnit.engine.src.tof_lee")
def _thin(data, foreground, directions, offsets):
    pending = np.empty_like(foreground)
    n = len(foreground)
    while n:
        before = n
        for direction in directions:
            count = 0
            for k in range(n):
                i = foreground[k]
                if data[i + direction]:
                    continue
                bits = _neighbors(data, i, offsets)
                if bits & (bits - 1) and _unchanged_euler(bits) and _connected(bits):
                    pending[count] = i
                    count += 1
            if count == 0:
                continue
            # A neighbouring candidate may have just been removed. Recheck
            # only connectivity here, serially, on the updated foreground.
            for k in range(count):
                i = pending[k]
                if _connected(_neighbors(data, i, offsets)):
                    data[i] = False
            # Stable compaction keeps the same order as a fresh C-order scan.
            used = 0
            for k in range(n):
                if data[foreground[k]]:
                    foreground[used] = foreground[k]
                    used += 1
            n = used
        if n == before:
            break


def skeletonize(mask):
    """Thin a finite three-dimensional binary mask, returning a new boolean array.

    Nonzero voxels are foreground. No reorientation or interpolation is done.
    """
    x = np.asarray(mask)
    if x.ndim != 3 or x.dtype.kind not in "buif":
        raise ValueError("Expected a real three-dimensional mask")
    if x.dtype.kind == "f" and not np.isfinite(x).all():
        raise ValueError("The mask contains non-finite values")
    padded = np.zeros(tuple(s + 2 for s in x.shape), dtype=np.bool_)
    interior = padded[1:-1, 1:-1, 1:-1]
    interior[...] = x
    data = padded.reshape(-1)
    foreground = np.flatnonzero(data)
    if foreground.size:
        a, b, c = (k // padded.itemsize for k in padded.strides)
        directions = (-b, b, c, -c) if x.shape[0] == 1 else (-b, b, c, -c, a, -a)
        offsets = np.array([i*a + j*b + k*c for i, j, k in _GRID], dtype=np.intp)
        _thin(data, foreground, np.array(directions, dtype=np.intp), offsets)
    return interior.copy()
