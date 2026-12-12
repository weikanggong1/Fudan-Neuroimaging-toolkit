"""Deterministic inverse-GCAM control points and RAS conversion on CUDA."""

from __future__ import annotations

import math

import numpy as np
import torch
import triton
import triton.language as tl


def _geometry(matrix, device):
    values = np.asarray(matrix, dtype=np.float32)
    if values.shape != (4, 4):
        raise ValueError("expected 4x4 voxel-to-scanner RAS matrices")
    return torch.as_tensor(np.ascontiguousarray(values), device=device)


def _inverse(matrix):
    """CUDA equivalent of ca_register_inverse._inverse_4x4_native."""
    indices = torch.tensor([[1, 2, 3], [0, 2, 3], [0, 1, 3], [0, 1, 2]], device=matrix.device)
    blocks = matrix[indices[:, None, :, None], indices[None, :, None, :]]
    a, b, c, d, e, f, g, h, i = blocks.flatten(2).unbind(2)
    minors = a*e*i - a*f*h - b*d*i + b*f*g + c*d*h - c*e*g
    rows = torch.arange(4, device=matrix.device)
    signs = (rows[:, None] + rows[None, :]) % 2
    cofactors = torch.where(signs == 0, minors, -minors)
    u, v, w, t = (matrix[0] * cofactors[0]).unbind()
    determinant = u + v + w + t
    return (cofactors.T * (torch.ones_like(determinant) / determinant)).contiguous()


@triton.jit
def _affine(M, row: tl.constexpr, x, y, z):
    a = tl.load(M + 4*row).to(tl.float64)
    b = tl.load(M + 4*row + 1).to(tl.float64)
    c = tl.load(M + 4*row + 2).to(tl.float64)
    d = tl.load(M + 4*row + 3).to(tl.float64)
    return (a*x.to(tl.float64) + b*y.to(tl.float64) + c*z.to(tl.float64) + d).to(tl.float32)


@triton.jit
def _clip(pos, size: tl.constexpr):
    # Clip only outside [0,size), then reject coordinates whose nearest
    # integer is still out of bounds. rint resolves half ties to even.
    value = tl.where(pos >= size, size - 1.0, tl.maximum(pos, 0.0))
    valid = (value < size - 0.5) | ((value == size - 0.5) & (size % 2 == 1))
    lo = value.to(tl.int32)
    return lo, tl.minimum(lo + 1, size - 1), value.to(tl.float64) - lo.to(tl.float64), valid


@triton.jit
def _splat_keys(DISP, ATLAS, INV, KEYS, WEIGHTS, N: tl.constexpr,
                AX: tl.constexpr, AY: tl.constexpr, W: tl.constexpr,
                H: tl.constexpr, D: tl.constexpr, BLOCK: tl.constexpr):
    # Enumerate atlas nodes in z,y,x loop order, x fastest. Each node's
    # eight entries follow the same dx,dy,dz order as GCAMinvert.
    node = tl.program_id(0)*BLOCK + tl.arange(0, BLOCK)
    ok = node < N
    x, y, z = node % AX, (node // AX) % AY, node // (AX*AY)
    r = _affine(ATLAS, 0, x, y, z) + tl.load(DISP + node, ok, other=0.)
    a = _affine(ATLAS, 1, x, y, z) + tl.load(DISP + N + node, ok, other=0.)
    s = _affine(ATLAS, 2, x, y, z) + tl.load(DISP + 2*N + node, ok, other=0.)
    x0, x1, dx, vx = _clip(_affine(INV, 0, r, a, s), W)
    y0, y1, dy, vy = _clip(_affine(INV, 1, r, a, s), H)
    z0, z1, dz, vz = _clip(_affine(INV, 2, r, a, s), D)
    for corner in tl.static_range(8):
        ix = x1 if (corner & 4) else x0
        iy = y1 if (corner & 2) else y0
        iz = z1 if (corner & 1) else z0
        wx = dx if (corner & 4) else (1.0 - dx)
        wy = dy if (corner & 2) else (1.0 - dy)
        wz = dz if (corner & 1) else (1.0 - dz)
        weight = wx * wy * wz
        key = (ix*H + iy)*D + iz
        valid = vx & vy & vz & (weight != 0.)
        tl.store(KEYS + 8*node + corner, tl.where(valid, key, W*H*D), ok)
        tl.store(WEIGHTS + 8*node + corner, weight, ok)


@triton.jit
def _boundaries(KEYS, START, STOP, N: tl.constexpr, V: tl.constexpr, BLOCK: tl.constexpr):
    i = tl.program_id(0)*BLOCK + tl.arange(0, BLOCK)
    key = tl.load(KEYS + i, i < N, other=V)
    prev = tl.load(KEYS + i - 1, (i > 0) & (i < N), other=-1)
    following = tl.load(KEYS + i + 1, i + 1 < N, other=V)
    tl.store(START + key, i, (key < V) & (key != prev))
    tl.store(STOP + key, i + 1, (key < V) & (key != following))


@triton.jit
def _ordered(ORDER, WEIGHTS, START, STOP, AVG, CTRL, AX: tl.constexpr,
             AY: tl.constexpr, V: tl.constexpr, LIMIT: tl.constexpr, BLOCK: tl.constexpr):
    v = tl.program_id(0)*BLOCK + tl.arange(0, BLOCK)
    start = tl.load(START + v, v < V, other=0)
    stop = tl.load(STOP + v, v < V, other=0)
    stop = tl.where(stop - start > LIMIT, start, stop)
    count = tl.full((BLOCK,), 0., tl.float32)
    sx = tl.full((BLOCK,), 0., tl.float32)
    sy = tl.full((BLOCK,), 0., tl.float32)
    sz = tl.full((BLOCK,), 0., tl.float32)
    for step in range(0, tl.max(stop - start, axis=0)):
        use = start + step < stop
        idx = tl.load(ORDER + start + step, use, other=0).to(tl.int32)
        weight = tl.load(WEIGHTS + idx, use, other=0.)
        node = idx // 8
        x, y, z = node % AX, (node // AX) % AY, node // (AX*AY)
        # Products are FP64. The original FP32 arrays round after every
        # contribution, including repeated corners at a boundary.
        count = (count.to(tl.float64) + weight).to(tl.float32)
        sx = (sx.to(tl.float64) + weight*x.to(tl.float64)).to(tl.float32)
        sy = (sy.to(tl.float64) + weight*y.to(tl.float64)).to(tl.float32)
        sz = (sz.to(tl.float64) + weight*z.to(tl.float64)).to(tl.float32)
    ctrl = count >= 0.1
    denom = tl.where(ctrl, count, 1.0)
    tl.store(CTRL + v, ctrl, v < V)
    tl.store(AVG + v, tl.where(ctrl, tl.div_rn(sx, denom), 0.), v < V)
    tl.store(AVG + V + v, tl.where(ctrl, tl.div_rn(sy, denom), 0.), v < V)
    tl.store(AVG + 2*V + v, tl.where(ctrl, tl.div_rn(sz, denom), 0.), v < V)


@triton.jit
def _to_ras(FIELDS, ATLAS, SOURCE, OUT, V: tl.constexpr, H: tl.constexpr,
            D: tl.constexpr, BLOCK: tl.constexpr):
    voxel = tl.program_id(0)*BLOCK + tl.arange(0, BLOCK)
    ok = voxel < V
    x, y, z = voxel // (H*D), (voxel // D) % H, voxel % D
    u = tl.load(FIELDS + voxel, ok, other=0.)
    v = tl.load(FIELDS + V + voxel, ok, other=0.)
    w = tl.load(FIELDS + 2*V + voxel, ok, other=0.)
    for axis in tl.static_range(3):
        image = _affine(ATLAS, axis, u, v, w)
        target = _affine(SOURCE, axis, x, y, z)
        tl.store(OUT + axis*V + voxel, image - target, ok)

@triton.jit
def _long_segments(ORDER, WEIGHTS, START, STOP, LONG, AVG, CTRL,
                   AX: tl.constexpr, AY: tl.constexpr, V: tl.constexpr):
    # Outside the crop, millions of nodes may land at a single voxel.
    # A warp prefetches 32 contributions together, then every lane runs
    # the same ordered accumulation. Only lane zero commits the result.
    voxel = tl.load(LONG + tl.program_id(0))
    start = tl.load(START + voxel)
    stop = tl.load(STOP + voxel)
    lane = tl.arange(0, 32)
    count = tl.full((32,), 0., tl.float32)
    sx = tl.full((32,), 0., tl.float32)
    sy = tl.full((32,), 0., tl.float32)
    sz = tl.full((32,), 0., tl.float32)
    for base in range(start, stop, 32):
        use = base + lane < stop
        idx = tl.load(ORDER + base + lane, use, other=0).to(tl.int32)
        weight = tl.load(WEIGHTS + idx, use, other=0.)
        node = idx // 8
        x, y, z = node % AX, (node // AX) % AY, node // (AX*AY)
        wx = weight * x.to(tl.float64)
        wy = weight * y.to(tl.float64)
        wz = weight * z.to(tl.float64)
        for k in tl.static_range(32):
            rank = tl.full((32,), k, tl.int32)
            count = (count.to(tl.float64) + tl.gather(weight, rank, axis=0)).to(tl.float32)
            sx = (sx.to(tl.float64) + tl.gather(wx, rank, axis=0)).to(tl.float32)
            sy = (sy.to(tl.float64) + tl.gather(wy, rank, axis=0)).to(tl.float32)
            sz = (sz.to(tl.float64) + tl.gather(wz, rank, axis=0)).to(tl.float32)
    ctrl = count >= 0.1
    denom = tl.where(ctrl, count, 1.0)
    tl.store(CTRL + voxel + lane, ctrl, lane == 0)
    tl.store(AVG + voxel + lane, tl.where(ctrl, tl.div_rn(sx, denom), 0.), lane == 0)
    tl.store(AVG + V + voxel + lane, tl.where(ctrl, tl.div_rn(sy, denom), 0.), lane == 0)
    tl.store(AVG + 2*V + voxel + lane, tl.where(ctrl, tl.div_rn(sz, denom), 0.), lane == 0)

@torch.no_grad()
def splat(displacement, atlas, source, source_shape, device):
    """Return CUDA FP32 inverse seeds [3,X,Y,Z] and a bool control volume."""
    selected = torch.device(device)
    if selected.type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("inverse GCAM splat requires CUDA")
    values = np.asarray(displacement, dtype=np.float32)
    shape = tuple(map(int, source_shape))
    if values.ndim != 4 or values.shape[-1] != 3 or len(shape) != 3 or min(shape) < 1:
        raise ValueError("expected an [X,Y,Z,3] displacement and three source dimensions")
    n = math.prod(values.shape[:3])
    volume = math.prod(shape)
    if not n or 8*n >= 2**31 or 3*volume >= 2**31:
        raise ValueError("empty field or grid exceeds int32 indexing range")
    with torch.cuda.device(selected):
        target = _geometry(atlas, selected)
        inverse = _inverse(_geometry(source, selected))
        data = torch.as_tensor(np.ascontiguousarray(values.transpose(3, 2, 1, 0)), device=selected)
        if not bool(torch.isfinite(target).all() & torch.isfinite(inverse).all() & torch.isfinite(data).all()):
            raise ValueError("nonfinite displacement or invalid geometry")
        keys = torch.empty(8*n, dtype=torch.int32, device=selected)
        weights = torch.empty(8*n, dtype=torch.float64, device=selected)
        _splat_keys[(triton.cdiv(n, 128),)](
            data, target, inverse, keys, weights, n, *values.shape[:2], *shape, 128,
            enable_fp_fusion=False)
        del data
        ordered, indices = torch.sort(keys, stable=True)
        del keys
        start = torch.zeros(volume, dtype=torch.int32, device=selected)
        stop = torch.zeros_like(start)
        _boundaries[(triton.cdiv(8*n, 256),)](ordered, start, stop, 8*n, volume, 256)
        del ordered
        averages = torch.empty((3, *shape), dtype=torch.float32, device=selected)
        control = torch.empty(shape, dtype=torch.bool, device=selected)
        limit = 2048 if hasattr(tl, "gather") else 2**31 - 1
        _ordered[(triton.cdiv(volume, 64),)](
            indices, weights, start, stop, averages, control, *values.shape[:2],
            volume, limit, 64, num_warps=2, enable_fp_fusion=False)
        if limit < 2**31 - 1:
            long = torch.where(stop - start > limit)[0].int()
            if len(long):
                _long_segments[(len(long),)](
                    indices, weights, start, stop, long, averages, control, *values.shape[:2],
                    volume, num_warps=1, enable_fp_fusion=False)
        return averages, control


@torch.no_grad()
def displacements(fields, atlas, source):
    """Convert CUDA atlas coordinates [3,X,Y,Z] to NumPy DISP_RAS [X,Y,Z,3]."""
    if not fields.is_cuda or fields.ndim != 4 or fields.shape[0] != 3 or fields.dtype != torch.float32:
        raise ValueError("expected CUDA FP32 inverse coordinates [3,X,Y,Z]")
    if not fields.numel() or fields.numel() >= 2**31:
        raise ValueError("empty field or grid exceeds int32 indexing range")
    with torch.cuda.device(fields.device):
        result = torch.empty_like(fields, memory_format=torch.contiguous_format)
        volume = fields.numel() // 3
        _to_ras[(triton.cdiv(volume, 256),)](
            fields.contiguous(), _geometry(atlas, fields.device), _geometry(source, fields.device),
            result, volume, *fields.shape[2:], 256, enable_fp_fusion=False)
        # Download in NIfTI order so individual XY slices are contiguous.
        return result.permute(0, 3, 2, 1).contiguous().cpu().numpy().transpose(3, 2, 1, 0)
