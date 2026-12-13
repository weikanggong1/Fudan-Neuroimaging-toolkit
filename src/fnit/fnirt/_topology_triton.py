"""Serial-order CUDA kernel for FSL's topology gradient limiter."""

from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _det3(a00, a01, a02, a10, a11, a12, a20, a21, a22):
    return (
        a00 * (a11 * a22 - a12 * a21)
        - a01 * (a10 * a22 - a12 * a20)
        + a02 * (a10 * a21 - a11 * a20)
    )


@triton.jit
def _limit_gradient_serial_kernel(
    gradient,
    active,
    count,
    nx: tl.constexpr,
    ny: tl.constexpr,
    nz: tl.constexpr,
    minimum: tl.constexpr,
    maximum: tl.constexpr,
):
    cube_x: tl.constexpr = nx - 1
    cube_y: tl.constexpr = ny - 1
    cube_z: tl.constexpr = nz - 1
    spatial: tl.constexpr = nx * ny * nz
    # Checks are immutable during a limiter pass. Traversing the stable
    # list preserves z/y/x/corner order, including overlapping updates.
    for i in tl.range(0, count, num_stages=1):
        entry = tl.load(active + i)
        corner = entry % 8
        voxel = entry // 8
        x = voxel % cube_x
        y = (voxel // cube_x) % cube_y
        z = voxel // (cube_x * cube_y)
        dx = ((corner == 1) | (corner >= 5)).to(tl.int32)
        dy = ((corner == 2) | (corner == 4) | (corner >= 6)).to(tl.int32)
        dz = ((corner == 3) | (corner == 4) | (corner == 5) | (corner == 7)).to(tl.int32)
        base = (x * ny + y) * nz + z
        p0 = base + dy * nz + dz
        p1 = base + dx * ny * nz + dz
        p2 = base + dx * ny * nz + dy * nz
        a00 = tl.load(gradient + 0 * spatial + p0).to(tl.float64)
        a10 = tl.load(gradient + 3 * spatial + p0).to(tl.float64)
        a20 = tl.load(gradient + 6 * spatial + p0).to(tl.float64)
        a01 = tl.load(gradient + 1 * spatial + p1).to(tl.float64)
        a11 = tl.load(gradient + 4 * spatial + p1).to(tl.float64)
        a21 = tl.load(gradient + 7 * spatial + p1).to(tl.float64)
        a02 = tl.load(gradient + 2 * spatial + p2).to(tl.float64)
        a12 = tl.load(gradient + 5 * spatial + p2).to(tl.float64)
        a22 = tl.load(gradient + 8 * spatial + p2).to(tl.float64)
        alpha = tl.zeros((), tl.float32)
        determinant = _det3(
            a00, a01, a02, a10, a11, a12, a20, a21, a22
        )
        for _ in tl.static_range(10):
            outside = (determinant < minimum) | (determinant > maximum)
            next_alpha = tl.minimum(alpha + 0.1, 1.0)
            alpha = tl.where(outside, next_alpha, alpha)
            one_minus = (1.0 - alpha).to(tl.float64)
            alpha64 = alpha.to(tl.float64)
            candidate = _det3(
                one_minus * a00 + alpha64,
                one_minus * a01,
                one_minus * a02,
                one_minus * a10,
                one_minus * a11 + alpha64,
                one_minus * a12,
                one_minus * a20,
                one_minus * a21,
                one_minus * a22 + alpha64,
            )
            determinant = tl.where(outside, candidate, determinant)
        alpha = tl.minimum(alpha + 0.1, 1.0)
        one_minus = (1.0 - alpha).to(tl.float64)
        alpha64 = alpha.to(tl.float64)
        tl.store(gradient + 0 * spatial + p0, one_minus * a00 + alpha64)
        tl.store(gradient + 3 * spatial + p0, one_minus * a10)
        tl.store(gradient + 6 * spatial + p0, one_minus * a20)
        tl.store(gradient + 1 * spatial + p1, one_minus * a01)
        tl.store(gradient + 4 * spatial + p1, one_minus * a11 + alpha64)
        tl.store(gradient + 7 * spatial + p1, one_minus * a21)
        tl.store(gradient + 2 * spatial + p2, one_minus * a02)
        tl.store(gradient + 5 * spatial + p2, one_minus * a12)
        tl.store(gradient + 8 * spatial + p2, one_minus * a22 + alpha64)


def limit_gradient_serial_cuda(gradient, jacobians, minimum, maximum):
    if not gradient.is_cuda or not jacobians.is_cuda:
        raise ValueError("Triton topology limiter requires CUDA tensors")
    if gradient.dtype != torch.float32 or jacobians.dtype != torch.float32:
        raise ValueError("Triton topology limiter requires float32 tensors")
    gradient = gradient.contiguous()
    # Filter in parallel and keep the original serial order for writes.
    # torch.nonzero on this flattened view returns ascending indices.
    invalid = (jacobians < minimum) | (jacobians > maximum)
    active = invalid.permute(3, 2, 1, 0).reshape(-1).nonzero().flatten()
    if not active.numel():
        return gradient
    nx, ny, nz = (int(value) for value in gradient.shape[1:])
    with torch.cuda.device(gradient.device):
        _limit_gradient_serial_kernel[(1,)](
            gradient, active, active.numel(),
            nx=nx, ny=ny, nz=nz,
            minimum=float(minimum), maximum=float(maximum), num_warps=1,
        )
    return gradient


__all__ = ["limit_gradient_serial_cuda"]
