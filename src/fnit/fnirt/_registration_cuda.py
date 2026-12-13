"""Fused FP32 NEWIMAGE interpolation and FP64 FNIRT spatial normal product."""

import torch
import triton
import triton.language as tl


@triton.jit
def _corner(image, x, y, z, nx, ny, nz, sx, sy, sz, live):
    inside = live & (x >= 0) & (x < nx) & (y >= 0) & (y < ny) & (z >= 0) & (z < nz)
    return tl.load(image + x*sx + y*sy + z*sz, mask=inside, other=0.0)


@triton.jit
def _sample(image, points, values, valid, gradient, n, nx, ny, nz,
            sx, sy, sz, DIFF: tl.constexpr, BLOCK: tl.constexpr):
    i = tl.program_id(0)*BLOCK + tl.arange(0, BLOCK)
    live = i < n
    x = tl.load(points + i, mask=live, other=0.)
    y = tl.load(points + n + i, mask=live, other=0.)
    z = tl.load(points + 2*n + i, mask=live, other=0.)
    keep = ((x + 1.e-8 >= 0.) & (x <= nx - 1 + 1.e-8)
            & (y + 1.e-8 >= 0.) & (y <= ny - 1 + 1.e-8)
            & (z + 1.e-8 >= 0.) & (z <= nz - 1 + 1.e-8))
    x0 = tl.floor(x).to(tl.int32)
    y0 = tl.floor(y).to(tl.int32)
    z0 = tl.floor(z).to(tl.int32)
    wx = x - x0
    wy = y - y0
    wz = z - z0
    a = _corner(image, x0, y0, z0, nx, ny, nz, sx, sy, sz, live)
    b = _corner(image, x0, y0, z0+1, nx, ny, nz, sx, sy, sz, live)
    c = _corner(image, x0, y0+1, z0, nx, ny, nz, sx, sy, sz, live)
    d = _corner(image, x0, y0+1, z0+1, nx, ny, nz, sx, sy, sz, live)
    e = _corner(image, x0+1, y0, z0, nx, ny, nz, sx, sy, sz, live)
    f = _corner(image, x0+1, y0, z0+1, nx, ny, nz, sx, sy, sz, live)
    g = _corner(image, x0+1, y0+1, z0, nx, ny, nz, sx, sy, sz, live)
    h = _corner(image, x0+1, y0+1, z0+1, nx, ny, nz, sx, sy, sz, live)
    # The derivative path narrows each intermediate back to a float.
    scale = keep.to(tl.float32)
    if DIFF:
        left = 1.0 - wx.to(tl.float64)
        low = (left*((1.-wy)*a + wy*c) + wx*((1.-wy)*e + wy*g)).to(tl.float32)
        high = (left*((1.-wy)*b + wy*d) + wx*((1.-wy)*f + wy*h)).to(tl.float32)
        value = (1.-wz)*low + wz*high
    else:
        # The value-only resampler uses first differences in x, then y, z.
        u0, u1 = a + (e-a)*wx, c + (g-c)*wx
        v0, v1 = b + (f-b)*wx, d + (h-d)*wx
        p0 = u0 + (u1-u0)*wy
        p1 = v0 + (v1-v0)*wy
        value = p0 + (p1-p0)*wz
    tl.store(valid+i, keep, mask=live)
    tl.store(values+i, value*scale, mask=live)
    if DIFF:
        u = (1.-wz)*a + wz*b
        v = (1.-wz)*c + wz*d
        s = (1.-wz)*e + wz*f
        t = (1.-wz)*g + wz*h
        tl.store(gradient+i, ((1.-wy)*(s-u) + wy*(t-v))*scale, mask=live)
        tl.store(gradient+n+i, (left*(v-u) + wx*(t-s)).to(tl.float32)*scale, mask=live)
        tl.store(gradient+2*n+i, (high-low)*scale, mask=live)


def sample(volume, coordinates, derivatives):
    points = coordinates.contiguous()
    shape = points.shape[1:]
    values = volume.new_empty(shape)
    valid = torch.empty_like(values, dtype=torch.bool)
    gradient = torch.empty_like(points) if derivatives else None
    with torch.cuda.device(volume.device):
        _sample[(triton.cdiv(values.numel(), 256),)](
            volume, points, values, valid, gradient if derivatives else values,
            values.numel(), *volume.shape, *volume.stride(), derivatives, 256,
            num_warps=4, enable_fp_fusion=False)
    return values, valid, gradient


@triton.jit
def _normal(field, w, cross, delta, out, n, count, SCALE: tl.constexpr, BLOCK: tl.constexpr):
    i = tl.program_id(0)*BLOCK + tl.arange(0, BLOCK)
    live = i < n
    x = tl.load(field+i, mask=live, other=0.)
    y = tl.load(field+i+n, mask=live, other=0.)
    z = tl.load(field+i+2*n, mask=live, other=0.)
    # The six distinct entries were formed as FP32 voxel products.
    a = tl.load(w+i, mask=live, other=0.).to(tl.float64)
    b = tl.load(w+i+n, mask=live, other=0.).to(tl.float64)
    c = tl.load(w+i+2*n, mask=live, other=0.).to(tl.float64)
    d = tl.load(w+i+3*n, mask=live, other=0.).to(tl.float64)
    e = tl.load(w+i+4*n, mask=live, other=0.).to(tl.float64)
    f = tl.load(w+i+5*n, mask=live, other=0.).to(tl.float64)
    r0 = a*x + b*y + c*z
    r1 = b*x + d*y + e*z
    r2 = c*x + e*y + f*z
    if SCALE:
        ds = tl.load(delta)
        r0 += tl.load(cross+i, mask=live, other=0.)*ds
        r1 += tl.load(cross+i+n, mask=live, other=0.)*ds
        r2 += tl.load(cross+i+2*n, mask=live, other=0.)*ds
    denom = count.to(tl.float64)
    tl.store(out+i, r0/denom, mask=live)
    tl.store(out+n+i, r1/denom, mask=live)
    tl.store(out+2*n+i, r2/denom, mask=live)


def normal_product(field, weights, cross, delta, count):
    field = field.contiguous()
    result = torch.empty_like(field)
    n = field.numel() // 3
    with torch.cuda.device(field.device):
        _normal[(triton.cdiv(n, 256),)](
            field, weights, cross if cross is not None else field,
            delta if delta is not None else field, result, n, count,
            delta is not None, 256, num_warps=4, enable_fp_fusion=False)
    return result
