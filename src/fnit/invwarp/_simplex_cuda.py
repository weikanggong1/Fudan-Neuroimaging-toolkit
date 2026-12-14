"""Fused FP64 simplex solves. PyTorch handles the shared checks and fallback."""

import torch

try:
    import triton
    import triton.language as tl
except ImportError:
    triton = tl = None

available = triton is not None


if available:
    @triton.jit
    def _axis(x, parity, stride, n):
        cell = tl.floor(x).to(tl.int32)
        flip = (cell - parity) & 1
        sign = 1 - 2 * flip
        first = cell + flip
        local = (x - first) * sign
        index = tl.minimum(n - 1, tl.maximum(0, first + 1))
        last = tl.minimum(n - 1, tl.maximum(0, first + 1 + sign))
        return first, sign, local, index * stride, (last - index) * stride


    @triton.jit
    def _ranked(a, b, c, rank):
        return tl.where(rank == 0, a, tl.where(rank == 1, b, c))


    @triton.jit
    def _component(data, i0, i1, i2, i3, rx, ry, rz, sx, sy, sz):
        a = tl.load(data + 3 * i0)
        b = tl.load(data + 3 * i1)
        c = tl.load(data + 3 * i2)
        d = tl.load(data + 3 * i3)
        dx = sx * _ranked(b - a, c - b, d - c, rx)
        dy = sy * _ranked(b - a, c - b, d - c, ry)
        dz = sz * _ranked(b - a, c - b, d - c, rz)
        return a, dx, dy, dz


    @triton.jit
    def _local(data, tx, ty, tz, px, py, pz, x, y, z,
               nx: tl.constexpr, ny: tl.constexpr, nz: tl.constexpr):
        ox, sx, u, ix, ax = _axis(x, px, ny * nz, nx)
        oy, sy, v, iy, ay = _axis(y, py, nz, ny)
        oz, sz, w, iz, az = _axis(z, pz, 1, nz)
        # Break ties by axis number. Adjacent simplices share this face.
        rx = (u < v).to(tl.int32) + (u < w).to(tl.int32)
        ry = (v <= u).to(tl.int32) + (v < w).to(tl.int32)
        rz = 3 - rx - ry
        i0 = ix + iy + iz
        i3 = i0 + ax + ay + az
        i1 = i0 + tl.where(rx == 0, ax, tl.where(ry == 0, ay, az))
        i2 = i3 - tl.where(rx == 2, ax, tl.where(ry == 2, ay, az))
        dx, a, b, c = _component(data, i0, i1, i2, i3, rx, ry, rz, sx, sy, sz)
        dy, d, e, f = _component(data + 1, i0, i1, i2, i3, rx, ry, rz, sx, sy, sz)
        dz, g, h, k = _component(data + 2, i0, i1, i2, i3, rx, ry, rz, sx, sy, sz)
        a += 1.
        e += 1.
        k += 1.
        x0, y0, z0 = tx - ox - dx, ty - oy - dy, tz - oz - dz
        return ox, oy, oz, sx, sy, sz, rx, ry, rz, a, b, c, d, e, f, g, h, k, x0, y0, z0


    @triton.jit
    def _residual(data, target, parity, output, count, input_points,
                  nx: tl.constexpr, ny: tl.constexpr, nz: tl.constexpr, BLOCK: tl.constexpr):
        idx = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        mask = idx < count
        i = tl.where(mask, idx, 0)
        tx = tl.load(target + 3 * i)
        ty = tl.load(target + 3 * i + 1)
        tz = tl.load(target + 3 * i + 2)
        px = tl.load(parity + 3 * i).to(tl.int32)
        py = tl.load(parity + 3 * i + 1).to(tl.int32)
        pz = tl.load(parity + 3 * i + 2).to(tl.int32)
        x = tl.load(input_points + 3 * i)
        y = tl.load(input_points + 3 * i + 1)
        z = tl.load(input_points + 3 * i + 2)
        ox, oy, oz, sx, sy, sz, rx, ry, rz, a, b, c, d, e, f, g, h, k, x0, y0, z0 = _local(
            data, tx, ty, tz, px, py, pz, x, y, z, nx, ny, nz)
        vx, vy, vz = x - ox, y - oy, z - oz
        tl.store(output + 3 * idx, a * vx + b * vy + c * vz - x0, mask)
        tl.store(output + 3 * idx + 1, d * vx + e * vy + f * vz - y0, mask)
        tl.store(output + 3 * idx + 2, g * vx + h * vy + k * vz - z0, mask)


    @triton.jit
    def _inverse(data, target, parity, output, steps, count,
                 nx: tl.constexpr, ny: tl.constexpr, nz: tl.constexpr,
                 budget: tl.constexpr, BLOCK: tl.constexpr):
        idx = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        mask = idx < count
        i = tl.where(mask, idx, 0)
        tx = tl.load(target + 3 * i)
        ty = tl.load(target + 3 * i + 1)
        tz = tl.load(target + 3 * i + 2)
        px = tl.load(parity + 3 * i).to(tl.int32)
        py = tl.load(parity + 3 * i + 1).to(tl.int32)
        pz = tl.load(parity + 3 * i + 2).to(tl.int32)
        x, y, z = tx, ty, tz
        used = tl.full((BLOCK,), 0, tl.int32)
        it = 0
        while (it < budget) & (tl.max(((used == 0) & mask).to(tl.int32), 0) > 0):
            ox, oy, oz, sx, sy, sz, rx, ry, rz, a, b, c, d, e, f, g, h, k, x0, y0, z0 = _local(
                data, tx, ty, tz, px, py, pz, x, y, z, nx, ny, nz)
            det = a * (e * k - f * h) - b * (d * k - f * g) + c * (d * h - e * g)
            ok = tl.abs(det) > 1.e-12
            scale = 1. / tl.where(ok, det, 1.)
            hx = (x0 * (e * k - f * h) + y0 * (c * h - b * k) + z0 * (b * f - c * e)) * scale
            hy = (x0 * (f * g - d * k) + y0 * (a * k - c * g) + z0 * (c * d - a * f)) * scale
            hz = (x0 * (d * h - e * g) + y0 * (b * g - a * h) + z0 * (a * e - b * d)) * scale
            ux, uy, uz = hx * sx, hy * sy, hz * sz
            top = tl.where(rx == 0, ux, tl.where(ry == 0, uy, uz))
            mid = tl.where(rx == 1, ux, tl.where(ry == 1, uy, uz))
            low = tl.where(rx == 2, ux, tl.where(ry == 2, uy, uz))
            inside = ok & (top - 1. <= 1.e-12) & (top - mid >= -1.e-12)
            inside = inside & (mid - low >= -1.e-12) & (low >= -1.e-12)
            ex, ey, ez = ox + hx - x, oy + hy - y, oz + hz - z
            bound = tl.maximum(1., tl.maximum(tl.abs(ex), tl.maximum(tl.abs(ey), tl.abs(ez))))
            scale = tl.where(it < 5, 1., 0.6) / bound
            x = tl.where(used != 0, x, tl.where(inside, ox + hx, x + ex * scale))
            y = tl.where(used != 0, y, tl.where(inside, oy + hy, y + ey * scale))
            z = tl.where(used != 0, z, tl.where(inside, oz + hz, z + ez * scale))
            used = tl.where(inside & (used == 0), it + 1, used)
            it += 1
        tl.store(output + 3 * idx, x, mask)
        tl.store(output + 3 * idx + 1, y, mask)
        tl.store(output + 3 * idx + 2, z, mask)
        tl.store(steps + idx, used, mask)


    @triton.jit
    def _extend(offset, status, output, next_status, indices, remaining, count,
                nx: tl.constexpr, ny: tl.constexpr, nz: tl.constexpr, BLOCK: tl.constexpr):
        j0 = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        mask = j0 < count
        i = tl.load(indices + j0, mask, 0).to(tl.int32)
        code = tl.load(status + i, mask, 0)
        fill = code == 1
        sx = i // (ny * nz)
        sy = i // nz % ny
        sz = i % nz
        n = tl.full((BLOCK,), 0, tl.int32)
        x = tl.full((BLOCK,), 0, tl.float64)
        y = tl.full((BLOCK,), 0, tl.float64)
        z = tl.full((BLOCK,), 0, tl.float64)
        for j in tl.static_range(6):
            if j == 0:
                other, face = i - ny * nz, sx > 1
            elif j == 1:
                other, face = i + ny * nz, sx + 1 < nx
            elif j == 2:
                other, face = i - nz, sy > 1
            elif j == 3:
                other, face = i + nz, sy + 1 < ny
            elif j == 4:
                other, face = i - 1, sz > 1
            else:
                other, face = i + 1, sz + 1 < nz
            take = tl.load(status + other, fill & face, 1) == 0
            n += take.to(tl.int32)
            x += tl.load(offset + 3 * other, take, 0.)
            y += tl.load(offset + 3 * other + 1, take, 0.)
            z += tl.load(offset + 3 * other + 2, take, 0.)
        accept = n > 0
        weight = tl.maximum(n, 1).to(tl.float64)
        x = tl.where(accept, x / weight, tl.load(offset + 3 * i, mask, 0.))
        y = tl.where(accept, y / weight, tl.load(offset + 3 * i + 1, mask, 0.))
        z = tl.where(accept, z / weight, tl.load(offset + 3 * i + 2, mask, 0.))
        tl.store(output + 3 * i, x, mask)
        tl.store(output + 3 * i + 1, y, mask)
        tl.store(output + 3 * i + 2, z, mask)
        tl.store(next_status + i, tl.where(accept, 0, code), mask)
        tl.store(remaining + tl.program_id(0), tl.sum((fill & ~accept).to(tl.int32), 0))


def complete(offset, outside, valid, shape):
    # Only the original exterior can ever change. Both ping-pong buffers
    # contain identical, read-only values for the rest of the lattice.
    indices = outside.reshape(-1).nonzero().flatten()
    missing = len(indices)
    if not missing:
        return offset, outside.new_zeros((), dtype=torch.int64), 0
    status = torch.where(valid, 0, torch.where(outside, 1, 2)).int()
    other = offset.clone()
    next_status = status.clone()
    blocks = triton.cdiv(missing, 128)
    remaining = torch.empty((3, blocks), dtype=torch.int32, device=offset.device)
    layers = 0
    with torch.cuda.device(offset.device):
        while missing:
            # Once no further points are fillable, the stencil is a fixed
            # point. Replaying an extra layer then copies the exact result.
            for j in range(3):
                _extend[(blocks,)](offset, status, other, next_status, indices,
                                   remaining[j], len(indices), *shape, BLOCK=128)
                status, next_status = next_status, status
                offset, other = other, offset
            for count in remaining.sum(1).cpu().tolist():
                if count == missing:
                    return offset, status.new_tensor(missing), layers
                missing = count
                layers += 1
                if not missing:
                    break
    return offset, status.new_tensor(missing), layers


def evaluate(data, target, point, parity):
    error = torch.empty_like(target)
    with torch.cuda.device(target.device):
        _residual[(triton.cdiv(len(target), 128),)](
            data, target, parity.contiguous(), error, len(target), point,
            *data.shape[:3], BLOCK=128)
    return error


def solve(data, target, parity, budget):
    output = torch.empty_like(target)
    steps = torch.empty(len(target), device=target.device, dtype=torch.int32)
    with torch.cuda.device(target.device):
        _inverse[(triton.cdiv(len(target), 128),)](
            data, target, parity.contiguous(), output, steps, len(target),
            *data.shape[:3], budget, BLOCK=128)
    left = (steps == 0).nonzero().flatten()
    return output, left, budget if len(left) else int(steps.max())
