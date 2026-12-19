"""Interior cubic samples and fractional overlap for EDDY shell registration."""

import torch
import triton
import triton.language as tl


@triton.jit
def _weight(f, index: tl.constexpr):
    if index == 0:
        g = 1.0 - f
        return g * g * g / 6.0
    elif index == 1:
        return 2.0 / 3.0 + 0.5 * f * f * (f - 2.0)
    elif index == 2:
        g = 1.0 - f
        return 2.0 / 3.0 + 0.5 * g * g * (g - 2.0)
    else:
        return f * f * f / 6.0


@triton.jit
def _interpolate(pad, coords, mask, sampled, weights, count, n0, n1, n2, BLOCK: tl.constexpr):
    offset = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    live = offset < count
    x = tl.load(coords + offset, live, 0.0)
    y = tl.load(coords + count + offset, live, 0.0)
    z = tl.load(coords + 2 * count + offset, live, 0.0)
    valid = (x > 0) & (x < n0 - 1) & (y > 0) & (y < n1 - 1) & (z > 0) & (z < n2 - 1)
    ix = tl.where(valid, x, 0.0).to(tl.int32)
    iy = tl.where(valid, y, 0.0).to(tl.int32)
    iz = tl.where(valid, z, 0.0).to(tl.int32)
    fx = x - ix
    fy = y - iy
    fz = z - iz
    # The overlap mask is trilinear; its interior indices need no padding.
    a = (ix * n1 + iy) * n2 + iz
    w = tl.full((BLOCK,), 0.0, tl.float32)
    for dx in tl.static_range(2):
        for dy in tl.static_range(2):
            b = a + (dx * n1 + dy) * n2
            m0 = tl.load(mask + b)
            m1 = tl.load(mask + b + 1)
            value = (1 - fz) * m0 + fz * m1
            w += value * (fx if dx else 1 - fx) * (fy if dy else 1 - fy)
    tl.store(weights + offset, tl.where(valid, w, 0.0), live)
    # The precomputed two-voxel pad already encodes the image boundary rule.
    # Evaluate the separable tensor product without forming 8 dense 3D grids.
    origin = ((ix + 1) * (n1 + 4) + iy + 1) * (n2 + 4) + iz + 1
    total = tl.full((BLOCK,), 0.0, tl.float32)
    for dx in tl.static_range(4):
        for dy in tl.static_range(4):
            line = origin + (dx * (n1 + 4) + dy) * (n2 + 4)
            row = tl.full((BLOCK,), 0.0, tl.float32)
            for dz in tl.static_range(4):
                row += tl.load(pad + line + dz) * _weight(fz, dz)
            total += row * _weight(fx, dx) * _weight(fy, dy)
    tl.store(sampled + offset, tl.where(valid, total, 0.0), live)


def sample_shell(pad, coords, mask):
    """Sample a padded cubic coefficient grid and its unpadded linear mask."""
    values = torch.empty_like(mask)
    weights = torch.empty_like(mask)
    count = values.numel()
    with torch.cuda.device(mask.device):
        _interpolate[(triton.cdiv(count, 128),)](
            pad, coords.contiguous(), mask, values, weights, count, *mask.shape, 128)
    return values, weights
