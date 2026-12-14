"""Fused weighted soft histogram for post-EDDY shell registration."""
import torch
import triton
import triton.language as tl


@triton.jit
def _index(value, low, scale, BINS: tl.constexpr):
    position = (value - low) * scale
    position = tl.minimum(tl.maximum(position, 0.5), BINS - 0.5) - 0.5
    index = tl.floor(position).to(tl.int32)
    return index, position - index.to(tl.float32)


@triton.jit
def _histogram(x, y, weights, output, x0, xs, y0, ys, count,
               BINS: tl.constexpr, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    live = i < count
    a = tl.load(x + i, mask=live, other=0.0)
    b = tl.load(y + i, mask=live, other=0.0)
    w = tl.load(weights + i, mask=live, other=0.0)
    ix, rx = _index(a, x0, xs, BINS)
    iy, ry = _index(b, y0, ys, BINS)
    for dx in tl.static_range(2):
        wx = rx if dx else 1.0 - rx
        for dy in tl.static_range(2):
            wy = ry if dy else 1.0 - ry
            value = (w * wx) * wy
            # The last bin has zero right weight, so no off-grid store.
            jx = tl.minimum(ix + dx, BINS - 1)
            jy = tl.minimum(iy + dy, BINS - 1)
            tl.atomic_add(output + jy * BINS + jx, value.to(tl.float64),
                          mask=live & (value != 0.0), sem="relaxed")


def soft_histogram(x, y, weights, arange, brange, bins):
    """Input samples and weights are compact contiguous float32 vectors."""
    hist = torch.zeros(bins * bins, device=x.device, dtype=torch.float64)
    with torch.cuda.device(x.device):
        _histogram[(triton.cdiv(x.numel(), 256),)](
            x, y, weights, hist, arange[0], bins / (arange[1] - arange[0]),
            brange[0], bins / (brange[1] - brange[0]), x.numel(), bins, 256,
            enable_fp_fusion=False)
    return hist
