from __future__ import annotations

import math
import torch
import torch.nn.functional as F

_CUBIC_POLE = math.sqrt(3.0) - 2.0


def _periodic_prefilter_axis(x: torch.Tensor, axis: int, precision: float = 1e-8) -> torch.Tensor:
    """Port of Splinterpolator<T>::SplineColumn::Deconv(order=3, Periodic)."""
    if (x.is_cuda and torch.version.cuda is not None and x.dtype == torch.float32
            and not x.requires_grad and 0 < x.numel() < 2**31 and x.shape[axis] > 1):
        taps = min(int(math.log(precision) / math.log(abs(_CUBIC_POLE)) + 1.5), x.shape[axis])
        # Keep unusually long initializations out of the unrolled kernel.
        if 1 <= taps <= 32:
            try:
                from ._spline_cuda import prefilter_cuda
            except ImportError:
                pass  # CPU-only installations and CUDA without Triton.
            else:
                return prefilter_cuda(x, axis, _CUBIC_POLE, taps)
    return _periodic_prefilter_axis_torch(x, axis, precision)


def _periodic_prefilter_axis_torch(x: torch.Tensor, axis: int, precision: float) -> torch.Tensor:
    """Original ordered tensor recurrence for CPU, gradients and other dtypes."""
    orig_dtype = x.dtype
    x = x.movedim(axis, -1).to(torch.float64).clone()
    nsz = x.shape[-1]
    if nsz < 2:
        return x.to(orig_dtype).movedim(-1, axis)
    z = _CUBIC_POLE
    n = int(math.log(precision) / math.log(abs(z)) + 1.5)
    n = min(n, nsz)
    # Initial forward value uses the tail of the *original* column.
    iv = x[..., 0].clone()
    zp = z
    for i in range(1, n):
        iv = iv + zp * x[..., nsz - i]
        zp *= z
    x[..., 0] = iv
    for i in range(1, nsz):
        x[..., i] = x[..., i] + z * x[..., i - 1]
    # Periodic backward initialisation uses forward-swept values.
    iv = z * x[..., -1]
    z2i = z * z
    for i in range(1, n):
        iv = iv + z2i * x[..., i - 1]
        z2i *= z
    iv = iv / (z2i - 1.0)
    x[..., -1] = iv
    for i in range(nsz - 2, -1, -1):
        x[..., i] = z * (x[..., i + 1] - x[..., i])
    x = x * 6.0
    return x.to(orig_dtype).movedim(-1, axis)


def fsl_cubic_coefficients(volume: torch.Tensor, precision: float = 1e-8) -> torch.Tensor:
    """Cubic B-spline coefficients with FSL Splinterpolator periodic edges.

    Input can be (..., X, Y, Z). Coefficients are computed along the last
    three spatial dimensions and remain on the same device.
    """
    c = volume
    for axis in (-3, -2, -1):
        c = _periodic_prefilter_axis(c, axis, precision)
    return c


def _start_indices(x: torch.Tensor) -> torch.Tensor:
    # Exact order-3 branch from Splinterpolator::get_start_indicies.
    ix = torch.trunc(x + 0.5).to(torch.long)
    return torch.where(ix.to(x.dtype) < x, ix - 1, ix - 2)


def _cubic_weight(d: torch.Tensor) -> torch.Tensor:
    a = d.abs()
    # Dense branches avoid CUDA synchronization from boolean indexing.
    near = (2.0 / 3.0) + 0.5 * a * a * (a - 2.0)
    q = 2.0 - a
    middle = (1.0 / 6.0) * q * q * q
    return torch.where(a < 1, near, torch.where(a < 2, middle, 0.0))


def _periodic_index(idx: torch.Tensor, n: int) -> torch.Tensor:
    return torch.remainder(idx, n)


def sample_cubic_periodic(coeff: torch.Tensor, coordinates: torch.Tensor) -> torch.Tensor:
    """FSL-like cubic periodic interpolation on GPU.

    coeff: BxXxYxZ or XxYxZ prefiltered coefficients.
    coordinates: Bx3xXo xYo xZo, in source voxel coordinates.
    """
    if coeff.ndim == 3:
        coeff = coeff[None]
    if coordinates.ndim == 4:
        coordinates = coordinates[None]
    if coeff.shape[0] == 1 and coordinates.shape[0] > 1:
        coeff = coeff.expand(coordinates.shape[0], -1, -1, -1)
    if coeff.shape[0] != coordinates.shape[0]:
        raise ValueError("batch mismatch")
    B, X, Y, Z = coeff.shape
    ox, oy, oz = coordinates[:, 0], coordinates[:, 1], coordinates[:, 2]
    sx, sy, sz = _start_indices(ox), _start_indices(oy), _start_indices(oz)
    out = torch.zeros_like(ox)
    # Flatten spatial storage in C/FSL order x-fastest: tensor memory here z-fastest,
    # so direct advanced indexing is safer and preserves logical x/y/z indices.
    bidx = torch.arange(B, device=coeff.device).view(B, *([1] * (ox.ndim - 1)))
    for ix in range(4):
        xi = sx + ix; wx = _cubic_weight(ox - xi.to(ox.dtype)); xw = _periodic_index(xi, X)
        for iy in range(4):
            yi = sy + iy; wy = _cubic_weight(oy - yi.to(oy.dtype)); yw = _periodic_index(yi, Y)
            wxy = wx * wy
            for iz in range(4):
                zi = sz + iz; wz = _cubic_weight(oz - zi.to(oz.dtype)); zw = _periodic_index(zi, Z)
                out = out + coeff[bidx, xw, yw, zw] * wxy * wz
    return out


def _pad_cubic_coefficients(coeff: torch.Tensor, boundary: str) -> torch.Tensor:
    """Add the sampler's two-voxel pad to BxXxYxZ coefficients.

    ``periodic`` wraps indices and ``mirror`` reflects around the end voxel.
    Explicit indices support axes of length one or two, where PyTorch's
    reflect/circular padding can reject the required width. Ordinary grids
    retain the original F.pad operation and its numerical values.
    The result is Bx1x(X+4)x(Y+4)x(Z+4), on the input device and dtype.
    """
    if boundary not in ("periodic", "mirror"):
        raise ValueError("boundary must be periodic or mirror")
    if coeff.ndim != 4 or min(coeff.shape[-3:]) < 1:
        raise ValueError("coeff must be BxXxYxZ with nonempty spatial axes")
    minimum = 3 if boundary == "mirror" else 2
    if min(coeff.shape[-3:]) >= minimum:
        return F.pad(coeff[:, None], (2, 2, 2, 2, 2, 2),
                     mode="reflect" if boundary == "mirror" else "circular")
    padded = coeff
    for axis in (-3, -2, -1):
        length = padded.shape[axis]
        indices = torch.arange(-2, length + 2, device=coeff.device)
        if boundary == "periodic":
            indices = torch.remainder(indices, length)
        elif length == 1:
            indices = torch.zeros_like(indices)
        else:
            indices = torch.remainder(indices, 2 * (length - 1))
            indices = torch.minimum(indices, 2 * (length - 1) - indices)
        padded = padded.index_select(axis, indices)
    return padded[:, None]


def sample_cubic_periodic_fast(coeff: torch.Tensor, coordinates: torch.Tensor,
                               boundary: str = 'periodic', *,
                               padded_coeff: torch.Tensor | None = None) -> torch.Tensor:
    """Evaluate the cubic spline with eight trilinear GPU fetches.

    ``coeff`` contains prefiltered XxYxZ or BxXxYxZ coefficients;
    ``coordinates`` contains Bx3xXoxYoxZo source voxel coordinates.
    ``boundary`` selects periodic wrapping or whole-sample mirror edges.
    ``padded_coeff`` can reuse the Bx1 two-voxel pad from
    ``_pad_cubic_coefficients``. Single-voxel mirror axes stay constant.
    """
    if coeff.ndim == 3:
        coeff = coeff[None]
    if coordinates.ndim == 4:
        coordinates = coordinates[None]
    if coeff.shape[0] == 1 and coordinates.shape[0] > 1:
        coeff = coeff.expand(coordinates.shape[0], -1, -1, -1)
    if coeff.shape[0] != coordinates.shape[0]:
        raise ValueError("batch mismatch")
    _, X, Y, Z = coeff.shape
    positions=[]; sums=[]
    for axis,n in enumerate((X,Y,Z)):
        x=coordinates[:,axis]
        start=_start_indices(x)
        weights=[_cubic_weight(x-(start+i)) for i in range(4)]
        a=weights[0]+weights[1]; b=weights[2]+weights[3]
        positions.append((start+weights[1]/a.clamp_min(1e-20),
                          start+2+weights[3]/b.clamp_min(1e-20)))
        sums.append((a,b))
    if boundary not in ('periodic','mirror'):
        raise ValueError('boundary must be periodic or mirror')
    padded = padded_coeff
    if padded is None:
        padded=_pad_cubic_coefficients(coeff, boundary)
    elif (padded.shape != (coeff.shape[0], 1, X+4, Y+4, Z+4)
          or padded.dtype != coeff.dtype or padded.device != coeff.device):
        raise ValueError('padded_coeff must match the coefficient batch, dtype, device and two-voxel pad')
    # Each axis contributes just two normalized coordinates. The eight
    # trilinear samples reuse each of those four times.
    normalized=[]
    for pair,n in zip(positions,(X,Y,Z)):
        axis_positions=[]
        for value in pair:
            if boundary == 'mirror' and n == 1:
                pos = torch.zeros_like(value)
            else:
                pos=torch.remainder(value,2*n-2 if boundary=='mirror' else n)
                if boundary=='mirror': pos=torch.minimum(pos,2*n-2-pos)
            axis_positions.append(2*(pos+2)/(n+3)-1)
        normalized.append(axis_positions)
    grids=[]; products=[]
    for ix in range(2):
        for iy in range(2):
            for iz in range(2):
                grids.append(torch.stack((normalized[2][iz],normalized[1][iy],normalized[0][ix]),-1))
                products.append(sums[0][ix]*sums[1][iy]*sums[2][iz])
    width=coordinates.shape[-1]
    sampled=F.grid_sample(padded,torch.cat(grids,dim=3),mode='bilinear',
                          padding_mode='border',align_corners=True)[:,0]
    return sum(part*weight for part,weight in zip(sampled.split(width,dim=-1),products))


def valid_mask(coordinates: torch.Tensor, shape, ignore_axis: int | None = None) -> torch.Tensor:
    if coordinates.ndim == 4:
        coordinates = coordinates[None]
    m = torch.ones_like(coordinates[:, 0], dtype=torch.bool)
    for a, n in enumerate(shape):
        if a == ignore_axis:
            continue
        m &= (coordinates[:, a] > 0) & (coordinates[:, a] < n - 1)
    return m
