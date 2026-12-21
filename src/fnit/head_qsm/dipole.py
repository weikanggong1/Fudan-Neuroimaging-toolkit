"""Native PyTorch V-SHARP and two-stage iLSQR for fields expressed in ppb.

The field sign convention is FFT(field) = D * FFT(chi). B0 components and
voxel sizes are in tensor-axis order. See docs/head_qsm/DIPOLE.md for the
discretisation, references and differences from STI Suite.
"""
from __future__ import annotations

import math

import torch
from torch.nn import functional as F


def _validate(field, mask, voxel_mm):
    if field.ndim != 3 or field.dtype != torch.float32:
        raise ValueError("A 3-D float32 field in ppb is required")
    if mask.dtype != torch.bool or mask.device != field.device or mask.shape != field.shape:
        raise ValueError("Use a Boolean mask on the field grid and device")
    spacing = tuple(float(t) for t in voxel_mm)
    if len(spacing) != 3 or not all(math.isfinite(t) and t > 0 for t in spacing):
        raise ValueError("Expected three positive voxel sizes in mm")
    if not field.isfinite().all() or not mask.any():
        raise ValueError("Check field finiteness and mask coverage")
    return spacing


def _box(mask):
    # Find six bounds without building a point cloud of all brain voxels.
    bounds = []
    for axis, n in enumerate(mask.shape):
        rows = mask.movedim(axis, 0).any(dim=(1, 2)).nonzero().flatten()
        lo, hi = int(rows[0]), int(rows[-1]) + 1
        if (hi - lo) % 2:
            if hi < n:
                hi += 1
            else:
                lo = max(0, lo - 1)
        bounds.append(slice(lo, hi))
    return tuple(bounds)


def _padding(shape, target):
    # torch.nn.functional.pad takes the last axis first.
    start = [(t - n) // 2 for n, t in zip(shape, target)]
    roi = tuple(slice(i, i + n) for i, n in zip(start, shape))
    pad = tuple(v for i, n, t in reversed(list(zip(start, shape, target)))
                for v in (i, t - n - i))
    return pad, roi


def _sample(x, shape, ratio):
    """Linear interpolation at one-based sample positions (i + 1) * ratio."""
    if tuple(x.shape) == tuple(shape) and all(t == 1 for t in ratio):
        return x
    grid = [torch.arange(1, n + 1, device=x.device, dtype=x.dtype).mul_(r).sub_(0.5)
            .mul_(2 / old).sub_(1) for n, r, old in zip(shape, ratio, x.shape)]
    xyz = torch.stack(torch.meshgrid(*grid, indexing="ij")[::-1], dim=-1)
    return F.grid_sample(x[None, None], xyz[None], align_corners=False,
                         mode="bilinear", padding_mode="zeros")[0, 0]


def _ball(shape, radius, like, *, centre):
    """Unit-mass sphere at FFT origin, in lattice steps."""
    kernel = like.new_zeros(shape)
    axis = torch.arange(-radius, radius + 1, device=like.device)
    r2 = axis[:, None, None].square() + axis[None, :, None].square() + axis.square()
    active = (r2 <= (radius + 1 / 6)**2) & ((r2 > 0) | centre)
    coords = torch.nonzero(active, as_tuple=True)
    kernel[tuple(idx - radius for idx in coords)] = 1 / coords[0].numel()
    return kernel, coords[0].numel()


def _guard(shape):
    # Leave room for FFT workspaces and the caller's echo data on a 20 GB GPU.
    if math.prod(shape) > 150_000_000:
        raise ValueError(f"Working grid {shape} exceeds the QSM memory budget. "
                         "Check voxel units or reduce the inversion pad_mm.")


@torch.no_grad()
def vsharp(total_ppb, mask, voxel_mm, *, max_radius_mm=12.0):
    """Remove the background field using the largest fully contained SMV.

    Parameters are a finite 3-D float32 field, a co-gridded bool mask, three
    voxel sizes in mm and an integral maximum radius in mm. The 1 mm working
    grid is used only for estimating the background. Return native local field
    in ppb, native valid mask and a JSON-compatible record.
    """
    voxel = _validate(total_ppb, mask, voxel_mm)
    if not float(max_radius_mm).is_integer() or not 2 <= max_radius_mm <= 64:
        raise ValueError("max_radius_mm must be a whole number from 2 to 64")
    top = int(max_radius_mm)
    roi = _box(mask)
    size = mask[roi].shape
    native = tuple(n + 24 for n in size)
    unit = tuple(math.ceil(n * v) for n, v in zip(native, voxel))
    # The extra halo prevents convolution from wrapping across the field of view.
    shape = tuple(8 * math.ceil((n + 2 * max(0, top + 1 - int(12 * v))) / 8)
                  for n, v in zip(unit, voxel))
    _guard(native)
    _guard(shape)
    pad, back = _padding(size, native)
    halo, inner = _padding(unit, shape)
    reciprocal = tuple(1 / v for v in voxel)
    # Interpolate the masked numerator and coverage separately. Otherwise
    # zero-padding biases even a constant field near thick slice boundaries.
    coverage = _sample(F.pad(mask[roi].float(), pad), unit, reciprocal)
    brain = coverage > 0.5
    field = _sample(F.pad(total_ppb[roi] * mask[roi], pad), unit, reciprocal)
    field.div_(coverage.clamp_min(1.e-6))
    del coverage
    field = F.pad(field, halo)
    brain = F.pad(brain, halo)
    field_fft = torch.fft.rfftn(field)
    mask_fft = torch.fft.rfftn(brain.float())
    valid = torch.zeros_like(brain)
    background = field.clone()
    counts = []
    for radius in range(top, 1, -1):
        ball, n = _ball(shape, radius, field, centre=False)
        smv = torch.fft.rfftn(ball).real
        # Half of one sample is larger than FFT round-off but smaller than
        # the loss from omitting even one neighbour.
        fit = torch.fft.irfftn(mask_fft * smv, s=shape) > 1 - 0.5 / n
        new = brain & fit & ~valid
        counts.append(new.sum())
        background = torch.where(new, torch.fft.irfftn(field_fft * smv, s=shape),
                                 background)
        valid |= new
    bg = _sample(background[inner], native, voxel)[back]
    kept = (_sample(valid[inner].float(), native, voxel)[back] > 0.5) & mask[roi]
    if not kept.any():
        raise ValueError("No complete V-SHARP sphere fits in the mask")
    result = torch.zeros_like(total_ppb)
    result[roi] = torch.where(kept, total_ppb[roi] - bg, 0.)
    output_mask = torch.zeros_like(mask)
    output_mask[roi] = kept
    return result, output_mask, dict(method="V-SHARP", units="ppb", grid_mm=1,
        max_radius_mm=top, min_radius_mm=2, deconvolution=False,
        radii_mm=list(range(top, 1, -1)), counts_1mm=torch.stack(counts).tolist(),
        input_voxels=int(mask.sum()), valid_voxels=int(kept.sum()))


def _filter(image, transfer):
    return torch.fft.irfftn(torch.fft.rfftn(image) * transfer, s=image.shape)


def _dipole(shape, voxel, direction, like):
    """Real, self-adjoint Fourier multiplier, including oblique acquisitions."""
    axes = []
    for i, (n, v) in enumerate(zip(shape, voxel)):
        freq = torch.fft.rfftfreq if i == 2 else torch.fft.fftfreq
        # Form the integer bin index before dividing by the field of view.
        # FastQSM uses sign(D), so round-off at the magic angle matters.
        k = (n * freq(n, device=like.device, dtype=torch.float64)).round() / (n * v)
        if i == 2 and n % 2 == 0:
            # Match the negative Nyquist used by the other two FFT axes.
            k[-1] = -.5 / v
        axes.append(k.reshape(tuple(-1 if j == i else 1 for j in range(3))))
    k2 = sum(k.square() for k in axes)
    along = sum(c * k for c, k in zip(direction, axes))
    # At Nyquist, +k and -k share the same sample. Average the two
    # squared projections at conjugate indices before using a real FFT.
    projection = along.square()
    for i, (n, k, c) in enumerate(zip(shape, axes, direction)):
        if n % 2 == 0 and c:
            plane = [slice(None)] * 3
            plane[i] = n // 2
            key = tuple(plane)
            nyquist = c * k[key]
            # Remove cross terms only between Nyquist and non-Nyquist axes.
            remaining = sum(cj * torch.where(kj.abs() == .5 / vj, 0., kj)
                            for j, (kj, cj, vj) in enumerate(zip(axes, direction, voxel))
                            if j != i)
            projection[key] -= 2 * nyquist * remaining.squeeze(i)
    d = 1/3 - projection / k2.clamp_min(1e-30)
    d[0, 0, 0] = 0
    return d.float(), k2.float()


def _ramp(values, lower, upper, floor=0.):
    span = (upper - lower).clamp_min(torch.finfo(values.dtype).tiny)
    return 1 - (1 - floor) * ((values - lower) / span).clamp(0, 1)


def _limits(samples, low, high):
    # Nearest one-based rank, as in the iLSQR weight calculation.
    # Avoid torch.quantile's 2**24 size limit.
    flat = samples.flatten()
    return tuple(flat.kthvalue(max(1, math.floor(p * flat.numel() + .5))).values
                 for p in (low, high))


def _fast_qsm(field, mask, d):
    """Two passes of conical smoothing, then a TKD scale fit (Li, Eqs 8-14)."""
    # A convolution in k-space is pointwise multiplication in image space.
    radius3, count = _ball(field.shape, 3, field, centre=True)
    # The 146 off-centre samples determine the normalization. Closing
    # that ball adds its centre without changing the other coefficients.
    radius3 *= count / (count - 1)
    # FastQSM smooths the Fourier transform of the centred image. Move
    # the image-space window to that origin, not the corner of the grid.
    window = torch.fft.fftshift(torch.fft.fftn(radius3).real)
    z = d.abs().pow(.001)
    # The even grid's two boundary planes occur once in a full FFT.
    # All the interior planes occur twice in this rank distribution.
    low, high = _limits(torch.cat((z, z[..., 1:-1]), dim=-1), .01, .30)
    blend = _ramp(z, low, high)
    f = torch.fft.rfftn(field)
    spec = f * d.sign()
    for _ in range(2):
        smooth = torch.fft.rfftn(torch.fft.irfftn(spec, s=field.shape) * window)
        prior = torch.fft.irfftn(spec + blend * (smooth - spec), s=field.shape) * mask
        spec = torch.fft.rfftn(prior)
    clipped = torch.where(d < 0, d.clamp_max(-.125), d.clamp_min(.125))
    reference = torch.fft.irfftn(f / clipped, s=field.shape)[mask]
    values = prior[mask]
    # One multiplicative fit through zero, without an additive offset.
    scale = (values * reference).sum() / values.square().sum().clamp_min(1e-30)
    return prior * scale * mask


def _gradient(x, weights):
    out = torch.empty_like(weights)
    for axis in range(3):
        out[axis] = (torch.roll(x, -1, axis) - x) * weights[axis]
    return out


def _adjoint(y, weights):
    out = torch.zeros_like(y[0])
    for axis in range(3):
        term = weights[axis] * y[axis]
        out += torch.roll(term, 1, axis) - term
    return out


def _lsqr(forward, adjoint, rhs, max_iter, tolerance):
    """Paige-Saunders Golub-Kahan iteration for rectangular real operators."""
    norm = torch.linalg.vector_norm
    beta0 = float(norm(rhs))
    if not math.isfinite(beta0) or beta0 == 0:
        raise ValueError("Degenerate LSQR right-hand side")
    u = rhs / beta0
    v = adjoint(u)
    alpha = float(norm(v))
    if not math.isfinite(alpha) or alpha == 0:
        raise ValueError("Degenerate LSQR operator")
    v /= alpha
    w = v.clone()
    x = torch.zeros_like(v)
    phibar, rhobar, anorm = beta0, alpha, 0.
    stop = "iteration_limit"
    for iteration in range(1, max_iter + 1):
        u = forward(v).sub_(u, alpha=alpha)
        beta = float(norm(u))
        anorm = math.hypot(anorm, alpha, beta)
        # Test the previous solution against the enlarged bidiagonal
        # norm before accepting another LSQR step.
        if iteration > 1:
            normal = alpha * abs(cosine) / anorm
            if normal <= tolerance:
                iteration -= 1
                stop = "normal_residual"
                break
        if beta:
            u /= beta
        v = adjoint(u).sub_(v, alpha=beta)
        alpha = float(norm(v))
        if alpha:
            v /= alpha
        rho = math.hypot(rhobar, beta)
        if not math.isfinite(rho + alpha) or rho == 0:
            raise ValueError("Nonfinite or singular LSQR iteration")
        cosine, sine = rhobar / rho, beta / rho
        rhobar = -cosine * alpha
        phi, phibar = cosine * phibar, sine * phibar
        x.add_(w, alpha=phi / rho)
        w.mul_(-sine * alpha / rho).add_(v)
        rel = abs(phibar) / beta0
        normal = alpha * abs(cosine) / anorm
        if rel <= tolerance:
            stop = "relative_residual"
            break
    return x, dict(iterations=iteration, tolerance=tolerance, stop=stop,
                   relative_residual=rel, normal_residual=normal)


@torch.no_grad()
def ilsqr(local_ppb, mask, voxel_mm, b0_direction, *, pad_mm=64., max_iter=100,
          tol=.01, streak_tol=.001, threshold=.1):
    """Estimate susceptibility in ppb, before reference subtraction.

    Supply the complete V-SHARP local field, including voxels rejected
    only by the later quality mask. The fit and output use that mask.
    local_ppb and mask share the native grid. b0_direction comprises three
    components along its axes, not scanner-space coordinates. pad_mm is the
    desired zero padding per side. tol and streak_tol control the two LSQR
    stages, each limited to max_iter. threshold limits the streaking estimate
    to |D| < threshold in Fourier space.
    """
    voxel = _validate(local_ppb, mask, voxel_mm)
    axis = tuple(float(t) for t in b0_direction)
    length = math.hypot(*axis)
    if len(axis) != 3 or not math.isfinite(length) or length == 0:
        raise ValueError("Invalid B0 direction")
    b0 = tuple(c / length for c in axis)
    if not (0 <= pad_mm < math.inf and isinstance(max_iter, int) and max_iter > 0
            and 0 < tol < 1 and 0 < streak_tol < 1 and 0 < threshold < 1/3):
        raise ValueError("Check iLSQR padding, tolerances, iterations or cone threshold")
    roi = _box(mask)
    size = mask[roi].shape
    shape = tuple(16 * (math.floor((n + 2 * pad_mm / v) / 16) + 1)
                  for n, v in zip(size, voxel))
    _guard(shape)
    pad, inner = _padding(size, shape)
    valid = F.pad(mask[roi], pad)
    # The quality mask restricts the fit. Neighbouring V-SHARP values
    # inside the box still contribute to the Laplacian and FastQSM.
    field = F.pad(local_ppb[roi], pad)
    d, k2 = _dipole(shape, voxel, b0, field)

    # Li Eq. 6. The second multiplication by D preconditions the fit.
    # The Laplacian weighting operator has a 1e6 DC entry. Add its
    # constant offset separately to preserve the small AC variations.
    dc = field.mean(dtype=torch.float64) * 1.e6
    lap = (_filter(field, k2).double() + dc).abs()
    weights = _ramp(lap, *_limits(lap[valid], .60, .999), floor=.2).float() * valid
    del lap, k2

    def normal(x):
        return _filter(weights * _filter(x, d), d)

    initial, first = _lsqr(normal, normal, _filter(field * weights, d), max_iter, tol)
    del normal, weights
    initial *= valid
    prior = _fast_qsm(field, valid, d)
    cone = (d.abs() < threshold)
    cone[0, 0, 0] = False
    del field, d
    grad = torch.stack([(torch.roll(prior, -1, i) - prior).abs() for i in range(3)])
    lower, upper = _limits(grad[:, valid], .50, .70)
    for i in range(3):
        grad[i] = _ramp(grad[i], lower, upper) * valid
    del prior

    # Li Eq. 3. P is the orthogonal projection onto the ill-conditioned
    # cone. A real-space unknown projected with P avoids complex LSQR.
    def apply(x):
        return _gradient(_filter(x, cone), grad)

    def transpose(z):
        return _filter(_adjoint(z, grad), cone)

    artifact, second = _lsqr(apply, transpose, _gradient(initial, grad),
                             max_iter, streak_tol)
    artifact = _filter(artifact, cone)
    result = torch.zeros_like(local_ppb)
    result[roi] = (initial[inner] - artifact[inner]) * valid[inner]
    if not result.isfinite().all():
        raise ValueError("Nonfinite iLSQR result")
    return result, dict(method="iLSQR", units="ppb", b0_direction=list(b0),
        voxel_mm=list(voxel), pad_mm=float(pad_mm), grid=list(shape),
        max_iter=int(max_iter), threshold=float(threshold), initial=first,
        streaking=second, valid_voxels=int(valid.sum()),
        artifact_rms_ppb=float(artifact[valid].square().mean().sqrt()))

