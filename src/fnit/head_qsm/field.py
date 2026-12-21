"""Multi-echo field estimation in image coordinates, phase in radians."""
import math

import torch
import torch.nn.functional as F

TAU = 2 * math.pi


def _wrap(x):
    return x - TAU * (x / TAU).round()


def laplacian_unwrap(phase, spacing, mask):
    """Solve the finite-difference wrapped gradient Poisson problem, then restore wraps."""
    # Use a zero-gradient extension into the FFT padding. Boundary differences
    # of the padded arrays are zero, avoiding an artificial periodic seam.
    pad = (8,) * 6
    part = (slice(8, -8),) * 3
    x = F.pad(phase, pad)
    m = F.pad(mask, pad)
    rhs = torch.zeros_like(x)
    eigen = 0.
    for i, step in enumerate(spacing):
        delta = _wrap(x.roll(-1, i) - x) * (m & m.roll(-1, i))
        rhs.add_((delta.roll(1, i) - delta) / step**2)
        freq = (torch.fft.rfftfreq if i == 2 else torch.fft.fftfreq)(x.size(i), device=x.device)
        shape = [1, 1, 1]
        shape[i] = -1
        eigen = eigen + (2 * (math.pi * freq).sin().reshape(shape) / step).square()
    eigen[0, 0, 0] = 1.
    def solve(b):
        return torch.fft.irfftn(torch.fft.rfftn(b) / eigen, s=b.shape)
    # Fixed-point correction for missing edges outside the mask (Neumann boundary).
    solution = solve(rhs)
    for _ in range(6):
        b = rhs.clone()
        for i, step in enumerate(spacing):
            ext = (solution.roll(-1, i) - solution) * ~(m & m.roll(-1, i))
            b.add_((ext.roll(1, i) - ext) / step**2)
        solution = solve(b)
    prediction = solution[part]
    offset = phase[mask] - prediction[mask]
    prediction = prediction + torch.atan2(offset.sin().sum(), offset.cos().sum())
    result = phase + TAU * ((prediction - phase) / TAU).round()
    result = result - TAU * torch.round(result[mask].median() / TAU)
    return torch.where(mask, result, 0.)


@torch.no_grad()
def mr_phase_unwrap(phase_rad, voxel_mm, *, pad_voxels=64):
    """Schofield and Zhu sin/cos Poisson solve on a zero-padded 3-D grid.

    phase_rad is one real, finite, coil-combined echo. Apply the original
    brain mask before this call if required by the acquisition. Output is
    in radians on the input grid, including the region outside the mask.
    pad_voxels is a nonnegative integer per side, in voxels, not mm.
    """
    spacing = tuple(float(v) for v in voxel_mm)
    if len(spacing) != 3 or any(not math.isfinite(v) or v <= 0 for v in spacing):
        raise ValueError("Expected three positive voxel sizes in mm")
    if not isinstance(pad_voxels, int) or isinstance(pad_voxels, bool) or pad_voxels < 0:
        raise ValueError("pad_voxels must be a nonnegative integer")
    if phase_rad.ndim != 3 or phase_rad.dtype not in (torch.float32, torch.float64):
        raise ValueError("Expected a 3-D float32 or float64 phase in radians")
    if not phase_rad.numel() or not torch.isfinite(phase_rad).all():
        raise ValueError("Expected finite nonempty phase")
    p = pad_voxels
    shape = tuple(n + 2*p + n % 2 for n in phase_rad.shape)
    if math.prod(shape) > 150_000_000:
        raise ValueError(f"Phase FFT grid {shape} exceeds the QSM memory budget")
    padding = tuple(i for n in reversed(phase_rad.shape) for i in (p, p + n % 2))
    roi = tuple(slice(p, p + n) for n in phase_rad.shape)
    # Apply zero padding in the phase domain: sin(0) = 0 and cos(0) = 1.
    phase = phase_rad.double()
    sine = F.pad(phase.sin(), padding)
    cosine = F.pad(phase.cos(), padding, value=1.)
    del phase
    k2 = 0.
    for i, (size, step) in enumerate(zip(shape, spacing)):
        freq = torch.fft.rfftfreq if i == 2 else torch.fft.fftfreq
        axis = freq(size, d=step, device=sine.device, dtype=sine.dtype)
        k2 = k2 + axis.square().reshape(tuple(-1 if j == i else 1 for j in range(3)))

    def laplace(x):
        return torch.fft.irfftn(torch.fft.rfftn(x).mul_(k2), s=shape)

    # The common factor -4*pi^2 cancels in the inverse. Double precision
    # limits amplification of round-off at low nonzero frequencies.
    rhs = laplace(sine).mul_(cosine)
    rhs.addcmul_(sine, laplace(cosine), value=-1.)
    del sine, cosine
    spec = torch.fft.rfftn(rhs)
    del rhs
    spec[0, 0, 0] = 0.
    k2[0, 0, 0] = 1.
    result = torch.fft.irfftn(spec.div_(k2), s=shape)
    return result[roi].to(phase_rad.dtype).contiguous()


def _smooth(x):
    """Separable 4-voxel Gaussian with replicated edges and a 2-sigma cut-off."""
    grid = torch.arange(-8, 9, dtype=x.dtype, device=x.device)
    g = (-.5 * (grid / 4).square()).exp()
    for i in range(3):
        pad = [0] * 6
        pad[4-2*i:6-2*i] = [8, 8]
        shape = [1] * 5
        shape[i+2] = -1
        x = F.conv3d(F.pad(x[None, None], pad, mode="replicate"),
                     (g / g.sum()).reshape(shape))[0, 0]
    return x


def _combine(magnitude, phase, tes, mask, spacing):
    """MCPC-3D-S offset from echoes 1 and 2, per-echo channel sensitivities."""
    if magnitude.ndim == 4:
        magnitude = magnitude.unsqueeze(-1)
        phase = phase.unsqueeze(-1)

    def channel(j, c):
        return torch.polar(magnitude[..., j, c], phase[..., j, c])

    n = magnitude.shape[-1]
    cross = sum(channel(1, c) * channel(0, c).conj() for c in range(n))
    delta = laplacian_unwrap(cross.angle(), spacing, mask)
    predicted = delta * (tes[0] / (tes[1] - tes[0]))
    del cross
    combined = [0.] * len(tes)
    for c in range(n):
        intercept = channel(0, c) * torch.polar(torch.ones_like(predicted), -predicted)
        correction = torch.complex(_smooth(intercept.real), -_smooth(intercept.imag))
        correction /= correction.abs().clamp_min(1e-12)
        for j in range(len(tes)):
            combined[j] = combined[j] + channel(j, c) * correction * magnitude[..., j, c]
    return [torch.where(mask, s.angle(), 0.) for s in combined], delta


def _quality_filter(mask, spacing, legacy_ge=False):
    """Local circular resultant length, normalized by the sampled brain volume.

    Bin the 0.1 mm sphere directly into voxel offsets. Retain the half-bin
    placement of the Oxford reliability kernel on padded even image grids.
    """
    steps = (8, 8, 30) if legacy_ge else tuple(max(1, math.floor(10*v+.5)) for v in spacing)
    size = tuple(n + (-n) % b for n, b in zip(mask.shape, steps))
    if legacy_ge:
        size = (*mask.shape[:2], mask.shape[2]+4)
    if math.prod(size) > 150_000_000:
        raise ValueError("Check grid size or voxel dimensions for phase quality")
    pad = tuple(z for n, p in zip(reversed(mask.shape), reversed(size)) for z in (0, p-n))
    part = tuple(slice(n) for n in mask.shape)
    # Only the small sphere needs subvoxel resolution.
    axis = torch.arange(-20, 21)
    xyz = torch.nonzero(axis[:, None, None]**2 + axis[None, :, None]**2 + axis**2 <= 400) - 20
    indices = []
    for j, (b, p) in enumerate(zip(steps, size)):
        if legacy_ge:
            scale = (1, 1, 30)[j]
        else:
            scale = max(1, math.floor(b/steps[0]+.5))
        shift = ((p * scale)//2) % b
        indices.append(((xyz[:, j]+shift) // b) % p)
    linear = (indices[0]*size[1]+indices[1])*size[2]+indices[2]
    idx, count = linear.unique(return_counts=True)
    kernel = torch.zeros(size, dtype=torch.float32, device=mask.device)
    kernel.flatten()[idx.to(mask.device)] = count.to(kernel)
    transfer = torch.fft.rfftn(kernel)

    def convolve(x):
        return torch.fft.irfftn(torch.fft.rfftn(F.pad(x * mask, pad)) * transfer, s=size)[part]
    denominator = convolve(mask.float()).clamp_min(1)

    def measure(p):
        length = torch.hypot(convolve(p.sin()), convolve(p.cos()))
        return torch.where(mask, length / denominator, 1.)
    return measure


def _connected_labels(mask, *, volume=False):
    """Connected labels on ZXY arrays, zero outside the input mask.

    The 2-D pass has 8 neighbours per slice. The volume pass has 26.
    Integer neighbourhood maxima avoid the size limit of float32 labels.
    """
    def neighbourhood(labels):
        # Separable 3x3 or 3x3x3 maximum, without joining opposite faces.
        for axis in range(0 if volume else 1, 3):
            plane = labels.movedim(axis, 0)
            updated = labels.clone()
            target = updated.movedim(axis, 0)
            torch.maximum(plane[1:], plane[:-1], out=target[1:])
            torch.maximum(target[:-1], plane[1:], out=target[:-1])
            labels = updated
        return labels

    size = mask.numel()
    if size >= 2**31 - 1:
        raise ValueError("Grid too large for 32-bit connected labels")
    ids = torch.arange(1, size + 1, dtype=torch.int32, device=mask.device)
    links = neighbourhood(ids.view_as(mask) * mask) * mask
    parent = torch.nn.functional.pad(links.flatten(), (1, 0))
    del ids, links
    # Start with paths of up to 256 steps. Longer paths keep compressing
    # on subsequent passes until every adjacent foreground pair agrees.
    for _ in range(8):
        parent = torch.index_select(parent, 0, parent)
    while True:
        labels = parent[1:].view_as(mask)
        larger = neighbourhood(labels)
        edges = ((larger > labels) & mask).flatten().nonzero().flatten()
        if not edges.numel():
            return labels
        src = torch.index_select(labels.flatten(), 0, edges)
        dst = torch.index_select(larger.flatten(), 0, edges)
        # Every link goes to a larger label inside the same component.
        # Preserve existing links even when an endpoint is not yet a root.
        parent.scatter_reduce_(0, src.long(), dst, reduce="amax", include_self=True)
        del src, dst, edges, labels, larger
        for _ in range(4):
            parent = torch.index_select(parent, 0, parent)


def _components(mask, foreground, background):
    """Retain large 8-connected regions per slice, then fill 3-D holes."""
    def keep(x, minimum):
        labels = _connected_labels(x).flatten()
        counts = torch.zeros(x.numel() + 1, dtype=torch.int32, device=x.device)
        counts.scatter_add_(0, labels.long(), x.flatten().int())
        return torch.index_select(counts, 0, labels).view_as(x) >= minimum

    slices = mask.permute(2, 0, 1).contiguous()
    cleaned = ~keep(~keep(slices, foreground), background)
    labels = _connected_labels(~cleaned, volume=True)
    faces = torch.cat([labels.select(i, j).flatten() for i in range(3) for j in (0, -1)])
    outside = torch.zeros(mask.numel() + 1, dtype=torch.bool, device=mask.device)
    outside.index_fill_(0, faces.long(), True)
    outside[0] = False
    filled = ~torch.index_select(outside, 0, labels.flatten())
    return filled.view_as(labels).permute(1, 2, 0)


def _anchor(magnitude, phase, te, spacing, mask, first):
    """Estimate the short-baseline phase from matched adjacent echo intervals."""
    dt = te[1] - te[0]
    if len(te) == 2 or any(abs(y-x-dt) > max(1e-7, dt*1e-4) for x, y in zip(te, te[1:])):
        return first / dt, "first_pair"
    phasor = 0.
    for i in range(len(te)-1):
        z = torch.polar(magnitude[..., i]*magnitude[..., i+1], phase[i+1]-phase[i])
        phasor = phasor + z
    return laplacian_unwrap(phasor.angle(), spacing, mask) / dt, "adjacent_pairs"


def _coherence(x):
    def avg(t):
        return F.avg_pool3d(t[None, None], 3, 1, 1, count_include_pad=False)[0, 0]
    return (avg(x.cos()).square() + avg(x.sin()).square()).sqrt()


@torch.no_grad()
def field_estimate(magnitude, phase_rad, mask, echo_times_s, voxel_mm, frequency_hz,
                   phase_sign, readout="monopolar", *, ge_three_echo=False):
    """Return relative field (ppb), phase-reliable mask and QC."""
    field, reliable, qc, _ = _estimate(magnitude, phase_rad, mask, echo_times_s, voxel_mm,
                                      frequency_hz, phase_sign, readout, ge_three_echo)
    return field, reliable, qc


def _estimate(magnitude, phase_rad, mask, echo_times_s, voxel_mm, frequency_hz,
              phase_sign, readout, ge_three_echo):
    if len(voxel_mm) != 3 or any(not math.isfinite(t) or t <= 0 for t in voxel_mm):
        raise ValueError("Use three positive voxel sizes in mm")
    te = tuple(map(float, echo_times_s))
    if not (len(te) >= 2 and 0 < te[0] < te[-1] < 1 and all(x<y for x,y in zip(te,te[1:]))):
        raise ValueError("Use increasing positive echo times in seconds")
    if (magnitude.ndim not in (4,5) or magnitude.shape != phase_rad.shape
            or magnitude.shape[:3] != mask.shape or magnitude.shape[3] != len(te)
            or mask.dtype != torch.bool or not mask.any()):
        raise ValueError("Use matched XYZ echo [channel] data with a 3D brain mask")
    if phase_sign not in (-1,1) or isinstance(phase_sign,bool) or not 1e6 < frequency_hz < 1e9:
        raise ValueError("Confirm QSMPhaseSign (+1/-1) and proton frequency (Hz)")
    if readout not in ("monopolar", "bipolar-corrected"):
        raise ValueError("Bipolar readout needs odd/even phase offset correction before reconstruction")
    if (not phase_rad.isfinite().all() or not magnitude.isfinite().all() or (magnitude<0).any()
            or phase_rad.abs().max() > TAU+.01):
        raise ValueError("Check magnitude and wrapped phase in radians")
    mask = mask & magnitude.select(3, 0).reshape(*mask.shape,-1).gt(0).any(-1)
    if not mask.any():
        raise ValueError("Missing first-echo signal")
    dual = len(te) == 2
    if ge_three_echo:
        if magnitude.ndim != 4 or len(te) != 3:
            raise ValueError("GE linear fit requires three coil-combined echoes")
        echoes = [phase_rad[..., i] for i in range(3)]
        delta = laplacian_unwrap(_wrap(echoes[1]-echoes[0]), voxel_mm, mask)
    else:
        echoes, delta = _combine(magnitude, phase_rad, te, mask, voxel_mm)
    mag = magnitude if magnitude.ndim == 4 else magnitude.norm(dim=-1)
    if dual:
        anchor = "spatial_laplacian"
    else:
        slope, anchor = _anchor(mag, echoes, te, voxel_mm, mask, delta)
    del delta
    coarse, reliable = mask.clone(), mask.clone()
    counts = []
    if dual or ge_three_echo:
        quality = _quality_filter(mask, voxel_mm, legacy_ge=ge_three_echo)
        lower, upper = ((.6, .5), (.7, .6)) if dual else ((.7, .6, .45), (.7, .7, .55))
        for p, lo, hi in zip(echoes, lower, upper):
            quality_map = quality(p)
            coarse &= quality_map >= lo
            reliable &= quality_map >= hi
            counts.append(int((mask & (quality_map >= hi)).sum()))
        if mask.shape[0] * mask.shape[1] >= 300:
            # A filled internal hole is part of the support for V-SHARP.
            # Intersecting it again here erodes its entire neighbourhood.
            coarse = _components(coarse, 300, 50)
    else:
        for j, p in enumerate(echoes):
            good = _coherence(p) >= (.7 if j == 0 else .6)
            counts.append(int((mask & good).sum()))
            reliable &= good
        core = F.avg_pool3d(mask.float()[None, None], 5, 1, 2)[0, 0] > .999
        coarse &= core | reliable

    # Resolve integer cycles using the same short-baseline prediction at
    # every echo, even where a wrong 2*pi jump is locally smooth.
    def nearest(p, predicted):
        return predicted + _wrap(p-predicted)

    weights = None
    if ge_three_echo:
        # A free intercept absorbs the receive phase. TE is in seconds.
        centre = sum(te) / len(te)
        denominator = sum((t-centre)**2 for t in te)
        coefficients = [(t-centre)/denominator for t in te]
        omega = sum(c*nearest(p-echoes[0], slope*(t-te[0]))
                    for p, t, c in zip(echoes, te, coefficients))
        # At equal spacing the free-intercept slope is determined by
        # the first and last phase. Choose only its integer cycle, using
        # nearby supported slopes to disambiguate isolated wrap errors.
        if anchor == "adjacent_pairs":
            valid = mask & coarse
            def mean(x):
                return F.avg_pool3d(x[None, None], 3, 1, 1)[0, 0]
            coverage = mean(valid.float())
            spatial = mean(omega * valid) / coverage.clamp_min(1./27)
            period = TAU / (te[-1]-te[0])
            jumps = torch.where(valid & (coverage >= .5), ((omega-spatial)/period).round(), 0.)
            omega = omega - period*jumps
        estimator = "linear_with_intercept"
    elif dual:
        # Combine phases first and divide by the corresponding effective TE.
        w = [t * math.exp(-t/.040) for t in te]
        weights = [v/sum(w) for v in w]
        # If both corrected phases stay in the central half circle there
        # is no wrap to resolve. Avoid a padding-induced bias for small fields.
        if all(p.abs().amax() < math.pi/2 for p in echoes):
            anchor = "unwrapped_range"
            omega = sum(v*p for p, v in zip(echoes, w))
        else:
            omega = sum(v*mr_phase_unwrap(p, voxel_mm) for p, v in zip(echoes, w))
        omega /= sum(v*t for v, t in zip(w, te))
        estimator = "phase_over_effective_te"
    else:
        # Multi-echo extension. Phase variance is proportional to 1/M^2.
        numerator, denominator = 0., 0.
        for j, (p, t) in enumerate(zip(echoes, te)):
            weight = mag[..., j].square() * t
            numerator = numerator + weight * nearest(p, slope*t)
            denominator = denominator + weight * t
        omega = numerator / denominator.clamp_min(1e-20)
        estimator = "magnitude_squared_slope"

    support = mask | coarse if dual else mask
    field = torch.where(support, omega * (phase_sign*1e9/(TAU*frequency_hz)), 0.)
    qc = dict(phase_counts=counts, mask_count=int(mask.sum()), estimator=estimator,
              anchor=anchor, pre_vsharp_voxels=int(coarse.sum()),
              channels=1 if magnitude.ndim == 4 else magnitude.shape[-1],
              weights=weights, echo_times_s=te, phase_sign=phase_sign, readout=readout,
              frequency_hz=frequency_hz)
    if ge_three_echo:
        qc["quality_bins_mm"] = [.8, .8, 3.]
        if anchor == "adjacent_pairs":
            qc["spatial_cycle_corrections"] = int(jumps.count_nonzero())
    return field, reliable, qc, coarse
