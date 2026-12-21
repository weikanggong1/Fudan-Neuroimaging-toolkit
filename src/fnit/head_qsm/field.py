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


def _smooth(x, spacing, sigma=2.0):
    for i, step in enumerate(spacing):
        radius = math.ceil(2.5 * sigma / step)
        g = torch.arange(-radius, radius+1, device=x.device).mul(step / sigma)
        g = (-.5 * g.square()).exp()
        pad = [0, 0, 0]
        pad[i] = radius
        shape = [1, 1, 1, 1, 1]
        shape[i+2] = -1
        x = F.conv3d(x[None, None], (g / g.sum()).reshape(shape), padding=pad)[0, 0]
    return x


def _combine(magnitude, phase, tes, mask, spacing):
    """MCPC-3D-S style phase-offset removal. First two echoes define the phase slope."""
    # Input X,Y,Z,E or X,Y,Z,E,C. Avoid building the entire complex channel stack.
    if magnitude.ndim == 4:
        magnitude = magnitude.unsqueeze(-1)
        phase = phase.unsqueeze(-1)
    def channel(j, c):
        return torch.polar(magnitude[..., j, c], phase[..., j, c])
    n = magnitude.shape[-1]
    cross = sum(channel(1,c) * channel(0,c).conj() for c in range(n))
    delta = laplacian_unwrap(cross.angle(), spacing, mask)
    predicted = delta * (tes[0] / (tes[1]-tes[0]))
    del cross
    # Fit receive/transmit phase offsets only, keeping tissue phase unsmoothed.
    combined = [0.] * len(tes)
    for c in range(n):
        first = channel(0, c)
        intercept = first * torch.polar(mask.float(), -predicted)
        correction = torch.complex(_smooth(intercept.real, spacing),
                                   -_smooth(intercept.imag, spacing))
        correction /= correction.abs().clamp_min(1e-12)
        for j in range(len(tes)):
            combined[j] = combined[j] + channel(j,c) * correction * magnitude[...,0,c]
    return [s.angle() for s in combined], delta


def _coherence(x):
    def avg(t):
        return F.avg_pool3d(t[None,None], 3, 1, 1, count_include_pad=False)[0,0]
    return (avg(x.cos()).square() + avg(x.sin()).square()).sqrt()


@torch.no_grad()
def field_estimate(magnitude, phase_rad, mask, echo_times_s, voxel_mm, frequency_hz,
                   phase_sign, readout="monopolar"):
    """Return relative field (ppb), phase-reliable mask and QC."""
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
    echoes, delta = _combine(magnitude, phase_rad, te, mask, voxel_mm)
    weights = [t * math.exp(-t/.040) for t in te]
    reference = delta / (te[1] - te[0])
    weighted = torch.zeros_like(delta)
    reliable = mask.clone()
    counts = []
    for j,(p,t,w) in enumerate(zip(echoes,te,weights)):
        good = _coherence(p) >= (.7 if j==0 else .6)
        counts.append(int((mask & good).sum()))
        reliable &= good
        u = laplacian_unwrap(p, voxel_mm, mask)
        # Lock each spatial solution to the first baseline. Reject inconsistent wraps.
        u -= TAU * ((u - reference*t)[mask].median() / TAU).round()
        # Use the temporal anchor only for discordant wraps on low-coherence edges.
        u = torch.where(good, u, u - TAU * ((u - reference*t) / TAU).round())
        weighted.add_(u, alpha=w/t)
    field = weighted * (phase_sign*1e9/(TAU*frequency_hz*sum(weights)))
    return field, reliable, dict(phase_counts=counts, mask_count=int(mask.sum()),
        channels=1 if magnitude.ndim==4 else magnitude.shape[-1],
        weights=[x/sum(weights) for x in weights], echo_times_s=te,
        phase_sign=phase_sign, readout=readout, frequency_hz=frequency_hz)
