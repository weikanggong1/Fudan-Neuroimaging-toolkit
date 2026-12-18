"""Bright tubular structures in 3D TOF. Scores are vesselness, not probabilities."""
import itertools
import math

import numpy as np
import torch
from torch.nn import functional as F

SCALES_MM = (0.35, 0.60, 1.0, 1.6)


def _gaussian(volume, spacing, scale):
    for axis, step in enumerate(spacing):
        sigma = scale / step
        radius = int(3.5 * sigma + 0.5)
        if radius == 0:
            continue
        # Single-channel cuDNN convolutions on long stacks of very short
        # lines can spend most of the run dispatching tiny kernels. Accumulate
        # whole 3D slices on the GPU and replicate each boundary exactly.
        x = np.arange(-radius, radius + 1, dtype=float)
        weights = np.exp(-0.5 * (x / sigma)**2)
        weights /= weights.sum()
        lines = volume.movedim(axis, -1).contiguous()
        padded = F.pad(lines, (radius, radius), mode="replicate")
        result = torch.zeros_like(lines)
        for k, weight in enumerate(weights):
            result.add_(padded[..., k:k+lines.size(-1)], alpha=float(weight))
        volume = result.movedim(-1, axis)
    return volume.contiguous().view(-1)


def _frangi(signal, indices, strides, spacing, scale):
    # Scale-normalised Hessian on the bright subset of the acquisition.
    centre = signal[indices]
    diag = [(signal[indices+d] - 2 * centre + signal[indices-d]) *
            (scale / h)**2 for d, h in zip(strides, spacing)]
    off = []
    for a, b in ((0, 1), (0, 2), (1, 2)):
        i, j = strides[a], strides[b]
        off.append((signal[indices+i+j] - signal[indices+i-j] -
                    signal[indices-i+j] + signal[indices-i-j]) *
                   (scale**2 / (4 * spacing[a] * spacing[b])))
    # Real eigenvalues of a symmetric 3 x 3 matrix, including repeated roots.
    q = sum(diag) / 3
    x, y, z = [h - q for h in diag]
    u, v, w = off
    p = ((x*x + y*y + z*z + 2 * (u*u + v*v + w*w)) / 6).sqrt()
    det = x*y*z + 2*u*v*w - x*w*w - y*v*v - z*u*u
    phi = torch.acos((det / (2 * p.pow(3)).clamp_min(1e-30)).clamp(-1, 1)) / 3
    high = q + 2 * p * phi.cos()
    low = q + 2 * p * (phi + 2 * math.pi / 3).cos()
    eig = torch.stack((high, 3*q - high - low, low), dim=1)
    a, b, c = eig.gather(1, eig.abs().argsort(dim=1)).unbind(dim=1)
    ra2 = b.square() / c.square().clamp_min(1e-20)
    rb2 = a.square() / (b*c).abs().clamp_min(1e-20)
    strength = a*a + b*b + c*c
    score = torch.expm1(-2 * ra2) * torch.exp(-2 * rb2) * torch.expm1(-strength / 8)
    return torch.where((b < 0) & (c < 0), score, 0.0)


def _components(shape, indices, seeds, strides, minimum):
    # All active indices exclude the outermost faces. 13 forward offsets
    # therefore enumerate each valid edge of the 26-neighbour graph once.
    lookup = torch.full((math.prod(shape),), -1, dtype=torch.int32, device=indices.device)
    vertices = torch.arange(indices.numel(), device=indices.device)
    if not vertices.numel():
        return indices, 0
    lookup[indices] = vertices.int()
    edges = []
    for direction in itertools.product((-1, 0, 1), repeat=3):
        delta = sum(a*b for a, b in zip(direction, strides))
        if delta > 0:
            other = lookup[indices + delta]
            keep = other >= 0
            edges.append((vertices[keep], other[keep].long()))
    left, right = [torch.cat(x) for x in zip(*edges)]
    parent = vertices
    while True:
        a, b = parent[left], parent[right]
        update = parent.clone()
        update.scatter_reduce_(0, torch.maximum(a, b), torch.minimum(a, b),
                               reduce="amin", include_self=True)
        update = update[update]
        if torch.equal(update, parent):
            break
        parent = update
    sizes = torch.bincount(parent, minlength=len(parent))
    seeded = torch.zeros_like(seeds)
    seeded[parent[seeds]] = True
    accepted = seeded & (sizes >= minimum)
    return indices[accepted[parent]], int(accepted.sum())


@torch.inference_mode()
def segment_tof(raw, brain, spacing, device="cuda"):
    """Return float32 vesselness, uint8 mask and scalar QC in acquisition space."""
    spacing = tuple(map(float, spacing))
    if raw.ndim != 3 or raw.shape != brain.shape or len(spacing) != 3 or not all(
            math.isfinite(h) and h > 0 for h in spacing):
        raise ValueError("Expected matching 3D image and brain mask with positive spacing")
    vol = torch.as_tensor(np.ascontiguousarray(raw, dtype=np.float32), device=device)
    if not bool(torch.isfinite(vol).all()):
        raise ValueError("Non-finite TOF intensities")
    region = torch.as_tensor(np.ascontiguousarray(brain, dtype=bool), device=device) & (vol > 0)
    tissue = vol[region]
    if tissue.numel() < 5000:
        raise ValueError("Insufficient brain overlap, inspect registration")
    median = tissue.median()
    spread = (tissue - median).abs().median() * 1.4826
    if not float(spread) > 0:
        raise ValueError("Degenerate TOF contrast")
    z = ((vol - median) / spread).clamp_(-6, 40)
    active = region & (z >= 3)
    for axis in range(3):
        active.select(axis, 0).zero_()
        active.select(axis, -1).zero_()
    indices = torch.nonzero(active.view(-1), as_tuple=True)[0]
    strides = z.stride()
    scores = torch.zeros(indices.size(), device=device)
    for scale in SCALES_MM:
        signal = _gaussian(z, spacing, scale)
        for start in range(0, indices.numel(), 524288):
            part = slice(start, start + 524288)
            scores[part] = torch.maximum(scores[part], _frangi(
                signal, indices[part], strides, spacing, scale))
        del signal
    intensity = z.view(-1)[indices]
    weak = (scores >= 0.025) | (intensity >= 10)
    seeds = (scores >= 0.10) & (intensity >= 6)
    selected, count = _components(raw.shape, indices[weak], seeds[weak], strides,
                                  math.ceil(1.0 / math.prod(spacing)))
    response = torch.zeros_like(z)
    response.view(-1)[indices] = scores
    mask = torch.zeros_like(z, dtype=torch.uint8)
    mask.view(-1)[selected] = 1
    info = dict(median=float(median), robust_sd=float(spread), scales_mm=SCALES_MM,
                brain_positive_voxels=tissue.numel(), candidate_voxels=len(indices),
                retained_components=count, vessel_voxels=len(selected),
                vessel_mm3=len(selected) * math.prod(spacing),
                fraction_of_positive_brain=len(selected) / tissue.numel())
    return response.cpu().numpy(), mask.cpu().numpy(), info

