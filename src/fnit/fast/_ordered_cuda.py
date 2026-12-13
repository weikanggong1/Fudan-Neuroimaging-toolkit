"""Compact ordered T1 estimation. Only included voxels enter EM and MRF."""

import math

import numpy as np
import torch

from . import algorithm as alg
from ._cuda_icm import ordered_icm
from ._cuda_pve import mixel_probabilities, partial_volumes
from ._cuda_random import random_raw_cuda
from ._fsl_scan import blur, tl, triton

if triton is not None:
    from triton.language.extra.cuda import libdevice

    @triton.jit
    def _update(
        Previous, Frozen, Result, Energy, Neighbours, Weights, Changed, N, BETA, BLOCK: tl.constexpr
    ):
        i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        use = i < N
        s0 = tl.full((BLOCK,), 0.0, tl.float64)
        s1 = tl.full((BLOCK,), 0.0, tl.float64)
        s2 = tl.full((BLOCK,), 0.0, tl.float64)
        for k in tl.static_range(18):
            j = tl.load(Neighbours + k * N + i, use, N)
            w = tl.load(Weights + k)
            if k < 9:
                a = tl.load(Previous + j)
                b = tl.load(Previous + (N + 1) + j)
                c = tl.load(Previous + 2 * (N + 1) + j)
            else:
                a = tl.load(Frozen + j)
                b = tl.load(Frozen + (N + 1) + j)
                c = tl.load(Frozen + 2 * (N + 1) + j)
            s0 += a.to(tl.float64) * w
            s1 += b.to(tl.float64) * w
            s2 += c.to(tl.float64) * w
        p0 = libdevice.exp(BETA * s0 - tl.load(Energy + i, use, 0.0).to(tl.float64)).to(tl.float32)
        p1 = libdevice.exp(BETA * s1 - tl.load(Energy + N + i, use, 0.0).to(tl.float64)).to(tl.float32)
        p2 = libdevice.exp(BETA * s2 - tl.load(Energy + 2 * N + i, use, 0.0).to(tl.float64)).to(
            tl.float32
        )
        total = p0.to(tl.float64) + p1.to(tl.float64) + p2.to(tl.float64)
        u = tl.where(total > 0, p0.to(tl.float64) / total, 0.0).to(tl.float32)
        v = tl.where(total > 0, p1.to(tl.float64) / total, 0.0).to(tl.float32)
        w2 = tl.where(total > 0, p2.to(tl.float64) / total, 0.0).to(tl.float32)
        tl.store(Result + i, u, use)
        tl.store(Result + N + 1 + i, v, use)
        tl.store(Result + 2 * (N + 1) + i, w2, use)
        delta = (
            (u != tl.load(Previous + i, use, 0.0))
            | (v != tl.load(Previous + N + 1 + i, use, 0.0))
            | (w2 != tl.load(Previous + 2 * (N + 1) + i, use, 0.0))
        )
        tl.store(Changed + tl.program_id(0), tl.max((use & delta).to(tl.int32), 0))


def _edges(mask, xyz, voxel_size):
    # Reserve index N for zero background. Order inside each half is z, y, x.
    x, y, z = xyz
    _, ny, nz = (n + 2 for n in mask.shape)
    ptr = ((x + 1) * ny + y + 1) * nz + z + 1
    lut = torch.full((mask.shape[0] + 2, ny, nz), x.numel(), device=x.device, dtype=torch.int32).view(
        -1
    )
    lut[ptr] = torch.arange(x.numel(), device=x.device, dtype=torch.int32)
    offsets = [
        (i, j, k)
        for k in (-1, 0, 1)
        for j in (-1, 0, 1)
        for i in (-1, 0, 1)
        if abs(i) + abs(j) + abs(k) in (1, 2)
    ]
    weights = [
        np.float32(1 / math.sqrt(sum((a * b) ** 2 for a, b in zip(offset, voxel_size))))
        for offset in offsets
    ]
    neighbours = torch.stack([lut[ptr + ((i * ny) + j) * nz + k] for i, j, k in offsets])
    return neighbours, torch.tensor(weights, dtype=torch.float64, device=x.device)


def _sweep(initial, energy, edges, beta, count, limit):
    """Solve each triangular scan exactly, holding successors fixed."""
    n = initial.shape[1]
    grid = (triton.cdiv(n, 128),)
    changed = torch.empty(grid, device=energy.device, dtype=torch.int32)
    frozen = torch.nn.functional.pad(initial, (0, 1)).contiguous()
    buffers = [torch.zeros_like(frozen), torch.zeros_like(frozen)]
    # Nine predecessors read the last parallel pass. The nine successors
    # stay frozen for the entire ordered sweep. No approximate early exit:
    # either all stored FP32 values match or we traverse the DAG depth.
    for _ in range(count):
        current = frozen
        for step in range(limit):
            target = buffers[step % 2]
            _update[grid](
                current,
                frozen,
                target,
                energy,
                *edges,
                changed,
                n,
                float(np.float32(beta)),
                128,
                enable_fp_fusion=False,
            )
            current = target
            if step % 4 == 3 and not bool(changed.any()):
                break
        buffers[step % 2] = frozen
        frozen = current
    return frozen[:, :n]


def _moments(x, p):
    total = p.sum(1, dtype=torch.float64)
    weighted = p * x
    mu = (weighted.sum(1, dtype=torch.float64) / total).float()
    var = ((weighted * x).sum(1, dtype=torch.float64) / total - (mu * mu).double()).float()
    if not (torch.isfinite(mu) & torch.isfinite(var) & (var > 0)).all():
        raise RuntimeError("FAST encountered a non-positive class variance")
    return mu, var


def _energy(x, mu, var):
    return alg._fsl_energy(x.view(-1, 1, 1), mu, var).reshape(3, -1)


def segment(original, mask, voxel_size, config):
    # Use the same z/y/x order as the original random stream.
    shape = mask.shape
    if math.prod(size + 2 for size in shape) >= 2**31:
        raise ValueError("FAST compact index exceeds int32 capacity")
    X, Y, Z = shape
    xyz = torch.nonzero(mask.permute(2, 1, 0).contiguous(), as_tuple=True)[::-1]
    x, y, z = [t.int() for t in xyz]
    n = x.numel()
    if 18 * n >= 2**31:
        raise ValueError("FAST compact neighbourhood exceeds int32 capacity")
    ids = ((x * Y) + y) * Z + z
    samples = original.contiguous().view(-1)[ids]
    data = (samples.double() + 1.0).log().float()
    ordered = data.sort().values
    mu = torch.stack([ordered[int(n * f)] for f in (0.25, 0.5, 0.75)])
    if not (mu[1:] > mu[:-1]).all():
        raise ValueError("input does not contain three separable intensity ranges")
    labels = (data - mu[:, None]).square().argmin(0)
    p = (labels[None] == torch.arange(3, device=data.device)[:, None]).float()
    for _ in range(config.init_iterations + config.fixed_iterations):
        mu, var = _moments(data, p)
        prob = (-_energy(data, mu, var).double()).exp().float()
        total = prob[0] + prob[1] + prob[2]
        p = torch.where(total > 0, prob / total, 0.0)
    if config.init_iterations + config.fixed_iterations == 0:
        mu, var = _moments(data, p)

    def expand(values, fill=0):
        dense = values.new_full((*values.shape[:-1], mask.numel()), fill)
        dense[..., ids] = values
        return dense.view(*values.shape[:-1], *shape)

    loops = config.bias_iterations + config.fixed_iterations
    limit = 1 + (X - 1) + 2 * (Y - 1) + 3 * (Z - 1)
    edges = _edges(mask, (x, y, z), voxel_size)
    if loops:
        raw = random_raw_cuda(n * 3 * loops, data.device).view(loops, n, 3)
    kernels = alg._fsl_bias_kernels(config, voxel_size, data.device)

    def update_bias():
        precision = p / var[:, None]
        num = precision * (data - mu[:, None])

        def smooth(v):
            return blur(expand(v[0] + v[1] + v[2]), kernels).view(-1)[ids]

        bias = smooth(num) / smooth(precision)
        return bias - bias.mean(dtype=torch.float64).float()

    bias = update_bias() if config.bias_fwhm_mm > 0 else torch.zeros_like(data)
    corrected = data - bias
    for i in range(loops):
        rnd = raw[i].float() * (2.0**-31)
        total = rnd[:, 0] + rnd[:, 1] + rnd[:, 2]
        initial = torch.where(total > 0, rnd.T / total, 0.0).contiguous()
        # FAST switches to the final MRF weight *after* the first fixed pass.
        beta = config.init_mrf if i <= config.bias_iterations else config.mrf
        p = _sweep(
            initial, _energy(corrected, mu, var), edges, beta, config.mean_field_iterations, limit
        )
        if i < config.bias_iterations and config.bias_fwhm_mm > 0:
            bias = update_bias()
            corrected = data - bias
        mu, var = _moments(corrected, p)
    order = torch.argsort(mu, stable=True)
    p = p[order]
    hard = expand(p.argmax(0) + 1)
    linear = corrected.exp()
    means, variances = _moments(linear, p)
    # The same foreground graph supplies ordered updates to the mixel pass.
    evidence = mixel_probabilities(linear, means, variances)
    mixel = ordered_icm(evidence, edges, config.mixel_mrf, limit)
    fractions = alg._fsl_fractions(config.pve_steps, device=data.device)
    pve = partial_volumes(linear, means, variances, mixel, fractions)
    correction = (-bias).exp()
    restored = samples * correction
    field = 1.0 / correction
    if not all(torch.isfinite(t).all() for t in (field, restored, pve)):
        raise RuntimeError("segmentation produced non-finite values")
    return alg.FASTTensorResult(
        expand(pve),
        hard,
        expand(pve.argmax(0) + 1),
        expand(mixel.long()),
        expand(field, 1),
        expand(restored),
        means,
        variances,
    )
