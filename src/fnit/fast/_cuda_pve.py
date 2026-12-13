"""Fused CUDA partial-volume inference with FAST4's original summation order."""

import math

import numpy as np
import torch

from ._fsl_math import ordered_logf
from ._fsl_scan import libdevice, tl, triton

if triton is not None:

    @triton.jit
    def _evidence(V, Mean, Var, Scale, Out, N, Steps, BLOCK: tl.constexpr):
        lane = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        c = tl.program_id(1)
        valid = lane < N
        mixed = tl.full((BLOCK,), 0.0, tl.float32)
        x = tl.load(V + lane, valid, 0.0)
        d = (x - tl.load(Mean + c)).to(tl.float64)
        variance = tl.load(Var + c).to(tl.float64)
        e = tl.load(Scale + c) + (0.5 * d * d / variance).to(tl.float32)
        pure = libdevice.exp(-e.to(tl.float64)).to(tl.float32)
        step = tl.full((), 0.01, tl.float64)
        for j in range(Steps):
            entry = 3 + c * Steps + j
            d = (x - tl.load(Mean + entry)).to(tl.float64)
            variance = tl.load(Var + entry).to(tl.float64)
            e = tl.load(Scale + entry) + (0.5 * d * d / variance).to(tl.float32)
            mixed = (mixed.to(tl.float64) + libdevice.exp(-e.to(tl.float64)) * step).to(tl.float32)
        tl.store(Out + c * N + lane, pure, valid)
        tl.store(Out + (3 + c) * N + lane, mixed, valid)

    @triton.jit
    def _partial(V, Label, Fraction, Mean, Var, LogVar, Out, N, Steps, BLOCK: tl.constexpr):
        lane = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        valid = lane < N
        label = tl.load(Label + lane, valid, 0).to(tl.int32)
        mixed = valid & (label >= 3)
        minimum = tl.full((BLOCK,), 1e13, tl.float32)
        best = tl.full((BLOCK,), 0.0, tl.float32)
        if tl.sum(mixed.to(tl.int32), 0) != 0:
            x = tl.load(V + lane, mixed, 0.0)
            offset = tl.where(mixed, (label - 3) * Steps, 0)
            for j in range(Steps):
                index = offset + j
                d = x - tl.load(Mean + index)
                q = tl.div_rn(d * d, tl.load(Var + index))
                e = 0.5 * (q + tl.load(LogVar + index))
                update = e < minimum
                best = tl.where(update, tl.load(Fraction + j), best)
                minimum = tl.where(update, e, minimum)
        right = tl.where(minimum < 1e13, 1.0 - best, 0.0)
        a = tl.where(label == 0, 1.0, tl.where((label == 3) | (label == 4), best, 0.0))
        b = tl.where(label == 1, 1.0, tl.where(label == 3, right, tl.where(label == 5, best, 0.0)))
        c = tl.where(label == 2, 1.0, tl.where((label == 4) | (label == 5), right, 0.0))
        tl.store(Out + lane, a, valid)
        tl.store(Out + N + lane, b, valid)
        tl.store(Out + 2 * N + lane, c, valid)


def mixel_probabilities(values, means, variances):
    from .algorithm import _fsl_fractions, _fsl_pair_parameters

    fractions = _fsl_fractions(100, device=values.device)
    mu, var = _fsl_pair_parameters(fractions, means, variances)
    mu = torch.cat((means, mu.flatten()))
    var = torch.cat((variances, var.flatten()))
    scale = torch.log(torch.sqrt(2.0 * float(np.float32(math.pi)) * var.double())).float()
    out = values.new_empty((6, *values.shape))
    with torch.cuda.device(values.device):
        _evidence[(triton.cdiv(values.numel(), 128), 3)](
            values.contiguous(),
            mu,
            var,
            scale,
            out,
            values.numel(),
            fractions.numel(),
            128,
            num_warps=4,
            enable_fp_fusion=False,
        )
    return out


def partial_volumes(values, means, variances, mixel, fractions):
    from .algorithm import _fsl_pair_parameters

    mu, var = _fsl_pair_parameters(fractions, means, variances)
    out = values.new_empty((3, *values.shape))
    with torch.cuda.device(values.device):
        _partial[(triton.cdiv(values.numel(), 128),)](
            values.contiguous(),
            mixel.contiguous(),
            fractions.contiguous(),
            mu,
            var,
            ordered_logf(var),
            out,
            values.numel(),
            fractions.numel(),
            128,
            num_warps=4,
            enable_fp_fusion=False,
        )
    return out
