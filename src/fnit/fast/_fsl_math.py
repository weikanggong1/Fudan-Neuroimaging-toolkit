"""Scalar C math for the ordered FAST CPU path.

Torch's vector exp/log can differ by one float32 ULP from expf/logf.
Those differences can change FAST's discrete partial-volume grid choice.
The ordered paths use host libm for precision-sensitive FP32 decisions,
including when the spatial updates run on CUDA. No FSL executable or shared
library from FSL is loaded.
"""

import torch


def _evaluate_cpu(tensor, logarithm):
    if tensor.dtype not in (torch.float32, torch.float64):
        raise TypeError("FAST ordered CPU math requires float32 or float64")
    if tensor.requires_grad:
        raise ValueError("FAST ordered CPU math is an inference-only operation")
    values = tensor.contiguous().numpy().reshape(-1)
    from ._fsl_cpu import evaluate32, evaluate64

    function = evaluate32 if tensor.dtype == torch.float32 else evaluate64
    output = function(values, logarithm)
    return torch.from_numpy(output.reshape(tensor.shape))


def exp(tensor):
    if tensor.is_cuda:
        return torch.exp(tensor)
    return _evaluate_cpu(tensor, False)


def log(tensor):
    if tensor.is_cuda:
        return torch.log(tensor)
    return _evaluate_cpu(tensor, True)


def ordered_expf(values):
    """Evaluate the C float overload, including its rounding at half-ULPs.

    A double exponential rounded afterwards can differ by one FP32 step.
    Returning to the input device keeps the spatial and classification
    operations independent of the scalar math backend.
    """
    if values.dtype != torch.float32:
        raise TypeError("ordered_expf requires float32")
    return exp(values.cpu()).to(values.device)


def ordered_logf(values):
    """Match logf at the variance grid used for the final PVE search."""
    if values.dtype != torch.float32:
        raise TypeError("ordered_logf requires float32")
    return log(values.cpu()).to(values.device)
