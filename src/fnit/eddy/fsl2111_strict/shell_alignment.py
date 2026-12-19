from __future__ import annotations

import math
import numpy as np
import torch
import torch.nn.functional as F
from scipy.optimize import minimize

from ...flirt.core import _robust_limits
from .geometry import movepar_to_matrix, matrix_to_movepar
from .spline import _pad_cubic_coefficients, fsl_cubic_coefficients, sample_cubic_periodic_fast, valid_mask
from .warp import _rigid_constants, _rigid_inverse_grid, _rigid_forward_grid
from ._replay import Replay


def _linear_sample(volume: torch.Tensor, coords: torch.Tensor) -> torch.Tensor:
    shape=volume.shape
    grid=torch.stack(tuple(2*coords[j]/(shape[j]-1)-1 for j in (2,1,0)),-1)
    return F.grid_sample(volume[None,None],grid[None],mode='bilinear',
                         padding_mode='zeros',align_corners=True)[0,0]


def _soft_histogram(x, y, w, arange, brange, bins):
    if (x.is_cuda and torch.version.cuda is not None and bins == 256
            and 0 < x.numel() < 2**31 and not torch.are_deterministic_algorithms_enabled()
            and all(t.dtype == torch.float32 and not t.requires_grad
                    and t.is_contiguous() for t in (x, y, w))):
        try:
            from ._histogram_cuda import soft_histogram
        except ImportError:
            pass
        else:
            return soft_histogram(x, y, w, arange, brange, bins)
    return _torch_histogram(x, y, w, arange, brange, bins)


def _torch_histogram(x, y, w, arange, brange, bins):
    def soft_index(v, bounds):
        t=(v-bounds[0])*(bins/(bounds[1]-bounds[0]))
        low=t<=0.5; high=t>=bins-0.5
        t=t.clamp(0.5,bins-0.5)-0.5
        i=torch.floor(t).long().clamp(max=bins-1)
        r=t-i
        return torch.where(low,0,torch.where(high,bins-1,i)),torch.where(low|high,0,r)
    ix,rx=soft_index(x,arange); iy,ry=soft_index(y,brange)
    hist=torch.zeros(bins*bins,device=x.device,dtype=torch.float64)
    for dx,wx in ((0,1-rx),(1,rx)):
        for dy,wy in ((0,1-ry),(1,ry)):
            jx=(ix+dx).clamp(max=bins-1); jy=(iy+dy).clamp(max=bins-1)
            hist.scatter_add_(0,jy*bins+jx,(w*wx*wy).to(torch.float64))
    return hist


def _soft_mi(a: torch.Tensor, b: torch.Tensor, weights: torch.Tensor,
             arange: tuple[float, float], brange: tuple[float, float], bins: int = 256) -> torch.Tensor:
    """Compute weighted mutual information over fractional mask overlap."""
    # Fixed-size reductions allow sampling, histogram and entropy in one graph.
    # Zero weights do not contribute to either the mass or the histogram.
    w = weights.flatten().clamp_min(0)
    hist = _soft_histogram(a.flatten(), b.flatten(), w, arange, brange, bins)
    mass = w.sum(dtype=torch.float64)
    joint = hist.view(bins, bins) / mass.clamp_min(torch.finfo(hist.dtype).tiny)
    entropy = torch.special.entr
    mi = entropy(joint.sum(0)).sum() + entropy(joint.sum(1)).sum() - entropy(joint).sum()
    return torch.where(torch.count_nonzero(w) >= 1000, mi, 0.0)


def register_shell_mean(ref: torch.Tensor, moving: torch.Tensor, mask: torch.Tensor,
                        voxel_sizes, *, step=1.0):
    """Fit each shell independently to b0 using a physical-unit initial simplex."""
    from .geometry import identity_grid

    # Match NEWIMAGE's iterated histogram limits, including background outliers.
    rr, mr = _robust_limits(ref), _robust_limits(moving)
    if rr[0] >= rr[1] or mr[0] >= mr[1]:
        return ref.new_zeros(6)
    grid = identity_grid(ref.shape, ref.device, ref.dtype)
    constants = _rigid_constants(grid, voxel_sizes)
    soft_mask = mask.to(ref.dtype).contiguous()
    # EDDY-CUDA prefilters both volumes periodically, but sets mirror sampling
    # only on the moving shell. The b0 retains its scan interpolation settings.
    ref_coeff = fsl_cubic_coefficients(ref)[None]
    moving_coeff = fsl_cubic_coefficients(moving)[None]
    ref_pad = _pad_cubic_coefficients(ref_coeff, "periodic")
    moving_pad = _pad_cubic_coefficients(moving_coeff, "mirror")

    sample_cuda = None
    if (ref.is_cuda and ref.dtype == moving.dtype == torch.float32 and torch.version.cuda
            and not ref.requires_grad and not moving.requires_grad
            and min(ref.shape) >= 2 and 3 * ref_pad.numel() < 2**31):
        try:
            from ._shell_cuda import sample_shell as sample_cuda
        except ImportError:
            pass

    def sample(coeff, padded, coords, boundary):
        if sample_cuda is not None:
            return sample_cuda(padded, coords, soft_mask)
        image = sample_cubic_periodic_fast(coeff, coords[None], boundary=boundary,
                                           padded_coeff=padded)[0]
        weights = _linear_sample(soft_mask, coords) * valid_mask(coords[None], ref.shape)[0]
        return image, weights

    def objective(mp):
        fwd_coords = _rigid_inverse_grid(grid, mp, voxel_sizes, constants)
        fwd, fwd_w = sample(moving_coeff, moving_pad, fwd_coords, "mirror")
        back_coords = _rigid_forward_grid(grid, mp, voxel_sizes, constants)
        back, back_w = sample(ref_coeff, ref_pad, back_coords, "periodic")
        return -0.5 * (_soft_mi(ref, fwd, fwd_w, rr, mr) +
                       _soft_mi(moving, back, back_w, mr, rr))

    evaluate = objective
    if ref.is_cuda and ref.numel() <= 2**21 and not ref.requires_grad and not moving.requires_grad:
        evaluate = Replay(objective, ref.new_zeros(6))

    def cost(p):
        return evaluate(torch.as_tensor(p, dtype=ref.dtype, device=ref.device)).item()

    x0 = np.zeros(6, dtype=np.float64)
    simplex = np.vstack((x0, x0 + np.diag([step] * 3 + [math.radians(step)] * 3)))
    opt = minimize(cost, x0, method="Nelder-Mead", options={
        "initial_simplex": simplex, "maxiter": 200, "xatol": 1e-5, "fatol": 1e-7,
    })
    return torch.as_tensor(opt.x, dtype=ref.dtype, device=ref.device)


def update_shell_movements(movement: torch.Tensor, shell_indices: list[list[int]],
                           shell_updates: list[torch.Tensor], shape, voxel_sizes):
    """Apply M_scan @ inverse(U_shell) once per scan, leaving b0 unchanged."""
    out = movement.clone()
    if len(shell_indices) != len(shell_updates):
        raise ValueError("one movement update is required per shell")
    if not shell_updates:
        return out
    indices = [idx for group in shell_indices for idx in group]
    frames = torch.as_tensor(indices, device=movement.device, dtype=torch.long)
    shell_ids = torch.as_tensor([j for j, group in enumerate(shell_indices) for _ in group],
                                device=movement.device, dtype=torch.long)
    # Small 4x4 transforms use double precision. This also avoids TF32 rounding
    # in the batched products and synchronising once for every diffusion frame.
    update = movepar_to_matrix(torch.stack(shell_updates).double(), shape, voxel_sizes)
    scans = movepar_to_matrix(movement.index_select(0, frames).double(), shape, voxel_sizes)
    corrected = scans @ torch.linalg.inv(update).index_select(0, shell_ids)
    out.index_copy_(0, frames, matrix_to_movepar(corrected, shape, voxel_sizes).to(out.dtype))
    return out
