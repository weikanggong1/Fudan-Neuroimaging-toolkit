"""BOLD reference for acquisitions without a separate single-band reference."""
from __future__ import annotations
import nibabel as nb
import numpy as np
import torch
from fnit.mcflirt import TorchMCFLIRT


@torch.no_grad()
def motion_reference(image, *, device="cuda:0"):
    """Return an aligned 20-volume mean, window metadata and the six motion parameters."""
    if image.ndim != 4 or image.shape[3] < 20:
        raise ValueError("Expected at least 20 BOLD volumes")
    start = min(10, image.shape[3]-20)
    block = np.asarray(image.dataobj[...,start:start+20], dtype=np.float32)
    data = torch.as_tensor(np.ascontiguousarray(block), device=device)
    if not data.isfinite().all():
        raise ValueError("Nonfinite reference window")
    # For an even number of observations use the midpoint, as in numpy.median.
    def middle(x, dim):
        return torch.quantile(x, .5, dim=dim)
    median = middle(data,-1)
    if not (median>0).any():
        raise ValueError("No positive reference signal")
    region = median > .20*torch.quantile(median[median>0],.98)
    y = data[region]
    norms = middle(y,0)
    if not (norms>0).all():
        raise ValueError("Empty frame in reference window")
    y = y/norms
    scores = middle((y-middle(y,1)[:,None]).abs(),0)
    anchor = int(scores.argmin())
    header = image.header.copy()
    # Preserve source dtype for MCFLIRT final interpolation of integer data.
    if getattr(image.dataobj,"slope",1.) != 1. or getattr(image.dataobj,"inter",0.) != 0.:
        header.set_data_dtype(np.float32)
    window = nb.Nifti1Image(block, image.affine, header)
    target = nb.Nifti1Image(block[...,anchor], image.affine)
    fit = TorchMCFLIRT(device=device).run(window,reference=target,resample=True,interpolation="spline")
    aligned = torch.as_tensor(np.ascontiguousarray(fit.corrected.dataobj, dtype=np.float32),device=device)
    aligned[...,anchor] = data[...,anchor]
    trace = np.array(fit.parameters, copy=True)
    trace[anchor] = 0.
    ref = aligned.double().mean(-1).float()
    if trace.shape != (20,6) or not np.isfinite(trace).all() or not ref.isfinite().all() or ref.std()<=0:
        raise ValueError("Invalid motion estimate or reference image")
    fd = np.abs(np.diff(trace,axis=0)) @ np.array([50,50,50,1,1,1])
    result = nb.Nifti1Image(ref.cpu().numpy(), image.affine)
    result.header.set_xyzt_units("mm","sec")
    info = dict(type="bold_motion_corrected_mean",acquired_sbref=False,
                reference_volumes_1based=list(range(start+1,start+21)),reference_anchor_1based=start+anchor+1,
                reference_motion_max_fd_mm=float(fd.max()),interpolation="spline")
    return result,info,trace

