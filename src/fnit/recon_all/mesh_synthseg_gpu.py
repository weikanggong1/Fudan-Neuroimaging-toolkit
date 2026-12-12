"""FNIT SynthSeg inference for the fixed 1-mm, 256³ LIA reconstruction grid."""

from __future__ import annotations

import csv
from pathlib import Path
from time import perf_counter

import nibabel as nib
import torch

from ..synthseg_parc.postprocess import postprocess_segmentation
from ..synthseg_parc.precision import cuda_tf32_scope
from ..synthseg_parc.segment import _blur
from ..synthseg_parc.synthseg import (
    SynthSeg, _SYNTHSEG_FOREGROUND_THRESHOLD, _synthseg_index_with_numerical_ties,
)


def _normalize(t):
    """Exact linear order statistics on the discrete uint8 intensity grid."""
    # At most 2**24 voxels, so FP32 histogram counts represent every integer.
    counts = torch.histc(t.float(), bins=256, min=0, max=255)
    cumulative = counts.cumsum(0, dtype=torch.float64)
    ranks = cumulative.new_tensor([0.005, 0.995]) * (t.numel() - 1)
    lower = torch.searchsorted(cumulative, ranks.floor(), right=True).double()
    upper = torch.searchsorted(cumulative, ranks.ceil(), right=True).double()
    low, high = torch.lerp(lower, upper, ranks.frac()).unbind()
    if not bool(high > low):
        raise ValueError("SynthSeg requires a nonconstant 0.5–99.5 percentile range")
    ras = t.permute(0, 2, 1).flip((0, 2)).contiguous().double()
    return ras.clamp_(low, high).sub_(low).div_(high - low).float()


def _ensemble(segmenter, image):
    """Reuse the FNIT network and blur without staging the first pass on CPU."""
    trace = {"requested_cudnn_tf32": False, "forwards": [], "posterior_buffer": "cuda"}
    segmenter.precision = trace
    x = image[None, None]
    with cuda_tf32_scope(image.device, False, trace):
        posterior = _blur(segmenter._forward(x, "original"))[0]
        mirror = _blur(segmenter._forward(x.flip(2), "flipped"))[0]
        # Reorder only four channels at a time, retaining both full posteriors
        # in FP32 and matching the original add-then-scale order.
        for start in range(0, len(posterior), 4):
            group = slice(start, start + 4)
            posterior[group].add_(mirror[segmenter.flip_indices[group]].flip(1)).mul_(0.5)
    return posterior, trace


@torch.inference_mode()
def synthseg(t, weights_dir, root):
    """Run FNIT's 33-class SynthSeg on a CUDA uint8 conformed T1.

    weights_dir contains synthseg_2.0.h5 and the three verified NPY
    metadata files. root/mri/orig.mgz supplies only the geometry.
    Return the CUDA int32 LIA label grid and a JSON-serializable receipt.
    """
    if not t.is_cuda or t.dtype != torch.uint8 or t.shape != (256,) * 3:
        raise ValueError("expected a CUDA uint8 256³ LIA tensor")
    mri, stats = Path(root) / "mri", Path(root) / "stats"
    origin = nib.load(str(mri / "orig.mgz"))
    if (origin.shape != tuple(t.shape) or nib.aff2axcodes(origin.affine) != ("L", "I", "A")
            or tuple(origin.header.get_zooms()[:3]) != (1.0, 1.0, 1.0)):
        raise ValueError("expected orig.mgz on the 1-mm LIA grid")
    torch.cuda.synchronize(t.device)
    start = perf_counter()
    model = SynthSeg(weights=Path(weights_dir), device=str(t.device), cudnn_tf32=False)
    with torch.autocast("cuda", enabled=False):
        posterior, trace = _ensemble(model.segmenter, _normalize(t))
        torch.cuda.synchronize(t.device)
        forward_end = perf_counter()
        labels, posterior = postprocess_segmentation(
            posterior, model.segmenter.labels, model.topology, (slice(None),) * 3,
            foreground_threshold=_SYNTHSEG_FOREGROUND_THRESHOLD)
        chosen = model.segmenter.labels[_synthseg_index_with_numerical_ties(posterior)]
        tie_count = int((chosen != labels).sum())
        result = chosen.to(torch.int32).flip((0, 2)).permute(0, 2, 1).contiguous()
        # All label volumes are soft posterior sums on unit mm³ voxels.
        # FP64 parallel reduction differs from the original FP32 NumPy order.
        soft = posterior[1:].sum(dim=(1, 2, 3), dtype=torch.float64)
        if not torch.isfinite(soft).all():
            raise ValueError("nonfinite SynthSeg posterior")
        values = torch.cat((soft.sum().reshape(1), soft)).round(decimals=3).tolist()
        del posterior
    post_end = perf_counter()
    stats.mkdir(parents=True, exist_ok=True)
    image = nib.MGHImage(result.cpu().numpy(), origin.affine)
    image.header["dof"] = 1
    nib.save(image, str(mri / "synthseg.rca.mgz"))
    with (stats / "synthseg.vol.csv").open("w", newline="", encoding="utf-8") as out:
        writer = csv.writer(out)
        writer.writerow(["subject", "total intracranial",
                         *(model.label_names[key] for key in model.label_ids)])
        writer.writerow(["orig.mgz", *(f"{x:.3f}" for x in values)])
    (stats / "synthseg.tiv.dat").write_text(f"{values[0]:.6f}\n", encoding="utf-8")
    return result, {
        "device": str(t.device), "precision": trace, "classes": len(model.label_ids) + 1,
        "near_tie_voxels": tie_count, "total_intracranial_mm3": values[0],
        "volumes_mm3": dict(zip(map(str, model.label_ids), values[1:])),
        "reduction": "CUDA FP64 soft posterior, 0.001 mm3 rounding",
        "label_storage": "int32 MGZ without embedded color table",
        "model_and_forward_seconds": forward_end - start,
        "gpu_postprocess_seconds": post_end - forward_end,
        "write_seconds": perf_counter() - post_end,
    }
