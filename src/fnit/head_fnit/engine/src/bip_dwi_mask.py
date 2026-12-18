"""BIP 1.9.2 non-GDC EDDY mask from a T1 brain mask and corrected b0 pair."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import nibabel as nb
import numpy as np
import torch
import torch.nn.functional as F

from fnit.connectome.masks import maskfilter_six_connected
from fnit.flirt import TorchFLIRT
from fnit.fmri.bbr import register_bbr
from fnit.fslmaths.core import _kernel


def _require(valid, message):
    if not valid:
        raise ValueError(message)


def _tensor(image, device):
    value = torch.as_tensor(np.ascontiguousarray(image.dataobj, dtype=np.float32), device=device)
    _require(torch.isfinite(value).all(), "Non-finite NIfTI input")
    return value


def _write(value, reference, path, *, binary=False):
    _require(value.is_cuda and value.ndim == 3 and value.shape == reference.shape[:3],
             f"Invalid CUDA array or shape for {path.name}")
    _require(torch.isfinite(value).all(), f"Non-finite {path.name}")
    header = reference.header.copy()
    header.set_data_dtype(np.uint8 if binary else np.float32)
    header.set_slope_inter(1., 0.)
    header["cal_min"], header["cal_max"] = 0., float(binary)
    volume = nb.Nifti1Image((value.byte() if binary else value.float()).cpu().numpy(),
                            reference.affine, header)
    nb.save(volume, path)
    return volume


def _same_grid(image, reference):
    return (image.shape == reference.shape[:3]
            and np.allclose(image.affine, reference.affine, atol=1e-4, rtol=0)
            and np.allclose(image.header.get_zooms()[:3], reference.header.get_zooms()[:3],
                            atol=1e-4, rtol=0))


def _paired_mean(pair):
    _require(pair.ndim == 4 and pair.shape[3] == 2, "Expected two TOPUP-corrected b0 volumes")
    # BIP replaces each zero with the opposite-polarity value before averaging.
    result = pair.sum(-1) / (pair != 0).sum(-1).clamp_min(1)
    _require((result > 0).any(), "Empty TOPUP b0 pair")
    return result


def _dilate(mask, spacing):
    # fslmaths -thr 0.1 -kernel sphere 1.1 -dilF -bin. For this nonnegative
    # thresholded mask, bin(max) is equivalent to any occupied kernel voxel.
    kernel, _ = _kernel("sphere", ["1.1"], spacing, mask.device, torch.float32)
    footprint = (mask >= .1).float()
    hits = F.conv3d(footprint[None, None], kernel[None, None],
                    padding=tuple(n // 2 for n in kernel.shape))[0, 0]
    return hits > .5


def _fillh(mask):
    """Fill only cavities disconnected from all six faces, with 6-connectivity."""
    _require(mask.is_cuda and mask.ndim == 3 and mask.dtype == torch.bool,
             "fillh requires a 3D CUDA bool array")
    background = ~mask
    outside = background.clone()
    outside[1:-1, 1:-1, 1:-1] = False
    # Keep all exterior components, even if the foreground divides the FOV.
    while True:
        before = outside
        for _ in range(8):
            outside = maskfilter_six_connected(outside, "dilate", passes=1) & background
        if torch.equal(outside, before):
            return ~outside


def run(anat, dwi, out, *, device="cuda:0"):
    """Write independent BIP masks and BBR diagnostics. Return a QC dictionary."""
    anat, dwi, out = (Path(p).resolve() for p in (anat, dwi, out))
    _require(out not in (anat, dwi, dwi/"eddy", dwi/"topup", dwi/"alignment"),
             "Use an independent --out directory")
    device = torch.device(device)
    _require(device.type == "cuda" and torch.cuda.is_available(), "CUDA required")
    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)
    start = time.perf_counter()
    out.mkdir(parents=True, exist_ok=True)
    source = dwi/"topup"/"fieldmap_iout.nii.gz"
    brain = anat/"T1_brain.nii.gz"
    white = anat/"wmseg.nii.gz"
    mask_path = anat/"T1_mask.nii.gz"
    topup = nb.load(source)
    t1, wm, t1_mask = nb.load(brain), nb.load(white), nb.load(mask_path)
    _require(t1.ndim == 3 and _same_grid(t1_mask, t1) and _same_grid(wm, t1),
             "T1 brain, mask, and WM segmentation must share one 3D grid")
    b0_path = out/"b0_mean.nii.gz"
    mean = _paired_mean(_tensor(topup, device))
    epi = _write(mean, topup, b0_path)
    reg = register_bbr(str(b0_path), str(brain), str(white), device=str(device),
                       execution="cuda_fast", candidate_batch_size=64)
    _require(reg.boundary_points > 0 and np.isfinite([reg.initial_cost, reg.final_cost]).all()
             and np.isfinite(reg.matrix).all()
             and np.isclose(np.linalg.det(reg.matrix[:3, :3]), 1., atol=.002),
             "Invalid T1 boundary registration")
    reg.save(output=out/"b0_to_T1.nii.gz", omat=out/"b0_to_T1.mat")
    inverse = np.linalg.inv(reg.matrix)
    np.savetxt(out/"T1_to_b0.mat", inverse, fmt="%.14g")
    torch.cuda.synchronize(device)
    registered = time.perf_counter()
    raw_mask = _tensor(t1_mask, device)
    dilated = _fillh(_dilate(raw_mask, t1_mask.header.get_zooms()[:3]))
    _require(dilated.any() and not dilated.all(), "Invalid T1 mask")
    # Keep the FLIRT input floating-point so fractions survive interpolation.
    moving = _write(dilated, t1_mask, out/"T1_mask_dil.nii.gz")
    # The matrix is forward T1 -> b0 in FSL scaled mm. FLIRT.applyxfm handles
    # storage handedness and the original trilinear downsampling prefilter.
    projected = TorchFLIRT(device=str(device)).applyxfm(moving, epi, init=inverse).moved
    _require(_same_grid(projected, epi), "Inverse mask resampling changed the b0 grid")
    fractional = _tensor(projected, device)
    _write(fractional, epi, out/"brain_mask_fraction.nii.gz")
    undistorted = fractional >= .25
    _write(undistorted, epi, out/"brain_mask_ud.nii.gz", binary=True)
    mask = _fillh(undistorted)
    _require(mask.any() and not mask.all() and (mean[mask] > 0).any(),
             "Projected brain mask has no useful b0 support")
    qc = dict(source=str(source), anatomy=str(anat), device=str(device),
              bbr_initial=float(reg.initial_cost), bbr_final=float(reg.final_cost),
              boundary_points=int(reg.boundary_points), matrix_space="FSL scaled mm",
              dilation_radius_mm=1.1, t1_threshold=.1, b0_threshold=.25, connectivity=6,
              t1_voxels=int((raw_mask >= .1).sum()), dilated_t1_voxels=int(dilated.sum()),
              b0_shape=list(epi.shape), mask_voxels_before_fill=int(undistorted.sum()),
              mask_voxels=int(mask.sum()), positive_b0_fraction=float((mean[mask] > 0).float().mean()))
    previous = dwi/"eddy"/"nodif_brain_mask.nii.gz"
    if previous.is_file():
        prior = nb.load(previous)
        if _same_grid(prior, epi):
            old = _tensor(prior, device) > .5
            qc["comparison"] = dict(path=str(previous), previous_voxels=int(old.sum()),
                                    added=int((mask & ~old).sum()), removed=int((old & ~mask).sum()),
                                    dice=float(2 * (mask & old).sum() / (mask.sum() + old.sum())))
        else:
            qc["comparison"] = dict(skipped="Previous EDDY mask has a different grid")
    _write(mask, epi, out/"brain_mask.nii.gz", binary=True)
    torch.cuda.synchronize(device)
    stop = time.perf_counter()
    qc.update(seconds=stop-start, seconds_through_bbr=registered-start,
              seconds_mask_and_qc=stop-registered, peak_allocated_bytes=torch.cuda.max_memory_allocated(device))
    (out/"mask_qc.json").write_text(json.dumps(qc, ensure_ascii=False, indent=2, allow_nan=False)+"\n")
    return qc


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--anat", type=Path, required=True, help="FNIT anatomy directory")
    parser.add_argument("--dwi", type=Path, required=True, help="FNIT dwi directory containing topup/")
    parser.add_argument("--out", type=Path, required=True, help="Independent output directory")
    args = parser.parse_args()
    if not torch.cuda.is_available():
        parser.error("CUDA required")
    torch.cuda.set_device(0)
    torch.cuda.set_per_process_memory_fraction(
        min(1., 18_000_000_000 / torch.cuda.get_device_properties(0).total_memory), 0)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.set_num_threads(2)
    print(json.dumps(run(args.anat, args.dwi, args.out), ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()

