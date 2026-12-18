"""Native 1 mm T1 preparation and quality-controlled affine initialization."""
import itertools
import math
from pathlib import Path
import time

import nibabel as nb
import numpy as np
import torch
import torch.nn.functional as F
from fnit.feat.feat_scaling import initial_shape, evolve, rasterize
from fnit.flirt.core import TorchFLIRT
from fnit._world_resampling import resample_world_image


def _smooth_axis(image, sigma, dim):
    radius = int(4 * sigma + .5)
    if not radius:
        return
    locations = np.arange(-radius, radius + 1, dtype=np.float64)
    kernel = np.exp((-0.5 / (sigma * sigma)) * locations**2)
    weights = (kernel / kernel.sum()).tolist()
    # Each separable pass writes float32. Accumulate one pair at a time
    # in double, including the replicated edge samples.
    split = (dim + 1) % 3
    batch = max(1, 6000000 // (image.numel() // image.shape[split]))
    for block in image.split(batch, dim=split):
        rows = block.movedim(dim, -1)
        n = rows.shape[-1]
        padded = F.pad(rows.double(), (radius, radius), mode="replicate")
        result = padded[..., radius:radius+n] * weights[radius]
        for k in range(radius):
            opposite = 2 * radius - k
            pair = padded[..., k:k+n] + padded[..., opposite:opposite+n]
            result.add_(pair * weights[k])
        rows.copy_(result)


def _linear(image, transform, shape):
    target = torch.empty(shape, dtype=torch.float32, device=image.device)
    axes = [torch.arange(n, dtype=torch.float64, device=image.device) for n in shape]
    width = max(1, 750000 // (shape[1] * shape[2]))
    for first in range(0, shape[0], width):
        block = slice(first, first + width)
        i, j, k = torch.meshgrid(axes[0][block], axes[1], axes[2], indexing="ij")
        ends, factors = [], []
        for axis, (a, b, c, offset) in enumerate(transform[:3]):
            coord = (i*a + j*b + k*c + offset).clamp_(0, image.shape[axis]-1)
            lo = coord.floor().long()
            ends.append((lo, (lo+1).clamp_max_(image.shape[axis]-1)))
            lower = 1.0 - (coord - lo)
            factors.append((lower, 1.0 - lower))
        data = torch.zeros_like(i)
        for x, y, z in itertools.product((0, 1), repeat=3):
            corner = image[ends[0][x], ends[1][y], ends[2][z]]
            data.add_(corner * factors[0][x] * factors[1][y] * factors[2][z])
        target[block] = data
    return target


@torch.no_grad()
def to_iso(path, out, *, device="cuda:0"):
    """Prepare a canonical 1 mm T1w with centre-preserving physical coordinates."""
    source = nb.load(path)
    if (source.ndim != 3 or not (source.header["qform_code"] or source.header["sform_code"])
            or not np.isfinite(source.affine).all() or abs(np.linalg.det(source.affine)) < 1e-8):
        raise ValueError("A valid 3D T1w affine is required")
    source = nb.as_closest_canonical(source)
    if nb.aff2axcodes(source.affine) != ("R", "A", "S"):
        raise ValueError("Cannot identify anatomical axes")
    spacing = nb.affines.voxel_sizes(source.affine)
    shape = tuple(np.ceil(np.round(spacing * source.shape, 4)).astype(int))
    affine = nb.affines.rescale_affine(source.affine, source.shape, (1.,1.,1.), shape)
    centre = nb.affines.apply_affine(source.affine, (np.asarray(source.shape)-1)/2)
    affine[:3, 3] = centre - affine[:3,:3] @ ((np.asarray(shape)-1)/2)
    data = np.ascontiguousarray(source.get_fdata(dtype=np.float32, caching="unchanged"))
    image = torch.as_tensor(data, device=device)
    if not bool(torch.isfinite(image).all()) or not bool(image.max() > 0):
        raise ValueError("Empty or non-finite T1w")
    sigma = np.sqrt(np.maximum((1/spacing)**2-1, 0)) / np.sqrt(8*np.log(2))
    for dim, value in enumerate(sigma):
        _smooth_axis(image, value, dim)
    grid = _linear(image, np.linalg.inv(source.affine) @ affine, shape)
    result = nb.Nifti1Image(grid.cpu().numpy(), affine)
    result.header.set_xyzt_units("mm")
    result.set_qform(affine, 1)
    result.set_sform(affine, 1)
    nb.save(result, out)
    return result


def _crop_bounds(image):
    """Locate the top of the head using a stable drop in bright voxel fraction."""
    x = image
    minimum, maximum = torch.aminmax(x)
    if float(minimum) > 0:
        x = x - minimum
    # This branch receives only the HEAD RAS 1 mm working grid.
    count = (x > 0).sum((0, 1))
    planes = x.permute(2, 0, 1).reshape(x.shape[2], -1).sort(dim=1).values
    width = planes.shape[1]

    def percentile(q):
        indices = (width - q * count.double()).long().clamp(0, width - 1)
        return planes.gather(1, indices[:,None])[:,0]

    low, high = percentile(.99), percentile(.01)
    fraction = (planes >= (low + .1 * (high-low))[:,None]).sum(1) / count.clamp_min(1)
    if float(maximum-minimum) >= 1 and float((x-x.round()).abs().sum()/count.sum().clamp_min(1)) < 1e-5:
        fraction = torch.where(high-low < 5, .85, fraction)
    fraction = torch.where(count > 0, fraction, 1).cpu().numpy()
    count = count.cpu().numpy()
    enough = math.floor((x.shape[0]-1)*(x.shape[1]-1)*.02 + .5)
    last = x.shape[2]-1
    end = last
    # Match the exclusive ROI end and the reference's one-based slice statistics.
    for q in range(last-4, 112, -1):
        if count[q-1] > enough and np.max(fraction[q-5:q]) < fraction[q+3] - .3:
            end = q
            break
    return max(0,end-170), end


# Numerical references: netlib.org/fdlibm/s_expm1.c and s_tanh.c.
# Copyright (C) 2004 by Sun Microsystems, Inc. All rights reserved.
# Copyright (C) 1993 by Sun Microsystems, Inc. All rights reserved.
# Developed at SunSoft, a Sun Microsystems, Inc. business.
# Permission to use, copy, modify, and distribute this
# software is freely granted, provided that this notice
# is preserved.
def _mesh_tanh(value):
    """Binary64 curvature on the T1 mesh, with the reference rounding order.

    Small perturbations can switch a nearest-neighbour intensity probe and
    change the final mask. Evaluate the reduced exponential with paired
    coefficients (the fdlibm expm1 approximation) directly on the device.
    Keep this sequence in eager mode or a CUDA graph, without fused kernels.
    """
    magnitude = value.abs().clamp_max(20.)
    small = magnitude < 1.
    exponent = torch.where(small, -2*magnitude, 2*magnitude)
    # Split log(2) so the first subtraction is exact.
    power = (exponent * 1.4426950408889634).round()
    high = exponent - power * .6931471803691238
    low = power * 1.9082149292705877e-10
    reduced = high - low
    residual = (high - reduced) - low

    half_square = .5 * reduced * reduced
    fourth = half_square.square()
    pair0 = 1. - .03333333333333313 * half_square
    pair1 = .0015873015872548146 - 7.93650757867488e-5 * half_square
    pair2 = 4.008217827329362e-6 - 2.0109921818362437e-7 * half_square
    poly = pair0 + fourth * pair1 + fourth.square() * pair2
    tangent = 3. - poly * (.5 * reduced)
    correction = half_square * ((poly - tangent) / (6. - reduced * tangent))
    offset = reduced * (correction - residual) - residual - half_square

    # The branch at |x|=1 limits the powers to {-3,-2,-1,0} or >=3.
    scale = torch.exp2(power)
    inverse = torch.exp2(-power)
    change = torch.where(power < 20, (1. - inverse) - (offset - reduced),
                         (reduced - (offset + inverse)) + 1.)
    large_result = 1. - 2. / (scale * change + 2.)
    shifted = torch.where(power == -1, .5 * (reduced - offset) - .5,
                          scale * (1. - (offset - reduced)) - 1.)
    shifted = torch.where(power == 0, reduced - (reduced * correction - half_square), shifted)
    return torch.copysign(torch.where(small, -shifted / (2. + shifted), large_result), value)


def _robust_bet(image, voxel, fraction):
    """Iterative BET2 centre update. Input uses radiological voxel order."""
    centre = None
    history = []
    for _ in range(11):
        points, faces, rings, details = initial_shape(image, voxel, centre=centre)
        surface = evolve(image, points, faces, rings, details, voxel,
                         fraction=float(np.float32(fraction)), curvature_tanh=_mesh_tanh)
        mask = rasterize(surface, faces, voxel, image.shape)
        weights = torch.where(mask & (image > .001), image, 0).double()
        total = weights.sum()
        if not bool(total > 0):
            raise ValueError("No signal in BET mask")
        updated = torch.stack([
            (weights.sum(tuple(a for a in range(3) if a != k)) *
             torch.arange(n,device=image.device)).sum()/total for k,n in enumerate(image.shape)
        ])
        # The external -R iteration reports centres on the NIfTI grid with
        # six decimals. The next -c argument is read as float32.
        updated[0] = image.size(0)-1-updated[0]
        reported = torch.round(updated * 1e6) / 1e6
        history.append(dict(centre=reported.tolist(), mesh_scores=details["fold_scores"]))
        updated = reported.float().double()
        updated[0] = image.size(0)-1-updated[0]
        if centre is not None and float((updated-centre).square().sum()) < 1:
            break
        centre = updated
    return mask, history


@torch.no_grad()
def initialize(image, reference, template_mask, out, *, device="cuda:0"):
    """Return the selected 1 mm BET mask, FSL scaled-mm affine and FLIRT QC."""
    import json
    out = Path(out)
    out.mkdir(exist_ok=True,parents=True)
    if nb.aff2axcodes(image.affine) != ("R", "A", "S") or not np.allclose(
            image.header.get_zooms(), 1, atol=1e-5):
        raise ValueError("T1 initialization expects 1 mm RAS")
    if template_mask.shape != reference.shape or not np.allclose(template_mask.affine, reference.affine):
        raise ValueError("MNI template and validation mask must share a grid")
    data = torch.as_tensor(np.ascontiguousarray(image.dataobj, dtype=np.float32), device=device)
    voxel = torch.tensor(image.header.get_zooms(), dtype=torch.float64, device=device)
    target = np.asanyarray(template_mask.dataobj) > .5
    attempts = {}
    best = None

    def evaluate(key, bounds, threshold):
        nonlocal best
        start = time.perf_counter()
        lo, hi = bounds
        cropped = key != "full"
        search_limit = 25. if cropped else 90.
        record = dict(strategy="robustfov" if cropped else "whole", threshold=threshold,
                      z_bounds=[lo,hi], search_limit_deg=search_limit, accepted=False)
        attempts[key] = record
        try:
            roi = data[:,:,lo:hi].flip(0).contiguous()
            if cropped:
                roi.sub_(data.amin().clamp_min(0))
            candidate, history = _robust_bet(roi, voxel, threshold)
            support = torch.zeros_like(data,dtype=torch.bool)
            support[:,:,lo:hi] = candidate.flip(0)
            size = int(support.sum()) * abs(np.linalg.det(image.affine[:3,:3])) / 1000
            record.update(volume_ml=float(size), iterations=history,
                          extraction_s=time.perf_counter()-start)
            if not 600 < size < 2200:
                record["reason"] = "BET volume outside initialization range"
                return
            moving = nb.Nifti1Image((data*support).cpu().numpy(),image.affine)
            weight = nb.Nifti1Image(support.byte().cpu().numpy(),image.affine)
            for im in (moving, weight):
                im.header.set_xyzt_units("mm")
                im.set_qform(image.affine,1)
                im.set_sform(image.affine,1)
            fit = TorchFLIRT(device=device, dof=12, cost="corratio", execution="cuda_fast",
                             search_limit_deg=search_limit, memory_budget_gb=4)(moving, reference)
            mapped = resample_world_image(weight, reference, fit.fixed_to_moving_world,
                                          interpolation="nearest", device=device)
            mapped_mask = np.asarray(mapped.dataobj) > .5
            dice = float(2*(mapped_mask & target).sum()/(mapped_mask.sum()+target.sum()))
            matrix = fit.matrix[:3,:3]
            determinant = float(np.linalg.det(matrix))
            cosines = np.diag(matrix) / np.linalg.norm(matrix,axis=0)
            ok = .55 < determinant < 2.2 and dice >= .85 and np.all(cosines > .60)
            record.update(dice=dice, determinant=determinant, cosines=cosines.tolist(),
                          accepted=bool(ok))
            if ok and (best is None or dice > attempts[best[0]]["dice"]):
                best = key, support, moving, weight, fit
        except (ValueError, np.linalg.LinAlgError) as error:
            record.update(reason=str(error))
        finally:
            record["elapsed_s"] = time.perf_counter()-start

    evaluate("full", (0, image.shape[2]), .5)
    if best is None:
        bounds = _crop_bounds(data)
        for fraction in (.36,.45,.55):
            evaluate(str(fraction), bounds, fraction)
    summary = dict(selected=best[0] if best else None, attempts=attempts)
    (out/"affine_qc.json").write_text(json.dumps(summary,indent=2,allow_nan=False)+"\n")
    if best is None:
        raise ValueError("No reliable T1 initialization. Inspect affine_qc.json")
    key, support, moving, weight, fit = best
    nb.save(moving,out/"T1_initial_brain.nii.gz")
    nb.save(weight,out/"T1_initial_mask.nii.gz")
    fit.save(output=out/"T1_brain_linear.nii.gz", omat=out/"T1_to_MNI_linear.mat")
    return support, fit.matrix.copy(), dict(fit.qc, initialization=summary)

