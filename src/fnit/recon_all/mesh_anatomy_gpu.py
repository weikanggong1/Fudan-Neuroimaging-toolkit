"""CUDA-based anatomy for the experimental FNIT mesh profile.

The affine, N4, strip network, propagation, smoothing and NLM reuse FNIT.
The extended mesh pipeline selects controls in the registered GCA and
normalizes using WM medial ridges. See docs/recon_all/MESH_ANATOMY_GPU.md.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from time import perf_counter

import nibabel as nib
import numpy as np
import torch
import torch.nn.functional as F

from fnit.synthseg_parc.postprocess import largest_connected_component
from fnit.synthstrip import SynthStrip
from fnit.weights import WEIGHT_FILES, verify_file
from .assets import ASSET_FILES
from .input_talairach_chain import write_voxel_lta_from_ras
from .mri_mask_gpu import mask_tensor
from .n4_itk_torch_experimental import correct_tensor
from .normalization.normalize_gaussian_source import apply_gentle_bias_float
from .talairach_synthmorph import register_talairach


def _u8(x):
    return x.clamp(0, 255).add_(0.5).floor_().to(torch.uint8)


def _strip(t, weights):
    # FNIT SynthStrip's positive crop, followed by centered 64-voxel padding.
    # The input has already passed FNIT conform, hence no interpolation here.
    nonzero = t > 0
    starts, stops = [], []
    for dims in ((1, 2), (0, 2), (0, 1)):
        valid = nonzero.any(dim=dims).nonzero().flatten()
        if not len(valid):
            raise ValueError("empty T1 image")
        starts.append(int(valid[0]))
        stops.append(int(valid[-1]) + 1)
    shape = [max(192, 64 * ((b - a + 63) // 64)) for a, b in zip(starts, stops)]
    origin = [a - (s - (b - a)) // 2 for a, b, s in zip(starts, stops, shape)]
    crop = tuple(slice(a, b) for a, b in zip(starts, stops))
    padded = tuple(slice(a - o, b - o) for a, b, o in zip(starts, stops, origin))
    x = torch.zeros(shape, device=t.device, dtype=torch.float32)
    x[padded] = t[crop].float()
    x.sub_(x.amin())
    high = torch.quantile(x.flatten().double(), 0.99)
    if high <= 0:
        raise ValueError("SynthStrip encountered a flat image")
    x.div_(high.float()).clamp_(0, 1)
    predictor = SynthStrip(weights=weights, device=str(t.device), configure_precision=False)
    with torch.backends.cudnn.flags(enabled=True, benchmark=False, deterministic=True, allow_tf32=False):
        signed = predictor.model(x[None, None])[0, 0]
    source = tuple(slice(max(0, -o), min(s, 256 - o)) for o, s in zip(origin, shape))
    target = tuple(slice(max(0, o), min(256, o + s)) for o, s in zip(origin, shape))
    mask = torch.zeros_like(t, dtype=torch.bool)
    mask[target] = signed[source] < 1.0
    # Padding joins all exterior components. Check the selected component
    # touches the frame before interpreting its complement as hole-filled.
    main = largest_connected_component(mask)
    exterior = largest_connected_component(F.pad(~main, (1,) * 6, value=True))
    if not exterior[0, 0, 0] or not main.any():
        raise ValueError("invalid SynthStrip connected components")
    return mask_tensor(t, ~exterior[1:-1, 1:-1, 1:-1]), shape


def _nu(t, transform):
    n4 = correct_tensor(image=t.float())
    initial = _u8(n4.corrected)
    means = torch.stack([t.double().mean(), initial.double().mean()]).round(decimals=5)
    if means[1] <= 0:
        raise ValueError("N4 returned an empty volume")
    scale = (means[0] / means[1]).float()
    corrected = initial.float() * scale
    a = torch.arange(256, device=t.device, dtype=torch.float64)
    grid = a[:, None, None], a[None, :, None], a[None, None, :]
    radius2 = sum((row[0] * grid[0] + row[1] * grid[1] + row[2] * grid[2] + row[3]).square()
                  for row in transform[:3])
    sample = _u8(corrected[radius2 < 2500]).float()
    if not sample.numel() or sample.max() == 0:
        raise ValueError("empty Talairach intensity sample")
    width = sample.max() / 99
    hist = torch.bincount((sample / width + 0.5).long().clamp_max_(99), minlength=100).float()
    hist[0] = 0
    norm = hist.sum()
    hist = torch.where(hist == 0, 1 / (10 * norm), hist / norm)
    cdf = hist.cumsum(0, dtype=torch.float64)
    bins = (cdf / cdf[-1] - cdf.new_tensor([[0.01], [0.90]])).abs().argmin(1)
    low, high = (bins * width).double().unbind()
    if high <= low:
        raise ValueError("collapsed Talairach intensity window")
    slope = (110 - 2.55) / (high - low)
    return _u8(corrected.double() * slope + (110 - slope * high)), {
        "iterations": n4.iteration_count, "scale": float(scale), "histogram_bins": bins.tolist()}


def _kernel(sigma, device):
    a = torch.arange(-4 * sigma, 4 * sigma + 1, device=device, dtype=torch.float32) / sigma
    k = torch.where(a.abs() <= 2, (-0.5 * a.square()).exp(),
                    (4 - a.abs()).pow(4) / (16 * math.e ** 2))
    return k / k.sum()


def _curve(nu, transform):
    # Sample 23 overlapping, 10-mm coronal slabs in the conformed grid.
    center = torch.linalg.inv(transform)[:3, 3].round().long()
    x, y, z = center.tolist()
    slab = nu[max(0, x-60):min(256, x+60), max(0, y-70):min(256, y+50),
              max(0, z-84):min(256, z+60)]
    if slab.shape[1] != 120 or not slab.numel():
        raise ValueError("Talairach origin outside the expected field of view")
    windows = slab.unfold(1, 10, 5).movedim(1, 0).reshape(23, -1)
    hist = torch.zeros(23, 256, device=nu.device)
    hist.scatter_add_(1, windows.long(), torch.ones_like(windows, dtype=torch.float32))
    hist[:, :31], hist[:, 225:] = 0, 0
    smooth = F.conv1d(hist[:, None], _kernel(2, nu.device)[None, None], padding=8)
    local = F.avg_pool1d(smooth, 7, 1, 3)
    good = ((smooth == F.max_pool1d(smooth, 7, 1, 3)) & (smooth - local >= 1.9)
            & (local >= 0.15 * smooth.amax(2, keepdim=True)))
    peaks = (good[:, 0] * torch.arange(256, device=nu.device)).amax(1)
    positions = torch.arange(23, device=nu.device) * 5 + y - 65
    indices = torch.where(peaks > 0)[0]
    if len(indices) < 14:
        raise ValueError("insufficient slab peaks for T1 normalization")
    peaks, positions = peaks[indices], positions[indices]
    # Retain peaks continuous with the median of three central samples.
    triplet = peaks[7:14:3]
    anchor = 7 + 3 * int((triplet - triplet.median()).abs().argmin())
    keep = torch.zeros_like(peaks, dtype=torch.bool)
    keep[anchor] = True
    for direction in (1, -1):
        previous = peaks.new_tensor(anchor)
        for index in range(anchor + direction, len(peaks) if direction == 1 else -1, direction):
            step = (positions[index] - positions[index-direction]).abs()
            ok = ((peaks[index] - peaks.gather(0, previous[None])[0]).abs() <= step) & (
                (index - previous).abs() <= 2)
            keep[index] = ok
            previous = torch.where(ok, index, previous)
    knots, factors = positions[keep].double(), (110.0 / peaks[keep].float()).double()
    if len(knots) < 2:
        raise ValueError("invalid T1 curve")
    # Solve the derivative-clamped cubic spline directly on the GPU.
    delta = knots.diff()
    slope = factors.diff() / delta
    diagonal = 2 * (F.pad(delta, (1, 0)) + F.pad(delta, (0, 1)))
    matrix = diagonal.diag() + delta.diag(1) + delta.diag(-1)
    second = torch.linalg.solve(matrix, 6 * F.pad(slope, (1, 1)).diff())
    axis = torch.arange(256, dtype=torch.float64, device=nu.device).clamp(knots[0], knots[-1])
    i = torch.searchsorted(knots, axis).clamp(1, len(knots) - 1) - 1
    b = (axis - knots[i]) / delta[i]
    a = 1 - b
    curve = a * factors[i] + b * factors[i+1] + delta[i].square() / 6 * (
        (a.pow(3) - a) * second[i] + (b.pow(3) - b) * second[i+1])
    return _u8(nu.float() * curve.float()[None, :, None]).float()


def _field(values, seeds, sigma, restore=False):
    """Exact chessboard distances, followed by FNIT's ordered CUDA wavefront."""
    from .normalization._normalization_cuda import ordered_smoothing, ordered_wavefront

    if not seeds.any():
        raise ValueError("empty intensity controls")
    distance = (~seeds).to(torch.uint8).mul_(255)
    axis = torch.arange(256, device=values.device)
    step = (axis[:, None] - axis[None, :]).abs().byte()
    # min_j max(previous[j], abs(i-j)) gives the exact separable L-infinity
    # transform. A tile holds 128 MiB, independently of the number of seeds.
    for dim in (2, 1, 0):
        rows = distance.transpose(dim, 2).contiguous().view(-1, 256)
        for tile in rows.split(2048):
            tile.copy_(torch.maximum(tile[:, None, :], step).amin(-1))
        distance = rows.reshape_as(distance).transpose(dim, 2)
    distance = distance.contiguous().int()
    ordered = distance.flatten().argsort()
    boundaries = torch.bincount(distance.flatten()).cumsum(0).tolist()
    field = torch.where(seeds, values, 0).float().contiguous()
    field = ordered_wavefront(field, distance, ordered, boundaries)
    smooth = ordered_smoothing(field, _kernel(sigma, values.device))
    return torch.where(seeds, values, smooth) if restore else smooth


def _window(valid, width):
    value = (~valid).float()[None, None]
    for axis in range(3):
        kernel, pad = [1, 1, 1], [0, 0, 0]
        kernel[axis], pad[axis] = width, width // 2
        value = F.max_pool3d(value, kernel, stride=1, padding=pad)
    return value[0, 0] == 0


def _expand(values, selected, adaptive):
    # Match FNIT's six-neighbor expansion, then the full-cube rule.
    axis = torch.arange(-1, 2, device=values.device)
    cube = torch.cartesian_prod(axis, axis, axis)
    six = cube[cube.abs().sum(1) == 1]
    raw = values.contiguous().flatten()
    control = selected.contiguous().flatten()
    for neighbors, minimum in ((six, 1), (cube, 4)):
        lower = 110 - adaptive if minimum == 1 else max(95, 110 - adaptive)
        ok = (raw >= lower) & (raw <= 135) & ~control
        if minimum == 1:
            ok &= _window((values > lower) & (values < 135), 3).flatten()
        else:
            lower_ok = (values >= lower) & (values <= 135)
            for dim in range(3):
                ok &= (lower_ok.roll(1, dim) & lower_ok.roll(-1, dim)).flatten()
        ids = torch.where(ok)[0]
        offsets = neighbors[:, 0] * 65536 + neighbors[:, 1] * 256 + neighbors[:, 2]
        # Restrict only the expansion to voxels with all in-bounds neighbors.
        xyz = torch.stack((ids // 65536, ids // 256 % 256, ids % 256))
        ids = ids[((xyz > 0) & (xyz < 255)).all(0)]
        links = ids[:, None] + offsets[None]
        intensities = raw[links]
        while len(ids):
            member = control[links]
            count = member.sum(1)
            mean = (intensities * member).sum(1) / count.clamp_min(1)
            add = (~control[ids] & (count >= minimum) &
                   ((raw[ids] >= 110) | (mean - raw[ids] < adaptive / 2)))
            if not add.any():
                break
            control[ids] |= add
    return control.reshape_as(values)


def _contrast(values, initial):
    """FNIT tissue-peak rule applied on CUDA, including the full-grid gray peak."""
    def histogram(x):
        lo, hi = torch.aminmax(x)
        length = int((hi - lo + 1.5).floor())
        if length < 2:
            raise ValueError("constant histogram")
        width = (hi - lo) / (length - 1)
        bins = lo + torch.arange(length, device=x.device) * width
        indices = ((x - lo) / width + 0.5).long().clamp_(0, length - 1)
        return bins, torch.bincount(indices.flatten(), minlength=length).float(), width

    centers, samples, _ = histogram(values[initial])
    selected = centers[samples.argmax()]
    bins, hist, step = histogram(values)
    hist[bins <= 5] = 0
    kernel = _kernel(2, values.device)[None, None]
    smooth = F.conv1d(hist[None, None], kernel, padding=8)
    smooth /= F.conv1d(torch.ones_like(hist)[None, None], kernel, padding=8)
    index = torch.arange(len(bins), device=values.device)
    region = (index >= (selected - 20).long()) & (index <= (selected + 20).long())
    wm = smooth.flatten().masked_fill(~region, -1).argmax()
    maxima = smooth == F.max_pool1d(smooth, 21, 1, padding=10)
    gray = (index * (maxima.flatten() & (index >= 10) & (index < (wm - 10 * step).long()))).amax()
    gray = torch.where(gray == 0, torch.searchsorted(bins, bins[wm] * 0.75), gray)
    gray = torch.minimum(gray, (wm * 0.8).long())
    gray = torch.where(bins[gray] < 40, (wm * 0.7).long(), gray)
    return float(bins[wm] - bins[gray])


def _normalize(values):
    """One gentle and two adaptive passes. Prune outliers simultaneously."""
    counts = []
    for i in range(3):
        u = values.trunc()
        if i == 0:
            control = _window((u >= 98) & (u <= 147), 7) | _window((u >= 102) & (u <= 135), 5)
        else:
            initial = _window((u >= 87) & (u <= 147), 7) | _window((u >= 95) & (u <= 135), 5)
            gap = _contrast(values, initial)
            low = max(87, 110 - math.floor(gap / 3))
            control = _window((u >= 87) & (u <= 148), 7) | _window((u >= low) & (u <= 135), 5)
            control = _expand(values, control, gap / 4)
        support = F.avg_pool3d(control.float()[None, None], 3, 1, 1, divisor_override=1)
        control &= support[0, 0] >= 3
        counts.append(int(control.sum()))
        bias = _field(values, control, 8, restore=True)
        if i == 0:
            values = apply_gentle_bias_float(values, bias)
        else:
            values = values * 110.0 / bias.clamp_min(1)
    return _u8(values), counts


def _tissue_norm(nu, brainmask, seg):
    """Estimate three residual fields from homogeneous subject WM and stem.

    ctrl_pts records the actual labels followed by the target means used in
    each pass. This does not read a GCA or perform EM atlas registration.
    """
    valid = brainmask > 1
    closed = _window(~_window(~valid, 3), 3)
    x = mask_tensor(nu, closed).float()
    wm = (seg == 2) | (seg == 41)
    cerebellum = (seg == 7) | (seg == 46)
    stem = seg == 16
    interior = _window(wm, 3)
    baseline = torch.quantile(x[wm], 0.90)
    if baseline <= 0:
        raise ValueError("empty WM core")
    x = _u8(x * (110 / baseline)).float()
    targets = torch.ones_like(x) * x[interior].median()
    for mask in (cerebellum, stem):
        core = _window(mask, 3) & (x > 0)
        if core.any():
            targets = torch.where(mask, x[core].median(), targets)
    points, means, counts = [], [], []
    for width in (5, 3, 3):
        # Joint tissue mask, homogeneous local neighborhoods and an intensity
        # band suppress partial volume at tissue boundaries and outliers.
        members = wm | stem | cerebellum
        homogeneous = _window(members & (x >= 66) & (x <= 165), width)
        mu = F.avg_pool3d(x[None, None], 3, 1, 1)[0, 0]
        var = F.avg_pool3d(x.square()[None, None], 3, 1, 1)[0, 0] - mu.square()
        select = homogeneous & ((x - targets).abs() < 22) & (var < 100)
        sample = torch.zeros_like(select)
        sample[::2, ::2, ::2] = select[::2, ::2, ::2]
        if not sample.any():
            raise ValueError("no homogeneous tissue control points")
        bias = _field(targets / x.clamp_min(1), sample, 32)
        adjusted = x * bias
        # Each fit must retain the same upper-decile white-matter anchor.
        # Otherwise the low-intensity peripheral controls drive a global drift.
        anchor = 110 / torch.quantile(adjusted[wm], 0.90)
        points.append(torch.where(sample, seg, 0).float())
        means.append(torch.where(sample, targets * anchor, 0.0))
        counts.append(int(sample.sum()))
        x = _u8(adjusted * anchor).float()
    return x.byte(), torch.stack(points + means, -1), counts


def _wm_ridge(mask, source):
    """Approximate WM medial ridges by a separable Euclidean distance transform."""
    if mask.shape != (256,)*3 or not source.is_cuda or mask.device != source.device:
        raise ValueError('Expected 256³ WM mask and intensity on one CUDA device')
    grid = torch.arange(256, device=source.device)
    d2 = (grid[:, None]-grid).square()
    dist = mask.int() * (3*256**2)
    for dim in (2, 1, 0):
        rows = dist.transpose(2, dim).contiguous().view(-1, 256)
        for chunk in rows.split(1024):
            chunk.copy_((chunk[:, None] + d2).amin(2))
        dist = rows.view(256, 256, 256).transpose(2, dim)
    dist = dist.float().sqrt()
    xyz = (dist > 1).nonzero()
    if not len(xyz):
        raise ValueError('No interior white matter to estimate the ridge')
    grad = torch.stack([(dist[tuple((xyz+v).clamp_max(255).T)] -
                         dist[tuple((xyz-v).clamp_min(0).T)])
                        for v in torch.eye(3, device=dist.device, dtype=torch.long)], 1)
    step = grad / grad.abs().amax(1, keepdim=True).clamp_min(1e-7)
    grid = (torch.stack([xyz-step, xyz+step]).flip(-1)*(2/255)-1)
    samples = F.grid_sample(dist[None,None], grid[None,None], align_corners=True,
                            padding_mode="border")[0,0,0]
    selected = xyz[dist[tuple(xyz.T)] >= samples.amax(0) - 1e-4]
    keep = torch.zeros_like(mask)
    keep[tuple(selected.T)] = True
    if not keep.any():
        raise ValueError("No WM medial ridge")
    peak = torch.bincount(source[keep].long(), minlength=256)[1:].argmax()+1
    peak_image = torch.where(keep, source, 0)[None,None]
    for k in ((11,1,1),(1,11,1),(1,1,11)):
        peak_image = F.max_pool3d(peak_image, k, 1, tuple(i//2 for i in k))
    return keep & ((source >= peak-15) | (source+15 >= peak_image[0,0]))


def _brain(norm, brainmask, wm, *, medial=False):
    x = mask_tensor(norm, brainmask).float()
    if medial:
        controls = _wm_ridge(wm, x)
        initial = x * (110.0 / _field(x, controls, 8).clamp_min(1))
        return _normalize(initial)
    interior = _window(wm, 3) & (x > 0)
    peak = x[interior].median()
    # Deep WM controls favor local maxima and exclude dark partial volumes.
    local = F.avg_pool3d(x[None, None], 3, 1, 1)[0, 0]
    controls = interior & (x >= local) & ((x - peak).abs() <= 15)
    initial = x * (110.0 / _field(x, controls, 8).clamp_min(1))
    return _normalize(initial)


def _inputs(root, weights, device, *, need_presurf=True):
    verified = {}
    for name in ("synthstrip.1.pt", "synthmorph.affine.2.h5", "average/mni305.cor.stripped.mgz"):
        if name in WEIGHT_FILES:
            _, size, sha = WEIGHT_FILES[name]
        else:
            size, sha, _ = ASSET_FILES[name]
        if not verify_file(weights / name, size, sha):
            raise ValueError(f"missing or incorrect anatomy asset {name}")
        verified[name] = sha
    orig, tissue = [nib.load(root / "mri" / (name + ".mgz"))
                    for name in ("orig", "synthseg.rca")]
    presurf = nib.load(root/"mri/aseg.presurf.mgz") if need_presurf else None
    if (orig.shape != (256,) * 3 or orig.get_data_dtype() != np.uint8
            or nib.aff2axcodes(orig.affine) != ("L", "I", "A")
            or tuple(orig.header.get_zooms()[:3]) != (1, 1, 1)):
        raise ValueError("expected uint8 1-mm conformed LIA orig.mgz")
    for image in ((tissue, presurf) if need_presurf else (tissue,)):
        if image.shape != orig.shape or not np.allclose(image.affine, orig.affine, rtol=0, atol=1e-4):
            raise ValueError("inconsistent label grid")
    return (orig, torch.as_tensor(np.array(orig.dataobj), device=device),
            torch.as_tensor(np.array(tissue.dataobj, dtype=np.int32), device=device),
            torch.as_tensor(np.array(presurf.dataobj, dtype=np.int32), device=device)
            if need_presurf else None, verified)


@torch.inference_mode()
def run_anatomy(root, weights_dir, device, *, use_gca=False):
    """Write conformed MRI derivatives. Requires orig, synthseg.rca and aseg.presurf."""
    return _run_anatomy(root, weights_dir, device, use_gca=use_gca, create_presurf=False)[0]


@torch.inference_mode()
def _run_anatomy(root, weights_dir, device, *, use_gca, create_presurf):
    """Run the normalized callosal stage before the final WM bias correction."""
    from .ants_denoise_triton import denoise_tensor
    root, weights, target = Path(root), Path(weights_dir), torch.device(device)
    if target.type != "cuda" or target.index is None:
        raise ValueError("anatomy requires an explicit CUDA device")
    mri, transforms = root / "mri", root / "mri" / "transforms"
    paths = [mri / (name + ".mgz") for name in (
        "synthstrip", "nu", "T1", "brainmask", "norm", "ctrl_pts", "brain", "antsdn.brain")]
    tal, lta = transforms / "talairach.xfm", transforms / "synthmorph.mni305/aff.lta"
    vox = transforms / "talairach.xfm.lta"
    destinations = [*paths, tal, lta, vox]
    if use_gca:
        destinations.append(transforms / "talairach.lta")
    if create_presurf:
        destinations.extend((mri/"aseg.auto.mgz", mri/"aseg.presurf.mgz"))
    if any(p.exists() or p.is_symlink() for p in destinations):
        raise FileExistsError("refusing to overwrite anatomy outputs")
    begin = tick = perf_counter()
    results = {"device": str(device), "seconds": {}, "normalization": "experimental tissue controls",
               "gca_registration": False, "denoise": "FNIT Triton"}
    original, raw, tissue, presurf, results["asset_sha256"] = _inputs(
        root, weights, target, need_presurf=not create_presurf)

    def stage(name):
        nonlocal tick
        torch.cuda.synchronize(target)
        now = perf_counter()
        results["seconds"][name] = now - tick
        tick = now

    def save(index, array):
        header = original.header.copy()
        data = array.cpu().numpy()
        header.set_data_dtype(data.dtype)
        nib.save(nib.MGHImage(data, original.affine, header), paths[index])

    stage("verify_and_read")
    old = (torch.backends.cudnn.benchmark, torch.backends.cudnn.deterministic,
           torch.backends.cudnn.allow_tf32, torch.backends.cuda.matmul.allow_tf32)
    with torch.cuda.device(target), torch.autocast("cuda", enabled=False):
        try:
            strip, results["strip_shape"] = _strip(raw, weights)
            save(0, strip)
            stage("synthstrip")
            trace = []
            affine = register_talairach(paths[0], weights / "average/mni305.cor.stripped.mgz",
                                        weights, tal, lta, device=str(target),
                                        threads=torch.get_num_threads(), precision_report=trace)
            write_voxel_lta_from_ras(lta, vox)
            results["synthmorph_forward"] = trace
            transform = (torch.as_tensor(affine, device=target, dtype=torch.float64)
                         @ torch.as_tensor(original.affine, device=target, dtype=torch.float64))
            stage("talairach")
        finally:
            (torch.backends.cudnn.benchmark, torch.backends.cudnn.deterministic,
             torch.backends.cudnn.allow_tf32, torch.backends.cuda.matmul.allow_tf32) = old
        nu, results["N4"] = _nu(raw, transform)
        save(1, nu)
        stage("N4_and_nu")
        t1, results["T1_controls"] = _normalize(_curve(nu, transform))
        save(2, t1)
        brainmask = mask_tensor(t1, strip)
        save(3, brainmask)
        stage("T1_and_brainmask")
        if use_gca:
            from .mesh_transforms_gpu import fit_gca
            from .mesh_gca_gpu import normalize_gca
            matrix, atlas, info = fit_gca(root, target, weights_dir=weights)
            results.update(gca_registration=True, gca_fit=info,
                           normalization="GCA regional controls on CUDA")
            stage("gca_fit")
            norm, controls, results["norm_controls"] = normalize_gca(
                nu, brainmask, matrix, atlas, info["intensity_scale"])
            del atlas
        else:
            norm, controls, results["norm_controls"] = _tissue_norm(nu, brainmask, tissue)
        save(4, norm)
        save(5, controls)
        del controls
        stage("norm_and_controls")
        if create_presurf:
            from .mesh_cc_gpu import segment_cc
            presurf, results["callosum"] = segment_cc(tissue, norm, normalized=True)
            callosal_image = nib.MGHImage(presurf.cpu().numpy(), original.affine)
            for path in (mri/"aseg.auto.mgz", mri/"aseg.presurf.mgz"):
                nib.save(callosal_image, path)
            stage("callosum")
        brain, results["brain_controls"] = _brain(
            norm, brainmask, (presurf == 2) | (presurf == 41), medial=use_gca)
        save(6, brain)
        stage("brain")
        save(7, _u8(denoise_tensor(brain)))
        stage("denoise")
    results["total_seconds"] = perf_counter() - begin
    return results, presurf


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--weights-dir", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--use-gca", action="store_true",
                        help="Use the registered RB_all atlas and medial WM controls")
    args = parser.parse_args()
    print(json.dumps(run_anatomy(**vars(args)), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
