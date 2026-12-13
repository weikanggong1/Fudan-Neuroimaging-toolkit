"""CUDA estimates for the mesh profile's remaining affine and WM records."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import perf_counter

import nibabel as nib
import numpy as np
import torch
import torch.nn.functional as F

from fnit._transforms import AffineTransform, ImageGeometry, load_lta, same_geometry
from .assets import download_asset
from .mri_em_register import read_gca


_ATLAS = "average/RB_all_2020-01-02.gca"
_MNI152 = "transforms/synthmorph.1.0mm.1.0mm"
_MNI305 = "transforms/synthmorph.mni305"
_OUTPUTS = ("rawavg2orig.lta", f"{_MNI305}/reg.invol_to_targ.lta",
            f"{_MNI305}/reg.targ_to_invol.lta", f"{_MNI152}/reg.invol_to_targ.lta",
            f"{_MNI152}/reg.invol_to_targ.xfm", "transforms/cc_up.lta",
            "transforms/talairach.lta", "segment.dat")


def _inverse_world(transform):
    world = transform.convert(space="world")
    return AffineTransform(np.linalg.inv(world.matrix), source=world.target,
                           target=world.source, space="world")


def _write(path, transform, *, names=None, center=None):
    """Retain FNIT geometry serialization, plus legacy optional LTA fields."""
    transform.save(path)
    if names is not None:
        lines = path.read_text().splitlines()
        names = iter(names)
        for i, line in enumerate(lines):
            if line.startswith("filename ="):
                lines[i] = "filename = " + next(names)
            if center is not None:
                if line.startswith("mean "):
                    lines[i] = "mean      = " + " ".join(f"{n:.4f}" for n in center)
                if line.startswith("sigma "):
                    lines[i] = "sigma     = 10000.0000"
        path.write_text("\n".join(lines) + "\n")


def _format_xfm(world):
    if world.space != "world":
        raise ValueError("MINC XFM requires a scanner-RAS transform")
    rows = [" ".join(f"{v:13.8f}" for v in row) for row in world.matrix[:3]]
    return ("MNI Transform File\n%FNIT orig.mgz to mni152.1.0mm.nii.gz\n\n"
            "Transform_Type = Linear;\nLinear_Transform =\n" + "\n".join(rows) + ";\n")


def _segment_dat(report):
    values = np.asarray([report[k] for k in
                         ("wm_mean", "wm_std", "gm_mean", "gm_std", "wm_low", "gray_hi")])
    wm, sw, gm, sg, low, high = values
    if not np.isfinite(values).all() or min(sw, sg) < 0 or high < low:
        raise ValueError("Invalid white/gray boundary statistics")
    return (f"WM: {wm:.1f} +- {sw:.1f}\nGM: {gm:.1f} +- {sg:.1f}\n"
            f"setting bottom of white matter range to {low:.1f}\n"
            f"setting top of gray matter range to {high:.1f}\n")


def _box_center(mask):
    """FreeSurfer's integer midpoint of a thresholded bounding box."""
    if not mask.any():
        raise ValueError("Empty LTA foreground")
    center = []
    for axis, size in enumerate(mask.shape):
        occupied = mask.any(tuple(i for i in range(3) if i != axis)).int()
        center.append((occupied.argmax() + size - occupied.flip(0).argmax()) // 2)
    return torch.stack(center).tolist()


def _cc_matrix(report):
    rotation = np.asarray(report["voxel_rotation"], np.float64)
    if (rotation.shape != (3, 3) or not np.allclose(rotation.T @ rotation, np.eye(3),
            atol=2e-5, rtol=0) or np.linalg.det(rotation) < 0):
        raise ValueError("Expected a proper CC rotation")
    matrix = np.eye(4)
    matrix[:3, :3] = rotation
    matrix[:3, 3] = report["voxel_translation"]
    matrix[0, 3] += 128 - int(report["best_slice"])
    return matrix


def _gca_samples(atlas, device):
    """FNIT's final -uns 3 sites and single-channel classifiers, selected on CUDA."""
    if (atlas.prior_shape != (128,)*3 or atlas.node_shape != (64,)*3
            or atlas.prior_spacing != 2 or atlas.node_spacing != 4):
        raise ValueError("Expected the fixed 2/4 mm single-channel GCA")
    def tensor(value):
        return torch.as_tensor(value, device=device)

    def groups(offsets, n):
        bounds = tensor(offsets.view(np.int32)).long()
        return torch.repeat_interleave(bounds.diff(), output_size=n)

    labels = tensor(atlas.prior_labels).long()
    probability = tensor(atlas.prior_values)
    cell = groups(atlas.prior_offsets, len(labels))
    n = len(atlas.prior_training)
    best = probability.new_full((n,), -1).scatter_reduce_(0, cell, probability, "amax")
    # In a tie the last label in the atlas wins, matching find_all_sample_sites.
    index = torch.arange(len(labels), device=device)
    winner = cell.new_full((n,), -1).scatter_reduce_(
        0, cell, torch.where(probability == best[cell], index, -1), "amax")
    selected = torch.where(winner >= 0, labels[winner], -1)
    near = (selected > 0).float().view(1, 1, 128, 128, 128)
    for axis in range(3):
        width = tuple(7 if k == axis else 1 for k in range(3))
        near = F.max_pool3d(near, width, 1, tuple(w//2 for w in width))
    unknown = (selected == 0) | (selected == 255) | (selected == 190) | (selected == 191)
    keep = (winner >= 0) & (~unknown | (near.flatten() > 0))
    points = keep.view(128, 128, 128).nonzero()
    tissue = selected[keep]
    node = ((points[:, 0]//2)*64 + points[:, 1]//2)*64 + points[:, 2]//2
    node_labels = tensor(atlas.node_labels).long()
    nodes = groups(atlas.node_offsets, len(node_labels))
    lookup = nodes.new_full((64**3, int(node_labels.max())+1), -1, dtype=torch.int32)
    lookup[nodes, node_labels] = torch.arange(len(nodes), dtype=torch.int32, device=device)
    chosen = lookup[node, tissue].long()
    if (chosen < 0).any():
        raise ValueError("Missing Gaussian classifier at atlas site")
    # Reconstruct node training counts from the first prior in each 2x2x2 box.
    x, y, z = nodes//4096, nodes//64 % 64, nodes % 64
    anchor = ((x*128+y)*128+z)*2
    aligned = (cell & (1 | 128 | 16384)) == 0
    cells = cell[aligned]
    node_at_cell = ((cells//32768)*64 + cells//256 % 64)*64 + cells % 128//2
    classifier = lookup[node_at_cell, labels[aligned]].long()
    p = 0.1 / tensor(atlas.prior_training)[anchor].float().clamp_min(1)
    valid = classifier >= 0
    p[classifier[valid]] = probability[aligned][valid]
    training = (p * tensor(atlas.node_training)[nodes]).int()
    variance = tensor(atlas.node_variances)
    good = ((training == 0) & (variance > 1)) | (training > 5)
    average = variance[good].double().mean().float()
    fix = ((training < 4) & (variance < .1)) | (variance < average/10)
    variance = torch.where(fix, variance + average, variance)
    means = tensor(atlas.node_means)
    wm = ((node_labels == 2) | (node_labels == 41))
    histogram = means.new_zeros(256, dtype=torch.int64)
    histogram.scatter_add_(0, (means[wm]+.5).long().clamp_(0, 255), (p[wm].double()*2**32).round().long())
    return points.float()*2, means[chosen], variance[chosen], best[keep], histogram.argmax()


def _fit(source, initial, samples):
    """Fit a 12-DOF pull map with robust damped Gauss-Newton steps."""
    points, means, variance, prior, _ = samples
    # Center the design to condition translation and rotation similarly.
    design = torch.cat(((points-128)/64, torch.ones_like(points[:, :1])), 1).double()
    pull = torch.linalg.inv(initial)
    theta = torch.cat((64*pull[:3, :3], (128*pull[:3, :3].sum(1)+pull[:3, 3])[:, None]), 1)
    eye = torch.eye(12, dtype=torch.float64, device=source.device)
    scores = []
    for kernel, steps in ((7, 12), (3, 12), (1, 12)):
        data = source[None, None]
        if kernel > 1:
            for axis in range(3):
                size = tuple(kernel if i == axis else 1 for i in range(3))
                data = F.avg_pool3d(data, size, 1, tuple(k//2 for k in size))
        image = data[0, 0]
        channels = torch.stack((image, *torch.gradient(image)))[None]
        var = variance + (kernel*2.)**2

        def sample(matrix, volume):
            xyz = (design @ matrix.T).float()
            grid = (2/255.*xyz.flip(1)-1).view(1, 1, 1, -1, 3)
            return F.grid_sample(volume, grid, align_corners=True)[0, :, 0, 0]

        def cost(matrix):
            residual = sample(matrix, data)[0]-means
            return (prior * torch.log1p(residual.square()/var)).double().mean()

        first = cost(theta)
        for _ in range(steps):
            values = sample(theta, channels)
            err = values[0]-means
            weight = (prior/(var+err.square())).sqrt().double()
            jac = (design[:, None, :]*values[1:].T.double()[:, :, None]).flatten(1)*weight[:, None]
            normal = jac.T @ jac
            rhs = jac.T @ (err.double()*weight)
            delta = torch.linalg.solve(normal + eye*(normal.trace()/1200), rhs).view(3, 4)
            delta = delta / (delta.norm()/4).clamp_min(1)
            choices = torch.stack((theta, theta-delta, theta-.5*delta, theta-.25*delta))
            costs = torch.stack([cost(option) for option in choices.unbind()])
            winner = costs.argmin()
            theta = choices.index_select(0, winner.reshape(1))[0]
            if not winner:
                break
        scores.append([float(first), float(cost(theta))])
    pull[:3, :3] = theta[:, :3]/64
    pull[:3, 3] = theta[:, 3]-128*pull[:3, :3].sum(1)
    result = torch.linalg.inv(pull)
    result[3] = result.new_tensor([0, 0, 0, 1])
    if not torch.isfinite(result).all() or torch.linalg.det(result[:3, :3]) <= 0:
        raise ValueError("Invalid GCA alignment")
    return result.cpu().numpy(), scores


def _volume(mri, name, orig, device):
    image = nib.load(mri/(name+".mgz"))
    if not same_geometry(image, orig):
        raise ValueError(f"{name} does not match orig")
    data = np.asarray(image.dataobj)
    data = np.asarray(data, dtype=data.dtype.newbyteorder("="))
    return torch.as_tensor(data, device=device).contiguous()


@torch.inference_mode()
def fit_gca(root, device, *, weights_dir):
    """Fit and write nu-to-GCA voxel registration, returning matrix, parsed atlas and QA."""
    device = torch.device(device)
    if device.type != "cuda":
        raise ValueError("An explicit CUDA device is required")
    mri = Path(root)/"mri"
    output = mri/"transforms/talairach.lta"
    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    begin = last = perf_counter()
    times = {}

    def stage(name):
        nonlocal last
        torch.cuda.synchronize(device)
        now = perf_counter()
        times[name] = now-last
        last = now

    atlas_file = download_asset(_ATLAS, weights_dir, verify_only=True)
    orig = nib.load(mri/"orig.mgz")
    m305 = load_lta(mri/_MNI305/"aff.lta")
    if orig.shape != (256,)*3 or not same_geometry(m305.source, orig) or m305.space != "world":
        raise ValueError("Unexpected MNI305 initialization geometry")
    tissue = _volume(mri, "aseg.auto_noCCseg", orig, device).int()
    stage("input")
    atlas = read_gca(atlas_file)
    linear = np.asarray(atlas.direction_cosines).reshape(3, 3).T * np.asarray(atlas.voxel_sizes)
    affine = np.eye(4)
    affine[:3, :3] = linear
    affine[:3, 3] = np.asarray(atlas.center_ras)-linear @ (np.asarray(atlas.volume_shape)/2)
    target = ImageGeometry(atlas.volume_shape, affine)
    stage("atlas_decode")
    with torch.cuda.device(device), torch.autocast("cuda", enabled=False):
        samples = _gca_samples(atlas, device)
        masked = torch.where(_volume(mri, "brainmask", orig, device) >= 5, _volume(mri, "nu", orig, device), 0)
        center = _box_center(masked > 70)
        wm = (tissue == 2) | (tissue == 41)
        values = masked[wm & (masked > 0)]
        if not values.numel():
            raise ValueError("No masked white matter for GCA intensity calibration")
        peak = torch.bincount(values.long(), minlength=256).argmax()
        scale = samples[-1].float()/peak
        source = (masked.float()*scale).clamp_(0, 255)
        start = m305.convert(space="voxel", source=orig, target=target)
        stage("atlas_samples")
        fitted, losses = _fit(source, torch.as_tensor(start.matrix, device=device), samples)
        tal = AffineTransform(fitted, source=orig, target=target, space="voxel")
    stage("atlas_registration")
    _write(output, tal, names=("nu.mgz", atlas_file.name), center=center)
    stage("write")
    return fitted, atlas, {
        "atlas": _ATLAS, "sample_count": len(samples[0]), "matrix": fitted.tolist(),
        "method": "MNI305 initialization, robust 12-parameter GCA fit",
        "intensity_scale": float(scale), "loss_before_after": losses,
        "seconds": times, "total_seconds": last-begin,
        "determinant": float(np.linalg.det(fitted[:3, :3]))}


@torch.inference_mode()
def run_transforms(root, device, *, weights_dir, callosum=None, white_matter=None, gca_report=None):
    """Write seven transforms and segment.dat using this subject's own inputs.

    Provide the in-process segment_cc and run_wm reports to avoid repeating
    those calculations. In standalone mode they are recomputed from MRI data.
    """
    device = torch.device(device)
    if device.type != "cuda":
        raise ValueError("An explicit CUDA device is required")
    mri = Path(root)/"mri"
    outputs = [mri/name for name in _OUTPUTS]
    if gca_report is not None:
        saved = load_lta(outputs[6])
        if (saved.space != "voxel" or not same_geometry(saved.source, nib.load(mri/"orig.mgz"))
                or saved.target.shape != (256,)*3 or gca_report.get("atlas") != _ATLAS
                or not np.allclose(saved.matrix, gca_report["matrix"], rtol=0, atol=1e-9)):
            raise ValueError("GCA report does not match saved registration")
    pending = [p for i, p in enumerate(outputs) if i != 6 or gca_report is None]
    if any(path.exists() or path.is_symlink() for path in pending):
        raise FileExistsError("Refusing to overwrite existing transforms or segment.dat")
    begin = last = perf_counter()
    times = {}

    def stage(name):
        nonlocal last
        torch.cuda.synchronize(device)
        now = perf_counter()
        times[name] = now-last
        last = now

    raw = nib.load(mri/"rawavg.mgz")
    orig = nib.load(mri/"orig.mgz")
    if len(raw.shape) != 3 or orig.shape != (256,)*3 or nib.aff2axcodes(orig.affine) != ("L", "I", "A"):
        raise ValueError("Expected single-frame rawavg and 256 cubed LIA orig")

    m305 = load_lta(mri/_MNI305/"aff.lta")
    m152 = load_lta(mri/_MNI152/"reg.targ_to_invol.lta")
    if (m305.space != "world" or m152.space != "voxel" or
            not same_geometry(m305.source, orig) or not same_geometry(m152.target, orig) or
            m152.source.shape != (193, 229, 193)):
        raise ValueError("Unexpected MNI transform direction or volume geometry")
    raw_to_orig = AffineTransform(np.eye(4), source=raw, target=orig, space="world")
    m305_inv, m152_fwd = _inverse_world(m305), _inverse_world(m152)
    stage("geometry")

    if not callosum or "voxel_rotation" not in callosum:
        from .mesh_cc_gpu import segment_cc
        tissue = _volume(mri, "aseg.auto_noCCseg", orig, device).int()
        _, callosum = segment_cc(tissue, _volume(mri, "orig", orig, device))
        del _
    norm = _volume(mri, "norm", orig, device)
    cc = AffineTransform(_cc_matrix(callosum), source=orig, target=orig, space="voxel")
    cc_center = _box_center(norm >= 70)
    stage("callosum")

    stats = (white_matter or {}).get("thresholds", {})
    if "wm_mean" not in stats:
        from .mesh_wm_gpu import _segment
        _, stats = _segment(_volume(mri, "antsdn.brain", orig, device).float().round().byte())
        del _
    summary = _segment_dat(stats)
    stage("segment")
    reused = gca_report is not None
    if not reused:
        _, atlas, gca_report = fit_gca(root, device, weights_dir=weights_dir)
        del atlas
    stage("gca")
    _write(outputs[0], raw_to_orig, names=("rawavg.mgz", "orig.mgz"), center=(0, 0, 0))
    _write(outputs[1], m305)
    _write(outputs[2], m305_inv)
    _write(outputs[3], m152_fwd, names=("orig.mgz", "mni152.1.0mm.nii.gz"))
    outputs[4].write_text(_format_xfm(m152_fwd))
    _write(outputs[5], cc, names=("norm.mgz", "norm.mgz"), center=cc_center)
    outputs[7].write_text(summary)
    stage("write")
    return {"device": str(device), "outputs": ["mri/"+name for name in _OUTPUTS],
            "seconds": times, "total_seconds": last-begin,
            "cc_best_slice": int(callosum["best_slice"]), "boundary": stats,
            "gca": gca_report, "gca_reused": reused}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--weights-dir", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    print(json.dumps(run_transforms(**vars(parser.parse_args())), indent=2, allow_nan=False))
