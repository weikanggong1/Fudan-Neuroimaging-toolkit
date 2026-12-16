"""Subject-specific, orientation-preserving ico7 spherical maps on CUDA."""
import math
from time import perf_counter

import nibabel.freesurfer.io as fs
import numpy as np
import tifffile
import torch
from torch.nn import functional as F

from .mesh_wm_labels_gpu import closest
from .mris_register_atlas import sample_atlas_on_canonical_sphere
from .surface_jacobian_gpu import jacobian_values


def _normalize(x):
    return F.normalize(x, dim=-1)


def _standard(x):
    return ((x - x.mean(0)) / x.std(0).clamp_min(1e-5)).clamp(-3, 3)


def _orientation(x, faces):
    a, b, c = x[faces].unbind(1)
    return (torch.linalg.cross(b-a, c-a) * a).sum(-1)


def _bounded(source, proposed, faces, fraction=.10):
    """Backtrack locally, then globally. No flipped or collapsed triangles."""
    proposed = _normalize(proposed)
    reference = _orientation(source, faces)
    for _ in range(12):
        bad = ~(_orientation(proposed, faces) / reference >= fraction)
        if not bad.any():
            return proposed
        mark = torch.zeros(len(proposed), dtype=torch.bool, device=proposed.device)
        mark[faces[bad].flatten()] = True
        proposed = _normalize(torch.where(mark[:, None], torch.lerp(source, proposed, .65), proposed))
    for _ in range(12):
        proposed = _normalize(source + proposed)
        if (_orientation(proposed, faces) / reference >= fraction).all():
            return proposed
    raise ValueError("Could not produce an orientation-preserving spherical map")


def _ico(directory, device):
    with np.load(directory / "fsaverage_ico.npz", allow_pickle=False) as a:
        unit = _normalize(torch.as_tensor(a["sphere"], device=device).float())
        parents = [torch.as_tensor(a[f"parents_{k}"], device=device).long() for k in range(7)]
        faces = [torch.as_tensor(a[f"faces_{k}"], device=device).long() for k in range(8)]
        parcels = [torch.as_tensor(a[h + "_aparc"], device=device).long() for h in ("lh", "rh")]
    return unit, parents, faces, parcels


def _pyramid(features, parents):
    values = {7: features}
    for level in range(6, 1, -1):
        ids = parents[level]
        n = len(features) - len(ids)
        # A midpoint contributes half to each parent. Use FP64 for the
        # reduction of the low-degree, unordered edge list.
        total = features[:n].double()
        for col in ids.T:
            total.index_add_(0, col, .5 * features[n:].double())
        count = torch.bincount(ids.flatten(), minlength=n)
        features = (total / (1 + .5 * count[:, None])).float()
        values[level] = features
    return values


def _lift(delta, ids):
    return torch.cat((delta, .5 * (delta[ids[:, 0]] + delta[ids[:, 1]])))


def _grid(unit):
    """Map an equirectangular chart onto the original ico7 ordering."""
    u = torch.arange(256, device=unit.device) * (math.pi / 256)
    v = torch.arange(512, device=unit.device) * (math.pi / 256)
    az, polar = torch.meshgrid(v, u, indexing="ij")
    points = torch.stack((az.cos()*polar.sin(), az.sin()*polar.sin(), polar.cos()), -1)
    _, idx = closest(points.view(-1, 3) * 100, unit * 100)
    if (idx < 0).any():
        raise ValueError("missing ico7 grid samples")
    return idx.view(512, 256)


def _chart(data, radius):
    frame = data.permute(2, 0, 1)[None]
    if radius:
        frame = F.pad(frame, (0, 0, radius, radius), mode="circular")
        frame = F.pad(frame, (radius, radius, 0, 0), mode="replicate")
        frame = F.avg_pool2d(frame, (1, 2*radius+1), 1)
        frame = F.avg_pool2d(frame, (2*radius+1, 1), 1)
    return torch.cat((frame, frame[:, :, :1]), dim=2)


def _sample(x, chart):
    u, v, w = x.unbind(-1)
    # Keep the polar singularity outside the angular derivatives.
    theta = torch.atan2(v, u + 1e-7).remainder(2*math.pi) / math.pi - 1
    phi = torch.acos(w.clamp(-.999999, .999999)) * (512 / (255 * math.pi)) - 1
    # Explicit bilinear interpolation on the periodic chart. Only the grid
    # needs gradients. Avoid the unordered CUDA grid_sample backward.
    image = chart[0].permute(1, 2, 0)
    row = ((theta + 1) * .5 * (image.shape[0] - 1)).clamp(0, image.shape[0]-1)
    col = ((phi + 1) * .5 * (image.shape[1] - 1)).clamp(0, image.shape[1]-1)
    i, j = row.long().clamp_max(image.shape[0]-2), col.long().clamp_max(image.shape[1]-2)
    x, y = (col-j)[:, None], (row-i)[:, None]
    top = torch.lerp(image[i, j], image[i, j+1], x)
    bottom = torch.lerp(image[i+1, j], image[i+1, j+1], x)
    return torch.lerp(top, bottom, y)


def _anatomical_metric(xyz, triangles, start, end, unit_length):
    """Use relative smoothwm edge lengths and areas at one pyramid level.

    Keep a contribution from the original sphere metric. Each feature is
    internally normalized so head size does not determine the regularizer.
    """
    length = (xyz[start] - xyz[end]).norm(dim=1)
    a, b, c = xyz[triangles].unbind(1)
    size = torch.linalg.cross(b - a, c - a).norm(dim=1)
    mean_length, mean_size = length.mean(), size.mean()
    if not (torch.isfinite(mean_length) & torch.isfinite(mean_size)
            & (mean_length > 0) & (mean_size > 0)):
        raise ValueError("invalid smoothwm metric")
    edge = unit_length * (.60 + .40 * (length / mean_length).clamp(.45, 1.85))
    area = .65 + .35 * (size / mean_size).clamp(.30, 2.)
    return edge, area


def _surface_paths(smooth, parents):
    """Intrinsic edge lengths at each subdivision, in parent edge order.

    A coarse edge traverses the two fine edges joined at its midpoint. Using
    the original smooth white matter mesh retains the route around a sulcus
    even when the endpoints approach one another in Euclidean space.
    """
    if not torch.isfinite(smooth).all():
        raise ValueError("nonfinite smoothwm coordinates")
    n = len(smooth)
    distance = {}
    valid = torch.tensor(True, device=smooth.device)
    for k in range(len(parents) - 1, 1, -1):
        pairs = parents[k]
        midpoint = torch.arange(n - len(pairs), n, device=smooth.device)
        if k == len(parents) - 1:
            a, b = pairs.unbind(1)
            middle = smooth[midpoint]
            distance[k] = ((smooth[a] - middle).norm(dim=1)
                           + (smooth[b] - middle).norm(dim=1))
        else:
            fine = parents[k + 1]
            # The midpoint comes after both of its parents in the ico mesh.
            keys = fine.amin(1) * len(smooth) + fine.amax(1)
            ordered, order = keys.sort()
            halves = pairs * len(smooth) + midpoint[:, None]
            indices = torch.searchsorted(ordered, halves).clamp_max(len(order) - 1)
            valid = valid & (ordered[indices] == halves).all()
            slots = order[indices]
            distance[k] = distance[k + 1][slots].sum(1)
        n -= len(pairs)
    if not valid:
        raise ValueError("missing child edge in ico hierarchy")
    if not (distance[2].sum() > 0):
        raise ValueError("collapsed smoothwm paths")
    return distance


def _orient_native(x, inflated):
    """Fit a proper rotation to the subject's inflated surface in surface RAS."""
    if inflated.shape != x.shape or not torch.isfinite(inflated).all():
        raise ValueError("invalid inflated coordinates")
    directions = _normalize(_standard(inflated))
    u, singular, vh = torch.linalg.svd(x.double().T @ directions.double())
    if not (singular[-1] > 1e-8 * singular[0]):
        raise ValueError("degenerate inflated orientation")
    u[:, -1] *= torch.linalg.det(u @ vh).sign()
    # Keep a rotation independent of the current CUDA matmul precision.
    return _normalize((x.double() @ (u @ vh)).to(x.dtype))


def _native_map(unit, parents, faces, smooth):
    """Fit intrinsic path lengths on the unit sphere, from ico2 to ico6."""
    lengths = _surface_paths(smooth, parents)
    x = unit[:162]
    for k in range(2, 7):
        ind = faces[k]
        ref = unit[:10 * 4**k + 2]
        if k > 2:
            x = _normalize(ref + _lift(x - unit[:len(x)], parents[k-1]))
        a, b = parents[k].unbind(1)
        mean_edge = (ref[a] - ref[b]).norm(dim=1).mean()
        target = lengths[k] / lengths[k].mean().clamp_min(1e-8)
        area = _orientation(ref, ind)
        m, v = torch.zeros_like(x), torch.zeros_like(x)
        steps = 28
        for t in range(steps):
            x = x.detach().requires_grad_()
            y = _normalize(x)
            strain = (y[a] - y[b]).norm(dim=1) / mean_edge - target
            ratio = _orientation(y, ind) / area
            loss = strain.square().mean() + 16 * F.relu(.36 - ratio).square().mean()
            grad, = torch.autograd.grad(loss, x)
            with torch.no_grad():
                m.lerp_(grad, .19)
                v.lerp_(grad.square(), .08)
                rate = .121 / 2**k * (1 - .92 * t / steps)
                x = _normalize(x - rate * m / (v.sqrt() + 1e-10))
        x = _bounded(ref, x.detach(), ind)
    return _bounded(unit, unit + _lift(x - unit[:len(x)], parents[6]), faces[7])


def _fit(unit, parents, faces, subject, target, anatomy):
    """Coarse-to-fine spherical relaxation with a local strain penalty."""
    x = unit[:162]
    for k in range(2, 7):
        ind = faces[k]
        ref = unit[:10 * 4**k + 2]
        # The atlas is expressed on the ordered reference ico grid. Keep the
        # local atlas deformation independent of the native expansion.
        if k > 2:
            x = _normalize(ref + _lift(x - unit[:len(x)], parents[k-1]))
        start, end = ind.flatten(), ind.roll(-1, 1).flatten()
        source = subject[k]
        area0 = _orientation(ref, ind)
        edge0 = (ref[start] - ref[end]).norm(dim=1)
        width = 1.1 / (2 ** k)
        radius = {2: 11, 3: 7, 4: 4, 5: 2, 6: 1}[k]
        # Two box filters approximate a smooth low-pass on the periodic
        # chart. Remove the duplicate azimuth seam between passes.
        coarse = _chart(target, max(1, radius // 2))[0, :, :-1].permute(1, 2, 0)
        chart = _chart(coarse, radius)
        features = torch.cat((_standard(source[:, :2]), source[:, 2:]), 1)
        weight = 0.10 if k < 4 else (.22 if k == 4 else 1.3)
        inflated_weight = min(1., 2.**(3-k))
        # Normalize anatomical lengths and face areas per resolution.
        # Penalize subject-specific compression while preserving unit ico7 winding.
        edge0, desired = _anatomical_metric(anatomy[k], ind, start, end, edge0)
        iterations = 46 if k < 5 else 34
        m, v = torch.zeros_like(x), torch.zeros_like(x)
        for t in range(iterations):
            x = x.detach().requires_grad_()
            y = _normalize(x)
            ratio = _orientation(y, ind) / area0
            strain = (y[start]-y[end]).norm(dim=1) / edge0 - 1
            barrier = F.relu(.36 - ratio).square().mean()
            samples = _sample(y, chart)
            # Use the local variance of the folding atlas to weight each
            # feature. Hold the weights fixed during differentiation so
            # moving towards a high-variance region cannot reduce loss.
            diff = samples[:, :-3] - features
            confidence = (2 / (1 + samples[:, -3:].detach())).clamp(.3, 2.)
            data = ((diff[:, 0].square() * confidence[:, 0]).mean()
                    + weight * (diff[:, 1].square() * confidence[:, 1]).mean()
                    + .25 * diff[:, 2:-1].square().sum(1).mean()
                    + inflated_weight * (diff[:, -1].square() * confidence[:, 2]).mean())
            # Penalize local stretch and changes of area more strongly than
            # the absolute template position, especially around small parcels.
            loss = (data + 5.4*strain.square().mean() + 1.8*(ratio-desired).square().mean()
                    + 32*barrier + 0.5*(y-ref).square().sum(1).mean())
            grad, = torch.autograd.grad(loss, x)
            with torch.no_grad():
                m.lerp_(grad, .19)
                v.lerp_(grad.square(), .08)
                rate = .09 * width * (.08 + .92 * (1 - t/iterations))
                x = _normalize(x - rate * m / (v.sqrt() + 1e-10))
        x = _bounded(ref, x.detach(), ind)
    return _bounded(unit, unit + _lift(x - unit[:len(x)], parents[6]), faces[7])


def _write_sphere(path, positions, faces, info):
    fs.write_geometry(str(path), (100 * positions).cpu().numpy(), faces,
                      create_stamp="FNIT CUDA ico7 spherical fit", volume_info=info)


@torch.inference_mode(False)
def register_spheres(root, assets, weights, device, *, initial_labels=None, curvatures=None):
    """Register from the subject's own folding, sulc and volumetric DK votes."""
    folder = root / "surf"
    unit, parents, faces, parcels = _ico(assets, device)
    grid = _grid(unit)
    out = {}
    for index, hemi in enumerate(("lh", "rh")):
        tick = perf_counter()
        white, f, info = fs.read_geometry(folder / f"{hemi}.white", read_metadata=True)
        if not torch.equal(torch.as_tensor(f.astype("int64"), device=device), faces[7]):
            raise ValueError("sphere registration requires the original ordered ico7 connectivity")
        inflated, inflated_faces = fs.read_geometry(folder / f"{hemi}.inflated")
        if inflated.shape != white.shape or not np.array_equal(f, inflated_faces):
            raise ValueError("inflated must have the white mesh vertex count and face order")
        x = torch.as_tensor(inflated, dtype=torch.float32, device=device)

        def morph(key):
            data = fs.read_morph_data(folder / f"{hemi}.{key}").astype("f")
            return torch.as_tensor(data, device=device)
        sulc = morph("sulc")
        smooth, smooth_faces = fs.read_geometry(folder / f"{hemi}.smoothwm")
        if smooth.shape != white.shape or not np.array_equal(f, smooth_faces):
            raise ValueError("smoothwm must have the white mesh vertex count and face order")
        smooth = torch.as_tensor(smooth.astype("f"), device=device)
        intrinsic = _native_map(unit, parents, faces, smooth)
        sphere = _orient_native(intrinsic, x)
        curv = morph("curv") if curvatures is None else curvatures[index]
        if initial_labels is None:
            labels = fs.read_annot(root / "label" / f"{hemi}.aparc.annot")[0]
            ids = torch.as_tensor(labels.astype("int64"), device=device).clamp_min(0)
        else:
            ids = initial_labels[index]
        if (ids.shape != sulc.shape or curv.shape != sulc.shape or ids.dtype != torch.long
                or ids.device != sulc.device or curv.device != sulc.device):
            raise ValueError("registration inputs must match the ordered hemisphere")
        if (folder / f"{hemi}.inflated.H").is_file():
            inflated_h = morph("inflated.H")
        else:
            # Earlier standalone inputs contained only the inflated mesh.
            from .mesh_folding_gpu import _Context
            inflated_h = _Context(faces[7], len(x)).continuous(x)["H"]
        subject = torch.cat((sulc[:, None], curv[:, None], F.one_hot(ids, 36).float(),
                             _standard(inflated_h)[:, None]), 1)
        path = weights / "average" / f"{hemi}.folding.atlas.acfb40.noaparc.i12.2016-08-02.tif"
        frames = torch.as_tensor(tifffile.imread(path).view("f"), device=device)
        # Each atlas feature is stored as a mean, variance, and count frame.
        variance = frames[[4, 7, 1]]
        relative = variance / variance.mean((1, 2), keepdim=True).clamp_min(1e-8)
        target = torch.cat((_standard(frames[3].flatten()).view(512, 256, 1),
                            _standard(frames[6].flatten()).view(512, 256, 1),
                            F.one_hot(parcels[index][grid], 36).float(),
                            _standard(frames[0].flatten()).view(512, 256, 1),
                            relative.permute(1, 2, 0)), 2)
        reg = _fit(unit, parents, faces, _pyramid(subject, parents), target, _pyramid(smooth, parents))
        if not torch.isfinite(sphere).all() or not torch.isfinite(reg).all():
            raise ValueError("invalid spherical fit")
        for name, points in (("sphere", sphere), ("sphere.reg", reg)):
            _write_sphere(folder / f"{hemi}.{name}", points, f, info)
        jacobian = jacobian_values(white, (reg*100).detach().cpu().numpy(), f, device=str(device))
        fs.write_morph_data(folder / f"{hemi}.jacobian_white", jacobian)
        avg = sample_atlas_on_canonical_sphere(100 * reg, frames[6])
        row, col = faces[7].flatten(), faces[7].roll(-1, 1).flatten()
        count = 1 + torch.bincount(row, minlength=len(avg))
        for _ in range(5):
            avg = avg.double().index_add_(0, row, avg[col].double()).float() / count
        fs.write_morph_data(folder / f"{hemi}.avg_curv", avg.cpu().numpy())
        ref = _orientation(unit, faces[7])
        check = {}
        for name, xyz in (("native", sphere), ("registered", reg)):
            ratio = _orientation(xyz, faces[7]) / ref
            check[name] = dict(flips=int((ratio <= 0).sum()), min_area_ratio=float(ratio.min()),
                               max_area_ratio=float(ratio.max()))
        for name, xyz in (("template", unit), ("registered", reg)):
            for feature, frame, values in (("sulc", 3, sulc), ("curv", 6, curv)):
                sampled = sample_atlas_on_canonical_sphere(100 * xyz, frames[frame])
                check[f"{name}_{feature}_r"] = float(torch.corrcoef(torch.stack((sampled, values)))[0, 1])
        check["seconds"] = perf_counter()-tick
        out[hemi] = check
    return out
