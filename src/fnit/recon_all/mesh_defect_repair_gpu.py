"""Local cortical surface repair at narrow, deeply embedded WM defects."""
from __future__ import annotations

import torch
from torch.nn import functional as F


def _embedded(defects, filled, side):
    """Select only defects whose nonwhite portion is surrounded by same-side WM."""
    in_side = (defects > 1000*(side+1)) & (defects < 1000*(side+2))
    gaps = in_side & (filled == 0)
    if not gaps.any():
        return None, 0
    # Fraction inside a 9 mm box around each gap voxel. Work in separable
    # passes and sum integer occupancy counts for order-independent decisions.
    density = (filled == (255 if side == 0 else 127))[None, None].float()
    for i in range(3):
        k = tuple(9 if j == i else 1 for j in range(3))
        density = F.avg_pool3d(density, k, 1, tuple(j//2 for j in k), divisor_override=1)
    ids = defects[gaps].long()
    size = torch.bincount(ids, minlength=3000)
    occupied = torch.zeros_like(size).index_add_(0, ids, density[0, 0][gaps].long())
    # Ignore isolated voxels and superficial folds. These tests never use
    # a voxel position, atlas parcel, or a case-specific cutoff.
    chosen = (size >= 27) & (3 * occupied > 2 * 729 * size)
    count = int(chosen.sum())
    if not count:
        return None, 0
    return in_side & chosen[defects.long()], count


def _near_defect(region, xyz):
    """Return vertices within a 3 mm ball on the unit-spaced LIA grid."""
    x, y, z = xyz.unbind(1)
    vox = torch.stack((128-x, 128-z, 128+y), 1).round().long()
    d = torch.arange(-3, 4, device=xyz.device)
    offsets = torch.cartesian_prod(d, d, d)
    offsets = offsets[offsets.square().sum(1) <= 9]
    touched = torch.zeros_like(region)
    for points in torch.nonzero(region).split(2048):
        # Duplicate writes to the same voxel would break deterministic mode.
        ijk = (points[:, None] + offsets[None]).reshape(-1, 3).clamp_(0, 255)
        linear = (ijk[:, 0] * 256 + ijk[:, 1]) * 256 + ijk[:, 2]
        touched.view(-1)[linear.unique()] = True
    return touched[tuple(vox.clamp(0, 255).T)]


def _relax(white, pial, graph, mask):
    """Relax both surfaces in the same patch, holding its boundary fixed."""
    idx = torch.where(mask)[0]
    neighbors, degree = graph.neighbors[7]
    adj, n = neighbors[idx], degree[idx, None]
    points = torch.cat((white, pial), 1)
    for _ in range(64):
        values = points[adj]
        values[:, -1] *= (n == 6)
        points[idx] = torch.lerp(points[idx], values.sum(1) / n, .8)
    return points.split(3, 1)


def _edge_offsets(samples, anchor):
    """Find white-to-grey crossings in a column sampled every 0.25 mm."""
    center = samples[:, 2:-2]
    inner, outer = samples[:, :-4], samples[:, 4:]
    position = torch.linspace(-2., 2., 17, device=samples.device)
    # The two measurements straddle the proposed border by 0.5 mm.
    crossing = (inner >= anchor) & (outer < anchor)
    likelihood = torch.exp(-((center-anchor)/10).square() - .5*position.square())
    weight = torch.where(crossing, (inner-outer)*likelihood, 0.)
    return (position*weight).sum(1) / weight.sum(1).clamp_min(.001)


def _follow_edge(white, pial, original_white, graph, mask, volume):
    """Refine a relaxed patch from its own white-border profile and local normals."""
    from .mesh_refinement_gpu import _sample
    from .surface_thickness_gpu import _normals

    idx = torch.where(mask)[0]
    x = white[idx]
    normal = _normals(white, graph.faces)[idx]
    pial_normal = _normals(pial, graph.faces)[idx]

    def intensity(points):
        return _sample(volume, points.reshape(1, -1, 1, 3)).reshape(points.shape[:-1])

    anchor = intensity(original_white[idx]).median()
    grid = torch.linspace(-2.5, 2.5, 21, device=x.device)
    profile = intensity(x[:, None] + normal[:, None]*grid[:, None])
    offset = _edge_offsets(profile, anchor)
    step = offset[:, None]*normal
    # A weighted average may lie in a valley between crossings. Verify it again.
    inner = intensity(x+step-.5*normal)
    outer = intensity(x+step+.5*normal)
    accept = ((inner >= anchor) & (outer < anchor)
              & ((inner-outer) > (profile[:, 8]-profile[:, 12])))
    step = step * accept[:, None]
    # Smooth the correction vectors while holding all exterior vertices fixed.
    neighbors, degree = graph.neighbors[7]
    adjacent, count = neighbors[idx], degree[idx, None]
    valid = torch.arange(6, device=x.device)[None, :] < count
    move = torch.zeros_like(white)
    move[idx] = step
    for _ in range(3):
        mean = (move[adjacent]*valid[:, :, None]).sum(1)/count
        move[idx] = .5*(move[idx]+mean)
    delta = move[idx]
    # Only the component advancing toward the pial surface can compress the ribbon.
    outward = (delta*pial_normal).sum(1).clamp_min(0.)
    white[idx] += delta
    pial[idx] += pial_normal*outward[:, None]
    return dict(white_target=float(anchor), supported_vertices=int((accept & (offset != 0)).sum()),
                max_profile_step_mm=float(delta.norm(dim=1).max()))


@torch.no_grad()
def repair_embedded(white, pial, solver, defects, filled, *, volume=None):
    """Fit the current subject's surfaces, then recheck all triangles on CUDA."""
    if (not white.is_cuda or white.ndim != 3 or white.shape[0] != 2 or white.shape[-1] != 3
            or white.shape != pial.shape or filled.shape != (256,)*3 or defects.shape != filled.shape
            or any(x.device != white.device for x in (pial, defects, filled))
            or defects.dtype != torch.int32 or filled.dtype not in (torch.uint8, torch.int32)
            or defects.min() < 0 or defects.max() >= 3000):
        raise ValueError("invalid CUDA surfaces or defect volumes")
    if volume is not None and (volume.device != white.device or volume.shape != defects.shape
                               or volume.dtype != torch.uint8):
        raise ValueError("expected the CUDA uint8 1-mm surface placement image")
    report = {}
    w, p = white.clone(), pial.clone()
    for side, name in enumerate(("lh", "rh")):
        region, count = _embedded(defects, filled, side)
        record = report[name] = dict(embedded_regions=count, proposed_vertices=0)
        if not count:
            continue
        mask = _near_defect(region, white[side])
        count = int(mask.sum())
        record["proposed_vertices"] = count
        if count:
            w[side], p[side] = _relax(white[side], pial[side], solver.graph, mask)
            if volume is not None:
                record["profile"] = _follow_edge(
                    w[side], p[side], white[side], solver.graph, mask, volume)
    if not any(item["proposed_vertices"] for item in report.values()):
        return (white, pial), report, None
    surfaces, screen = solver.finish((white, pial), (w, p), refinement=True)
    for i, name in enumerate(("lh", "rh")):
        for k, old, new in zip(("white", "pial"), (white, pial), surfaces):
            delta = (old[i]-new[i]).norm(dim=1)
            report[name][k+"_max_mm"] = float(delta.max())
            report[name][k+"_changed"] = int((delta > 0).sum())
    return surfaces, report, screen
