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


@torch.no_grad()
def repair_embedded(white, pial, solver, defects, filled):
    """Fit the current subject's surfaces, then recheck all triangles on CUDA."""
    if (not white.is_cuda or white.ndim != 3 or white.shape[0] != 2 or white.shape[-1] != 3
            or white.shape != pial.shape or filled.shape != (256,)*3 or defects.shape != filled.shape
            or any(x.device != white.device for x in (pial, defects, filled))
            or defects.dtype != torch.int32 or filled.dtype not in (torch.uint8, torch.int32)
            or defects.min() < 0 or defects.max() >= 3000):
        raise ValueError("invalid CUDA surfaces or defect volumes")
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
    if not any(item["proposed_vertices"] for item in report.values()):
        return (white, pial), report, None
    surfaces, screen = solver.finish((white, pial), (w, p), refinement=True)
    for i, name in enumerate(("lh", "rh")):
        for k, old, new in zip(("white", "pial"), (white, pial), surfaces):
            delta = (old[i]-new[i]).norm(dim=1)
            report[name][k+"_max_mm"] = float(delta.max())
            report[name][k+"_changed"] = int((delta > 0).sum())
    return surfaces, report, screen
