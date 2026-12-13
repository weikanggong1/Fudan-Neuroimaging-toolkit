"""CUDA morphometry for paired FNIT ico7 surfaces, using the FNIT 8.2 formulas."""

from __future__ import annotations

import math
from pathlib import Path
from time import perf_counter

import nibabel.freesurfer.io as fs
import torch

from .surface_roi_curvature_gpu import _principal_curvatures_tensor
from .surface_thickness_gpu import _normals


def _adjacency(faces, n):
    """Closed, consistently oriented sphere. Pad degree-five rows with self."""
    src = faces.flatten()
    dst = faces.roll(-1, dims=1).flatten()
    keys = (src * n + dst).sort().values
    opposite = (dst * n + src).sort().values
    if not torch.equal(keys, opposite) or (keys[:-1] == keys[1:]).any():
        raise ValueError("expected one edge in each direction for every ico7 edge")
    row, col = keys // n, keys % n
    vertices = torch.arange(n, device=faces.device)
    offsets = torch.searchsorted(row, vertices)
    degree = torch.diff(offsets, append=offsets.new_tensor([len(row)]))
    if ((degree < 5) | (degree > 6)).any() or (row == col).any():
        raise ValueError("ico7 requires vertex degrees of five or six, without loops")
    table = vertices[:, None].expand(-1, 6).clone()
    slot = torch.arange(len(row), device=faces.device) - offsets[row]
    table[row, slot] = col
    return table


def _rings(adj, center, seen):
    """Batched breadth-first search, one row per source (no host graph queries).

    On a subdivided icosahedron shell k has at most 6k vertices. The twelve
    degree-five vertices can only reduce the count. Padding with the source
    is safe because its outgoing edges have all been explored at depth one.
    """
    seen.fill_(2 ** 31 - 1)
    frontier = adj[center[:, 0]]
    seen.scatter_(1, center, 0)
    seen.scatter_(1, frontier, 0)
    shells = [frontier]
    # A candidate wins iff its (hop, slot) is the first visit of this vertex.
    # Integer amin is independent of the order of concurrent edge expansion.
    for hop in range(2, 21):
        candidates = adj[frontier].flatten(1)
        rank = torch.arange(candidates.shape[1], device=adj.device, dtype=torch.int32)
        rank = (rank + 1024 * hop)[None, :].expand_as(candidates)
        seen.scatter_reduce_(1, candidates, rank, "amin", include_self=True)
        first = seen.gather(1, candidates) == rank
        target = torch.cumsum(first, 1, dtype=torch.long).masked_fill_(~first, 0)
        # All discarded entries use a dummy column. Overflow fails rather
        # than silently truncating a mesh that violates the shell bound.
        packed = center.expand(-1, 6 * hop + 1).clone()
        packed.scatter_(1, target, torch.where(first, candidates, center))
        frontier = packed[:, 1:]
        shells.append(frontier)
    return torch.cat(shells, dim=1)


def _thickness(white, pial, normal, adj):
    """FNIT bilateral distance rule with pial normals and same-index fallback."""
    n = len(white)
    size = min(n, 4096)
    result = white.new_empty(n)
    two_hop = adj.new_empty((n, 18))
    seen = torch.empty((size, n), dtype=torch.int32, device=white.device)
    for start in range(0, n, size):
        section = slice(start, min(start + size, n))
        centers = torch.arange(start, section.stop, device=white.device)[:, None]
        neighbors = _rings(adj, centers, seen[:len(centers)])
        local = neighbors[:, :18]
        two_hop[section] = local.masked_fill(local == centers, n).sort(dim=1).values
        w, p = white[section, None], pial[section, None]
        base = normal[section, None]
        same_side = (normal[neighbors] * base).sum(2) >= 0
        direct = torch.linalg.vector_norm(p - w, dim=2).squeeze(1)

        def nearest(delta):
            allowed = same_side & ((delta * base).sum(2) >= 0)
            distance = torch.linalg.vector_norm(delta, dim=2)
            best = distance.masked_fill_(~allowed, torch.inf).amin(1)
            return torch.minimum(direct, best).clamp_max_(5.0)

        a = nearest(pial[neighbors] - w)
        b = nearest(p - white[neighbors])
        result[section] = (a + b) * 0.5
    mask = two_hop != n
    return result, two_hop.masked_fill_(~mask, 0), mask


def _curvature(xyz, normal, adj, two_hop, valid):
    principal = _principal_curvatures_tensor(xyz, normal, two_hop, valid)
    mean = principal.mean(1)
    keep = adj != torch.arange(len(xyz), device=xyz.device)[:, None]
    count = (keep.sum(1) + 1).float()
    for _ in range(10):
        mean = (mean + (mean[adj] * keep).sum(1)) / count
    return mean, principal


def _distribute(faces, share, n):
    values = share.new_zeros(n)
    for col in faces.unbind(1):
        values.index_add_(0, col, share)
    return values


def _areas(xyz, faces):
    a, b, c = xyz[faces].unbind(1)
    twice = torch.linalg.vector_norm(torch.cross(b - a, c - a, dim=1), dim=1)
    return twice * 0.5, _distribute(faces, twice * (0.5 / 3), len(xyz))


def _th3(white, pial, faces):
    # Match surface_roi_gpu.vertex_th3_volume, retaining the ordered corners.
    a, b, c = faces.unbind(1)
    base = pial[a]
    wa, wb, wc = white[a] - base, white[b] - base, white[c] - base
    pb, pc = pial[b] - base, pial[c] - base

    def determinant(x, y, z):
        return (x * torch.cross(y, z, dim=1)).sum(1).abs()

    share = (determinant(wa, wb, wc) + determinant(pb, pc, wb) + determinant(pc, wc, wb)) / 18
    return _distribute(faces, share, len(white))


def _stats(labels, names, faces, thickness, area, white_tri, pial_tri, principal):
    """Ten columns with no-TH3 regional volume, not the TH3 morph map."""
    n = len(labels)
    roi_area = _distribute(faces, (white_tri / 3).double(), n)
    share = thickness[faces].double().mean(1) * (white_tri.double() + pial_tri.double()) / 6
    volume = _distribute(faces, share, n)
    k1, k2 = principal.double().unbind(1)
    a, t = area.double(), thickness.double()
    vals = torch.stack((torch.ones_like(t), roi_area, volume, t, t.square(),
                        ((k1 + k2) / 2).abs() * a, (k1 * k2).abs() * a,
                        a * k1.abs() * (k1.abs() - k2.abs()) / (4 * math.pi),
                        a * (k1 * k2).clamp_min(0) / (4 * math.pi)), dim=1)
    fields = vals.new_zeros((len(names), vals.shape[1])).index_add_(0, labels, vals)
    count = fields[:, 0].clamp_min(1)
    fields[:, 3:7] /= count[:, None]
    fields[:, 4] = (fields[:, 4] - fields[:, 3].square()).clamp_min_(0).sqrt_()
    return fields


@torch.inference_mode()
def measure_surfaces(white, pial, faces):
    """Measure geometry once, before registered DK region assignments are available."""
    n = len(white)
    torch.cuda.synchronize(white.device)
    begin = perf_counter()
    adj = _adjacency(faces, n)
    normal = _normals(pial, faces)
    thickness, two, mask = _thickness(white, pial, normal, adj)
    torch.cuda.synchronize(white.device)
    duration = perf_counter() - begin
    curv, principal = _curvature(white, _normals(white, faces), adj, two, mask)
    pcurv, _ = _curvature(pial, normal, adj, two, mask)
    wt, area = _areas(white, faces)
    pt, parea = _areas(pial, faces)
    return dict(adj=adj, two=two, mask=mask, thickness=thickness, principal=principal,
                wt=wt, pt=pt, area=area, parea=parea, curv=curv, pcurv=pcurv, duration=duration)


@torch.inference_mode()
def metrics(white, pial, faces, labels, names, directory, hemi, *, measured=None):
    """Write seven morph maps and a DK table for one paired ico7 hemisphere.

    Coordinates are CUDA float32 [163842,3] tkRAS mm. The common oriented
    faces and DK indices are CUDA int64. The 36 names must follow the same
    zero-based color-table order as labels. Cortex excludes unknown and
    corpuscallosum. No reference subjects or FreeSurfer binaries are used.
    """
    n = len(white)
    if hemi not in ("lh", "rh") or n != 163842 or white.shape != (n, 3) or pial.shape != white.shape:
        raise ValueError("expected paired lh/rh ico7 surfaces")
    if faces.shape != (2 * n - 4, 3) or labels.shape != (n,) or len(names) != 36:
        raise ValueError("expected ico7 faces and a 36-entry DK color table")
    if not white.is_cuda or any(x.device != white.device for x in (pial, faces, labels)):
        raise ValueError("all tensors must share a CUDA device")
    if white.dtype != torch.float32 or pial.dtype != white.dtype or faces.dtype != torch.long or labels.dtype != torch.long:
        raise ValueError("expected FP32 geometry and int64 triangles and labels")
    if (faces < 0).any() or (faces >= n).any() or (labels < 0).any() or (labels >= len(names)).any():
        raise ValueError("invalid vertex or annotation index")
    if not torch.isfinite(white).all() or not torch.isfinite(pial).all():
        raise ValueError("nonfinite vertex coordinates")
    names = [x.decode() if isinstance(x, bytes) else x for x in names]
    valid = [x.lower() not in {"unknown", "corpuscallosum", "medial_wall"} for x in names]
    if sum(valid) != 34 or len(set(names)) != 36:
        raise ValueError("expected 34 DK regions plus unknown and corpuscallosum")
    cortex = torch.tensor(valid, device=white.device)[labels]
    torch.cuda.synchronize(white.device)
    begin = perf_counter()
    geo = measure_surfaces(white, pial, faces) if measured is None else measured
    thickness, principal, duration = (geo[k] for k in ("thickness", "principal", "duration"))
    wt, pt, area, parea, curv, pcurv = (geo[k] for k in ("wt", "pt", "area", "parea", "curv", "pcurv"))
    maps = {"thickness": thickness, "area": area, "area.pial": parea,
            "area.mid": (area + parea) * 0.5, "volume": _th3(white, pial, faces) * cortex,
            "curv": curv, "curv.pial": pcurv}
    stats = _stats(labels, names, faces, thickness, area, wt, pt, principal)
    if not torch.isfinite(torch.stack(list(maps.values()))).all() or not torch.isfinite(stats).all():
        raise ValueError("nonfinite morphometry")
    lines = ["# FNIT CUDA ico7 morphometry", f"# hemi {hemi}",
             "# AnnotationFile label/" + hemi + ".aparc.annot",
             "# NTableCols 10",
             "# ColHeaders StructName NumVert SurfArea GrayVol ThickAvg ThickStd MeanCurv GausCurv FoldInd CurvInd"]
    regions = {}
    for name, include, row in zip(names, valid, stats.tolist()):
        num, surface, vol, mean, std, cm, cg, fold, intrinsic = row
        if not include or num == 0:
            continue
        lines.append(f"{name:<40}  {int(num):5d}  {surface:5.0f}  {vol:5.0f}  "
                     f"{mean:5.3f} {std:5.3f}  {cm:8.3f}  {cg:8.3f}  {fold:7.0f}  {intrinsic:6.1f}")
        regions[name] = {"vertices": int(num), "white_area_mm2": surface,
                         "thickness_mm": mean, "thickness_std_mm": std}
    root = Path(directory)
    for subdir in ("surf", "stats"):
        (root / subdir).mkdir(exist_ok=True, parents=True)
    for key, data in maps.items():
        fs.write_morph_data(str(root / "surf" / f"{hemi}.{key}"), data.cpu().numpy(), fnum=len(faces))
    (root / "stats" / f"{hemi}.aparc.stats").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return {"hemi": hemi, "n_vertices": n, "maps": list(maps),
            "thickness": "bidirectional, pial normals, 20 hops, 5 mm per direction",
            "volume": "TH3 over DK cortex for morph; no-TH3 for regional table",
            "thickness_with_adjacency_seconds": duration,
            "metrics_and_write_seconds": perf_counter() - begin,
            "n_regions": len(regions), "regions": regions}
