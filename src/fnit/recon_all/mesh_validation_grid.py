"""Conservative broad phase for closed, millimetre-scale T1 surface meshes."""
from __future__ import annotations

import numpy as np
import torch

from .topology_triangle_plane_filter import _torch_one_plane


def _starts(counts):
    return counts.cumsum(0) - counts


@torch.no_grad()
def _grid_pairs(triangles, faces, *, device, block_size=262144):
    """Return every unresolved pair exactly once, smaller face number first.

    A triangle occupies every 1-mm cell in its closed bounding box. Two
    overlapping boxes have a unique first shared cell (componentwise maximum
    of the lower corners). This avoids a global sort of pairs and puts no
    fixed limit on vertices, faces per cell or neighbours per face.
    """
    if not len(faces):
        return np.empty((0, 2), dtype=np.int64)
    tri = torch.as_tensor(triangles, device=device, dtype=torch.float64)
    ids = torch.as_tensor(faces, device=device, dtype=torch.int64)
    low, high = tri.amin(1), tri.amax(1) + 1.e-5
    # Bounds prevent integer overflow on invalid files. No bin truncation.
    if not bool((torch.isfinite(tri) & (tri.abs() < 1.e5)).all()):
        raise ValueError("Expected finite surface coordinates in mm")
    first = low.floor().long()
    extent = high.floor().long() - first + 1
    counts = extent.prod(1)
    n = int(counts.sum())
    if n > 16_000_000:
        raise ValueError("Surface boxes exceed the single-T1 validation memory budget")
    rows = torch.arange(len(ids), device=device)
    index = torch.repeat_interleave(rows, counts, output_size=n)
    offset = torch.arange(n, device=device) - _starts(counts)[index]
    x, y, _ = extent[index].unbind(1)
    delta = torch.stack((offset % x, (offset // x) % y, offset // (x*y)), 1)
    # All coordinates lie within (-100000,100000) and fit in 18 bits.
    stride = first.new_tensor([1, 1 << 18, 1 << 36])
    key = ((first[index] + delta) * stride).sum(1)
    keys, order = key.sort(stable=True)
    index = index[order]
    pos = torch.arange(n, device=device)
    changed = torch.cat((keys.new_ones(1, dtype=torch.bool), keys[1:] != keys[:-1]))
    earlier = pos - torch.where(changed, pos, 0).cummax(0).values
    ends = earlier.cumsum(0)
    total = int(ends[-1])
    kept = []
    for i in range(0, total, block_size):
        rank = torch.arange(i, min(i + block_size, total), device=device)
        cur = torch.searchsorted(ends, rank, right=True)
        other = cur - (ends[cur] - rank)
        a, b = index[other], index[cur]
        shared = torch.maximum(first[a], first[b])
        use = (shared * stride).sum(1) == keys[cur]
        use &= ((low[a] <= high[b]) & (low[b] <= high[a])).all(1)
        use &= ~(ids[a, :, None] == ids[b, None, :]).any(dim=(1, 2))
        ab = torch.stack((a, b), 1)[use]
        u, v = tri[ab[:, 0]], tri[ab[:, 1]]
        separated = _torch_one_plane(u, v) | _torch_one_plane(v, u)
        kept.append(ab[~separated])
    return torch.cat(kept, 0).cpu().numpy() if kept else np.empty((0, 2), np.int64)


def mark_mesh_intersections(vertices, faces, *, device):
    """Reuse the original sphere bound and exact coplanar/interval predicates."""
    from .mris_remove_intersection_python import _triangles_intersect
    vertices = np.asarray(vertices, dtype=np.float64)
    faces = np.asarray(faces, dtype=np.int32)
    triangles = vertices[faces]
    pairs = _grid_pairs(triangles, faces, device=device)
    hit = np.zeros(len(faces), dtype=bool)
    if pairs.size:
        centers = triangles.mean(axis=1)
        radii = np.linalg.norm(triangles - centers[:, None], axis=2).max(axis=1)
        a, b = pairs.T
        near = np.sum((centers[a] - centers[b])**2, axis=1) <= (radii[a]+radii[b]+1e-5)**2
        for a, b in pairs[near]:
            if _triangles_intersect(triangles[a], triangles[b]):
                hit[a] = hit[b] = True
    marked = np.zeros(len(vertices), dtype=bool)
    marked[faces[hit].ravel()] = True
    return marked, int(hit.sum())
