"""有序修复的全顶点分支。每个候选独立分配局部邻接，按原序检查每一条边。"""
import time

import numpy as np
from numba import njit

from .topology_preflight_python import _edge_intersects


@njit(cache=True, fastmath=False, inline="always")
def _det(p, q, r):
    return (p[0] * (q[1]*r[2] - q[2]*r[1])
            + p[1] * (q[2]*r[0] - q[0]*r[2])
            + p[2] * (q[0]*r[1] - q[1]*r[0]))


@njit(cache=True, fastmath=False)
def _ordered(xyz, scan, valid, rip, edges, order, used, offsets, ends, adjacent):
    # For coordinates bounded by 1024, 64*eps64*1024**3 < 1.6e-5.
    # Guard the original 1e-7 branch against roundoff in both evaluations.
    # Use the exact original routine for uncertain signs or larger coordinates.
    points = xyz.astype(np.float64)
    bounded = len(points) == 0 or np.max(np.abs(points)) <= 1024.
    hits = np.full((len(edges), 2), -2, np.int32)
    accepted = np.empty(len(edges), np.int32)
    count = calls = tested = 0
    for ei in order:
        a, b = edges[ei, 0], edges[ei, 1]
        if (used[ei] != 0 and used[ei] != 2) or rip[a] or rip[b]:
            continue
        calls += 1
        hit = False
        for v in scan:
            if v == a or v == b:
                continue
            for j in range(offsets[v], ends[v]):
                w = adjacent[j]
                if w == a or w == b or not valid[w]:
                    continue
                tested += 1
                t0 = _det(points[a], points[v], points[w])
                t1 = _det(points[b], points[v], points[w])
                t2 = _det(points[v], points[a], points[b])
                t3 = _det(points[w], points[a], points[b])
                if bounded and min(abs(t0), abs(t1), abs(t2), abs(t3)) > 1.e-4:
                    hit = (t0*t1 < 0 and t2*t3 < 0)
                else:
                    hit = _edge_intersects(xyz, a, b, v, w)
                if hit:
                    hits[ei, 0], hits[ei, 1] = v, w
                    break
            if hit:
                break
        if hit:
            continue
        hits[ei, 0] = -1
        accepted[count] = ei
        count += 1
        for v, w in ((a, b), (b, a)):
            if ends[v] < 0:
                continue
            for j in range(offsets[v], ends[v]):
                if adjacent[j] == w:
                    break
            else:
                adjacent[ends[v]] = w
                ends[v] += 1
    return accepted[:count], hits, calls, tested


def ordered_all(xyz, scan, rows, valid, rip, edges, order, used):
    """Preserve repeated scan rows. Each endpoint can append at most once per edge."""
    start = time.perf_counter()
    active = np.unique(scan)
    degrees = np.fromiter((len(rows[v]) for v in active), dtype=np.int64, count=len(active))
    capacity = np.bincount(edges.ravel(), minlength=len(rows))
    capacity[active] += degrees
    offsets = np.zeros(len(rows) + 1, np.int64)
    np.cumsum(capacity, out=offsets[1:])
    ends = np.full(len(rows), -1, np.int64)
    adjacent = np.empty(offsets[-1], np.int32)
    ends[active] = offsets[active] + degrees
    for v in active:
        adjacent[offsets[v]:ends[v]] = rows[v]
    preparation = time.perf_counter() - start
    result = _ordered(xyz, scan, valid, rip, edges, order.astype(np.int64, copy=False),
                      used, offsets, ends, adjacent)
    return (*result, preparation)
