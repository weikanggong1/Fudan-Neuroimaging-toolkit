"""CUDA segment queries for cortical mesh refinement.

A grid stores all cells touched by triangle boxes. The narrow phase tests
segments in parallel, without fixed occupancy caps. Coplanar contacts require
separate offline QA. A successful query is not a manifold certificate.
"""
import torch
import triton
import triton.language as tl


@triton.jit
def _query(X, F, SORTED, QID, BEGIN, END, P, D, IDS, OUT, MARK,
           N, SELF: tl.constexpr, EDGE: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = row < N
    q = tl.load(QID + row, valid, 0)
    first = tl.load(BEGIN + row, valid, 0)
    end = tl.load(END + row, valid, 0)
    lo = tl.load(IDS + 2*q)
    hi = tl.load(IDS + 2*q+1)
    ox, oy, oz = tl.load(P+3*q), tl.load(P+3*q+1), tl.load(P+3*q+2)
    dx, dy, dz = tl.load(D+3*q), tl.load(D+3*q+1), tl.load(D+3*q+2)
    nearest = tl.full([BLOCK], 1.0, tl.float32)
    for k in range(0, tl.max(end-first, 0)):
        ok = first+k < end
        face = tl.load(SORTED+first+k, ok, 0)
        a, b, c = tl.load(F+3*face), tl.load(F+3*face+1), tl.load(F+3*face+2)
        if SELF:
            ok = ok & (a!=lo) & (a!=hi) & (b!=lo) & (b!=hi) & (c!=lo) & (c!=hi)
        ax, ay, az = tl.load(X+3*a), tl.load(X+3*a+1), tl.load(X+3*a+2)
        ex = tl.load(X+3*b)-ax
        ey = tl.load(X+3*b+1)-ay
        ez = tl.load(X+3*b+2)-az
        fx = tl.load(X+3*c)-ax
        fy = tl.load(X+3*c+1)-ay
        fz = tl.load(X+3*c+2)-az
        px, py, pz = dy*fz-dz*fy, dz*fx-dx*fz, dx*fy-dy*fx
        det = ex*px+ey*py+ez*pz
        sx, sy, sz = ox-ax, oy-ay, oz-az
        tx, ty, tz = sy*ez-sz*ey, sz*ex-sx*ez, sx*ey-sy*ex
        u = (sx*px+sy*py+sz*pz)/det
        v = (dx*tx+dy*ty+dz*tz)/det
        t = (fx*tx+fy*ty+fz*tz)/det
        ok = ok & (tl.abs(det)>1e-9) & (u>=-1e-6) & (v>=-1e-6) & (u+v<=1.000001)
        ok = ok & (t>1e-6) & (t<0.999999)
        if EDGE:
            tl.atomic_max(MARK+a, 1, ok, sem="relaxed")
            tl.atomic_max(MARK+b, 1, ok, sem="relaxed")
            tl.atomic_max(MARK+c, 1, ok, sem="relaxed")
        nearest = tl.minimum(nearest, tl.where(ok, t, 1.))
    tl.atomic_min(OUT+q, nearest, valid & (nearest<1.), sem="relaxed")


def _bins(lower, upper):
    lo = (lower / 1.5).floor().long()
    span = (upper / 1.5).floor().long() - lo + 1
    counts = span.prod(1)
    if counts.max() > 4096:
        raise ValueError("Abnormally large geometric primitive")
    ids = torch.repeat_interleave(counts)
    i = torch.arange(len(ids), device=ids.device) - (counts.cumsum(0) - counts)[ids]
    ny, nz = span[ids, 1], span[ids, 2]
    bins = lo[ids] + torch.stack((i // (ny*nz), (i // nz) % ny, i % nz), 1)
    return (bins[:, 0] * 1024 + bins[:, 1]) * 1024 + bins[:, 2], ids


class Grid:
    def __init__(self, x, faces):
        self.x = x.contiguous()
        self.faces = faces
        tri = x[faces]
        code, ids = _bins(tri.amin(1), tri.amax(1))
        self.bins, idx = code.sort()
        self.indices = ids[idx].int()

    def query(self, start, end, ids, *, edge, same=True):
        codes, owner = _bins(torch.minimum(start, end), torch.maximum(start, end))
        lower = torch.searchsorted(self.bins, codes, out_int32=True)
        upper = torch.searchsorted(self.bins, codes, right=True, out_int32=True)
        result = start.new_ones(len(start))
        marked = self.x.new_zeros(len(self.x), dtype=torch.int32)
        with torch.cuda.device(self.x.device):
            _query[(triton.cdiv(len(owner), 128),)](
                self.x, self.faces, self.indices, owner.int(), lower, upper,
                start.contiguous(), (end-start).contiguous(), ids.contiguous(), result,
                marked, len(owner), same, edge, 128, num_warps=4)
        return result, marked.bool()


class Solver:
    def __init__(self, graph, *, local_mesh_repair=False):
        self.local_mesh_repair = local_mesh_repair
        self.graph = graph
        self.faces = graph.faces.contiguous()
        src, dst = self.faces.flatten(), self.faces.roll(-1, 1).flatten()
        self.edges = torch.stack((src, dst), 1)[src < dst]

    def intersections(self, x, grid=None, same=True):
        grid = Grid(x, self.faces) if grid is None else grid
        start, end = self.edges.T
        t, hit = grid.query(x[start], x[end], self.edges, edge=True, same=same)
        mask = torch.zeros_like(hit)
        mask[self.edges[t < 1].flatten()] = True
        return mask | hit if same else (mask, hit)

    def constraints(self, current, axes, step):
        bad, both = [], []
        for surface, axis in zip(current, axes):
            flags, limits = [], []
            for x, n in zip(surface, axis):
                grid = Grid(x, self.faces)
                flags.append(self.intersections(x, grid))
                if not step:
                    ids = torch.arange(len(x), device=x.device)[:, None].expand(-1, 2)
                    ends = [grid.query(x, x + n * (sign * 3 / .7), ids, edge=False)[0]
                            for sign in (-1, 1)]
                    limits.append(torch.stack(ends, -1) * x.new_tensor([-3., 3.]))
            bad.append(torch.stack(flags))
            if not step:
                both.append(torch.stack(limits))
        collisions = torch.stack(bad, -1)
        if not step:
            self.free = collisions
            self.initial, self.axes = current, axes
            self.limits = torch.stack(both, -2)
            bounds = self.limits
        else:
            used = torch.stack([((x - y) * n).sum(-1)
                                for x, y, n in zip(current, self.initial, self.axes)], -1)
            bounds = self.limits - used[..., None]
        return collisions, (torch.where(self.free, -3., bounds[..., 0].clamp_max(0)),
                            torch.where(self.free, 3., bounds[..., 1].clamp_min(0)))

    def _smooth(self, x, mask):
        adj, degree = self.graph.neighbors[7]
        ids = torch.where(mask)[0]
        neighbors = adj[ids]
        values = x[neighbors]
        values[:, -1] *= (degree[ids] == 6)[:, None]
        updated = x.clone()
        updated[ids] = torch.lerp(x[ids], values.sum(1) / degree[ids, None], 0.55)
        return updated

    def separate(self, w, p, *, previous=None):
        """Move touching tissue boundaries apart locally and recheck both shells."""
        from .mesh_deform_gpu import normals
        history = []
        limit = 32 if previous is None else 41
        restored = torch.zeros_like(w[:, 0], dtype=torch.bool)
        for j in range(limit + 1):
            a, b = Grid(w, self.faces), Grid(p, self.faces)
            wi, pi = self.intersections(w, b, same=False)
            pj, wj = self.intersections(p, a, same=False)
            ws, ps = self.intersections(w, a), self.intersections(p, b)
            wm, pm = wi | wj, pi | pj
            counts = [int(t.sum()) for t in (wm, pm, ws, ps)]
            history.append(counts)
            if max(counts) == 0 or j == limit:
                break
            if j >= 32:
                # Refinement may fold a thin, high-curvature patch. Restore
                # both shells in a growing neighborhood of the residual
                # crossings, then test the seam and both whole surfaces again.
                restored |= wm | pm | ws | ps
                for _ in range(2):
                    restored |= self.graph.mean(restored[None, :, None].float(), 7)[0, :, 0] > 0
                if j == limit - 1:
                    restored.fill_(True)
                w, p = (torch.where(restored[:, None], old, new)
                        for old, new in zip(previous, (w, p)))
                continue
            def move(x, cross, self_hit, sign):
                # Spread the displacement to the 1-ring to avoid a discontinuous crease.
                amount = cross.float()
                weight = self.graph.mean(amount[None, :, None], 7)[0]
                amount = torch.maximum(amount[:, None], 0.5 * weight)
                v = x + sign * 0.08 * amount * normals(x, self.graph)
                return self._smooth(v, self_hit | (cross if j >= 4 else False))
            w = move(w, wm, ws, -1)
            p = move(p, pm, ps, 1)
        return w, p, history, int(restored.sum())

    def _untangle_initial(self, white, pial):
        """Restart from the pre-separation shells if normal steps made a fold.

        Smooth the same patch on both shells and enforce a positive signed
        thickness there. Only accept a repair after retesting both entire
        meshes, including the boundary of the changed patch.
        """
        from .mesh_deform_gpu import normals
        w, p = white, pial
        touched = torch.zeros_like(w[:, 0], dtype=torch.bool)
        # Keep the original signed-column updates for ordinary patches.
        # If they stall near a fold, a shared midpoint normal may no longer
        # point away from the opposing shell. Untangle each side separately.
        column_limit = 24
        limit = column_limit + 24

        def expand(mask, rings):
            for _ in range(rings):
                mask = mask | (self.graph.mean(mask[None, :, None].float(), 7)[0, :, 0] > 0)
            return mask

        def local_step(x, self_hits, crossing, patch, sign, folded_patch):
            x = self._smooth(x, expand(self_hits, 2))
            x = self._smooth(x, patch)
            if folded_patch:
                # A folded shell can point its normal into the opposite bank.
                # Relax both sides before recomputing the outward directions.
                x = self._smooth(x, patch)
            delta = normals(x, self.graph) * crossing[:, None].float()
            for _ in range(2):
                delta = self.graph.mean(delta[None], 7)[0]
            return x + (sign * (.08 if folded_patch else .10)) * delta

        for step in range(limit + 1):
            a, b = Grid(w, self.faces), Grid(p, self.faces)
            wi, pi = self.intersections(w, b, same=False)
            pj, wj = self.intersections(p, a, same=False)
            ws, ps = self.intersections(w, a), self.intersections(p, b)
            hits = wi | wj | pi | pj | ws | ps
            if not hits.any():
                counts = [int(x.sum()) for x in (wi | wj, pi | pj, ws, ps)]
                return (w, p), dict(passes=step, final=counts, touched=int(touched.sum()),
                    max_displacement_mm=max(float((x-y).norm(dim=1).max())
                                            for x, y in ((w, white), (p, pial))))
            if step == limit:
                break
            active = expand(hits, 1 + step // 6)
            touched |= active
            if step == column_limit:
                # Hold the choice fixed while the active patch shrinks. Switching
                # the step on and off can reintroduce the same intersections.
                folded_patch = bool((ws | ps).any())
            if step >= column_limit:
                w = local_step(w, ws, wi | wj, active, -1, folded_patch)
                p = local_step(p, ps, pi | pj, active, 1, folded_patch)
                continue
            w = self._smooth(w, active)
            p = self._smooth(p, active)
            normal = normals((w+p)*.5, self.graph)
            signed = ((p-w) * normal).sum(-1, keepdim=True)
            # A damped two-sided update uses the existing 0.08 mm step cap.
            shift = (.5 * (.16 - signed)).clamp(0., .08) * normal
            shift = torch.where(hits[:, None], shift, 0.)
            w, p = w-shift, p+shift
        return None, dict(passes=limit, touched=int(touched.sum()))

    def finish(self, base, proposed, *, refinement=False):
        report = {}
        result = [[], []]
        for h, hemi in enumerate(("lh", "rh")):
            for i, name in enumerate(("white", "pial")):
                x, initial = proposed[i][h], base[i][h]
                start = self.intersections(x)
                bad = start
                for j in range(16):
                    if not bad.any():
                        break
                    if j < 4:
                        x = torch.where(bad[:, None], (x + initial) * .5, x)
                    else:
                        x = self._smooth(x, bad)
                    bad = self.intersections(x)
                result[i].append(x)
                report[hemi + "." + name] = dict(initial_vertices=int(start.sum()),
                                                 residual_vertices=int(bad.sum()))
            w, p = (r[-1] for r in result)
            prev = (base[0][h], base[1][h]) if refinement else None
            before = w, p
            w, p, history, restored = self.separate(w, p, previous=prev)
            passes = len(history) - 1
            if not refinement and any(history[-1]):
                # A failed initial mesh cannot be a safe rollback target.
                fixed, details = self._untangle_initial(*before)
                passes += details['passes']
                details["original_residual"] = history[-1]
                details["passed"] = fixed is not None
                report[hemi + ".initial_repair"] = details
                if fixed is not None:
                    w, p = fixed
                    history.append(details['final'])
                elif getattr(self, "local_mesh_repair", False):
                    from .mesh_pair_repair_gpu import repair_remaining_pair
                    restored_pair, retry = repair_remaining_pair(self, w, p)
                    report[hemi + ".post_separation_retry"] = retry
                    # Separation can spread a small crossing across a wider fold.
                    # Retry the original patch, never accept the unchecked shells.
                    # Each attempt measures displacement against its own input
                    # and screens the entire hemisphere, including the patch seam.
                    if (restored_pair is None
                            and retry["reason"] in {"absent_or_nonlocal", "no_clear_seed",
                                                    "displacement", "geometry"}
                            and not (torch.equal(w, before[0]) and torch.equal(p, before[1]))):
                        restored_pair, retry = repair_remaining_pair(self, *before)
                        report[hemi + ".pre_separation_retry"] = retry
                    if restored_pair is not None:
                        w, p = restored_pair
                        history.append(retry["final"])
            result[0][-1], result[1][-1] = w, p
            report[hemi + ".between"] = dict(initial=history[0], final=history[-1],
                                              passes=passes, restored_vertices=restored)
            for name, count in zip(("white", "pial"), history[-1][2:]):
                report[hemi + "." + name]["residual_vertices"] = count
        return tuple(torch.stack(r) for r in result), report
