"""Conservative rescue of local ribbon collisions left by initial mesh placement."""
from __future__ import annotations

import torch


def _grow(mask, graph, rings=1):
    for _ in range(rings):
        mask = mask | (graph.mean(mask[None, :, None].float(), 7)[0, :, 0] > 0)
    return mask


def _hits(solver, x):
    from .mesh_collisions_gpu import Grid

    w, p = x.unbind(0)
    a, b = Grid(w, solver.faces), Grid(p, solver.faces)
    wi, pi = solver.intersections(w, b, same=False)
    pj, wj = solver.intersections(p, a, same=False)
    return torch.stack((wi | wj, pi | pj, solver.intersections(w, a), solver.intersections(p, b)))


def _local_solver(solver, target, core):
    # A working set only. Both the starting collision set and the final
    # candidate are screened with the full graph in both directions.
    from .mesh_collisions_gpu import Solver

    points = target[:, core].flatten(0, 1)
    lower, upper = points.amin(0) - 8., points.amax(0) + 8.
    use = ((target > lower) & (target < upper)).all(-1).any(0)
    local = Solver(solver.graph)
    local.faces = solver.faces[use[solver.faces].any(1)]
    local.edges = solver.edges[use[solver.edges].any(1)]
    return local


def _seed(solver, local, target, core):
    # Allow the two banks to relax together. The compressed ribbon is a
    # temporary continuation state only, never a thickness estimate.
    from .mesh_deform_gpu import normals

    graph = solver.graph
    patch = _grow(core, graph, 5)
    w, p = target.unbind(0)
    mid = (w + p) * .5
    for _ in range(72):
        mid = solver._smooth(mid, patch)
    axis = normals(mid, graph)
    axis = torch.nn.functional.normalize(graph.mean(axis[None], 7)[0], dim=1)
    ring = _grow(core, graph)
    weight = ring.float()
    for step in range(1, 5):
        ring = _grow(ring, graph)
        t = step / 5.
        weight = torch.where(ring & (weight == 0), 1.-t*t*(3.-2.*t), weight)
    state = torch.lerp(target, torch.stack((mid, mid + .1*axis)), weight[None, :, None])
    for _ in range(12):
        hits = _hits(local, state)
        if not hits.any():
            return state
        update = _grow(hits.any(0), graph, 2)
        if int(update.sum()) > len(w) // 50:
            return None
        a, b = (solver._smooth(x, update) for x in state)
        direction = normals((a + b)*.5, graph)
        signed = ((b - a) * direction).sum(1)
        offset = ((.1 - signed)*.5).clamp(0., .08)
        change = (offset * update.float())[:, None]*direction
        state = torch.stack((a - change, b + change))
    return None if _hits(local, state).any() else state


def _face_normals(pair, f):
    a, b, c = pair[:, f].unbind(2)
    return torch.linalg.cross(b - a, c - a)


def _advance(solver, local, faces, state, target, schedule):
    reference = _face_normals(state, faces)
    magnitude = reference.norm(dim=2)
    for fraction in schedule:
        trial = torch.lerp(state, target, fraction)
        for attempt in range(26):
            hits = _hits(local, trial)
            invalid = hits[:2] | hits[2:]
            normal = _face_normals(trial, faces)
            turned = ((normal * reference).sum(2) <= 0) | (normal.norm(dim=2) < .2 * magnitude)
            for k in range(2):
                invalid[k, faces[turned[k]].flatten()] = True
            if not invalid.any():
                state = trial
                break
            if attempt < 3:
                trial = torch.where(invalid[:, :, None], torch.lerp(trial, state, .5), trial)
            else:
                if attempt > 8:
                    invalid = torch.stack([_grow(mask, solver.graph) for mask in invalid])
                trial = torch.where(invalid[:, :, None], state, trial)
    return state

def _preserve_orientation(state, target, faces, core):
    """Project a displaced patch onto the original face orientations off the defect."""
    # The normal may rotate a little on each continuation step. Constrain
    # the cumulative rotation as well. Only vertices moved by the repair
    # participate, keeping every other coordinate exactly fixed.
    faces = faces[~core[faces].any(1)]
    ref = _face_normals(target, faces)
    double_area = ref.norm(dim=2)
    normal = ref / double_area.clamp_min(1.e-12)[..., None]
    movable = (state != target).any(-1)
    for _ in range(16):
        projected = (_face_normals(state, faces) * normal).sum(2)
        bad = projected <= 0
        if not bad.any():
            break
        side, idx = torch.where(bad)
        points = faces[idx]
        xyz = state[side[:, None], points]
        # Gradient of the signed double area with respect to the three corners.
        grad = torch.cross(xyz.roll(-1, 1) - xyz.roll(1, 1), normal[side, idx, None], dim=2)
        grad *= movable[side[:, None], points, None]
        margin = .05 * double_area[side, idx]
        scale = (margin - projected[side, idx]) / grad.square().sum((1, 2)).clamp_min(1.e-12)
        correction = grad * scale[:, None, None]
        # Adjacent triangles may share corners. Accumulate displacements
        # in vertex order, before rechecking the entire patch.
        # A corner is incident to at most six ico7 triangles. Give each
        # contribution a distinct slot rather than atomically adding floats.
        ids = (side[:, None] * state.shape[1] + points).flatten()
        keys, order = ids.sort(stable=True)
        vertices, counts = keys.unique_consecutive(return_counts=True)
        row = torch.cat((keys.new_zeros(1), (keys[1:] != keys[:-1]).long().cumsum(0)))
        slot = torch.arange(len(keys), device=keys.device) - (counts.cumsum(0) - counts)[row]
        updates = state.new_zeros((len(vertices), 6, 3))
        updates[row, slot] = correction.reshape(-1, 3)[order]
        flat = state.reshape(-1, 3).clone()
        flat[vertices] += updates.sum(1)
        state = flat.view_as(state)
    return state


@torch.no_grad()
def repair_remaining_pair(solver, white, pial):
    """Try a local retry only after both original initial-surface repairs failed.

    Keep the original result unless the entire hemisphere clears all four
    collision tests. Movements are capped at 2 mm and two percent of vertices.
    A face not incident to a pre-existing defect must keep its orientation.
    """
    target = torch.stack((white, pial))
    before = _hits(solver, target)
    core = before.any(0)
    report = dict(initial=before.sum(1).tolist(), passed=False)

    def reject(reason):
        return None, dict(report, reason=reason)

    if not core.any() or int(_grow(core, solver.graph, 5).sum()) > len(white) // 50:
        return reject("absent_or_nonlocal")
    local = _local_solver(solver, target, core)
    if not torch.equal(before, _hits(local, target)):
        return reject("incomplete_working_set")
    seed = _seed(solver, local, target, core)
    if seed is None or not torch.isfinite(seed).all() or _hits(solver, seed).any():
        return reject("no_clear_seed")
    f = solver.faces
    faces = f[_grow(core, solver.graph, 10)[f].any(1)]
    state = _advance(solver, local, faces, seed, target, [.25]*20 + [.5]*4)
    near = _grow(core, solver.graph)
    for _ in range(4):
        smoothed = torch.stack([solver._smooth(x, near) for x in state])
        state = _advance(solver, local, faces, state, smoothed, [.25])
        state = _advance(solver, local, faces, state, target, [.1])
    state = _preserve_orientation(state, target, faces, core)
    if not torch.isfinite(state).all():
        return reject("nonfinite")
    displacement = (state - target).norm(dim=2)
    count = int((displacement > 0).any(0).sum())
    original, corrected = _face_normals(target, f), _face_normals(state, f)
    reversed_face = (original * corrected).sum(2) <= 0
    new = reversed_face & ~core[f].any(1)[None]
    final = _hits(solver, state)
    report.update(touched=count, max_displacement_mm=displacement.amax(1).tolist(),
                  reoriented_in_old_patch=(reversed_face & ~new).sum(1).tolist(),
                  reoriented_outside_patch=new.sum(1).tolist(), final=final.sum(1).tolist())
    if count > len(white) // 50 or displacement.max() > 2.:
        return reject("displacement")
    if final.any() or new.any() or corrected.norm(dim=2).min() <= 1.e-9:
        return reject("geometry")
    return state.unbind(0), dict(report, passed=True)
