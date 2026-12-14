"""Piecewise-linear inversion of expanded FNIRT spline fields.

A cube is split into six simplices by sorting its signed local coordinates.
Mirror neighbouring cubes to keep every face continuous. For each scanline
the lattice origin is the integer part of the affine initial point.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from ..applywarp.core import FSL_FNIRT_DISPLACEMENT_FIELD, _fsl_voxel_matrix
from ..convertwarp.core import WarpFieldResult, _field_image


def _step(data, target, probe, parity, *, explicit=None, evaluate=False):
    """Solve the affine system on one tetrahedron for each row, in voxel units."""
    if explicit is None:
        cell = probe.floor().long()
        flip = (cell - parity) & 1
        sign = 1 - 2 * flip
        first = cell + flip
        order = ((probe - first) * sign).argsort(dim=-1, descending=True, stable=True)
    else:
        first, sign, order = explicit
    step = torch.eye(3, dtype=torch.long, device=target.device)[order] * sign[:, None]
    vertices = torch.cat((first[:, None], first[:, None] + step.cumsum(1)), dim=1)
    # Extend each boundary sample constantly while locating the root. An abrupt
    # step to zero can create extra roots when the affine seed is just outside.
    # The output extension is computed separately from in-field solutions.
    stride = data.stride()
    ix = (vertices[:, :, 0] + 1).clamp_(0, data.shape[0] - 1) * stride[0]
    ix += (vertices[:, :, 1] + 1).clamp_(0, data.shape[1] - 1) * stride[1]
    ix += (vertices[:, :, 2] + 1).clamp_(0, data.shape[2] - 1) * stride[2]
    mapped = data.view(-1, 3)[ix // 3] + vertices
    if evaluate:
        weights = ((probe - first)[:, None] * step).sum(2)
        return mapped[:, 0] + (weights[:, :, None] * mapped.diff(dim=1)).sum(1) - target
    a, b, c = mapped.diff(dim=1).unbind(1)
    rhs = target - mapped[:, 0]
    normal = torch.linalg.cross(b, c)
    det = (a * normal).sum(1)
    nonsingular = det.abs() > 1e-12
    xyz = torch.stack(((rhs * normal).sum(1),
                       (rhs * torch.linalg.cross(c, a)).sum(1),
                       (rhs * torch.linalg.cross(a, b)).sum(1)), 1)
    xyz /= torch.where(nonsingular, det, 1.0)[:, None]
    u, v, w = xyz.unbind(1)
    inside = nonsingular & (u <= 1 + 1e-12) & (u >= v - 1e-12) & (v >= w - 1e-12) & (w >= -1e-12)
    # Allow floating-point roundoff at shared faces. The final residual check
    # independently verifies membership in the forward field.
    solution = first + (xyz[:, :, None] * step).sum(1)
    return solution, inside


def _torch_solve(data, target, parity, budget):
    # Bound the transient memory used by the batched 4-vertex systems.
    if len(target) > 262144:
        points = torch.empty_like(target)
        unresolved = []
        steps = 0
        for start in range(0, len(target), 262144):
            sl = slice(start, start + 262144)
            values, left, used = _torch_solve(data, target[sl], parity[sl], budget)
            points[sl] = values
            unresolved.append(left + start)
            steps = max(steps, used)
        return points, torch.cat(unresolved), steps
    points = target.clone()
    left = torch.arange(len(target), device=target.device)
    for iteration in range(budget):
        current = points[left]
        solved, inside = _step(data, target[left], current, parity[left])
        delta = solved - current
        delta /= delta.abs().amax(1, keepdim=True).clamp_min_(1)
        if iteration >= 5:
            delta *= 0.6
        points[left] = torch.where(inside[:, None], solved, current + delta)
        left = left[~inside]
        if left.numel() == 0:
            break
    return points, left, iteration + 1


def _repair(data, target, points, parity, left, budget):
    """Try adjacent cells for queries straddling a steep slope or a fold.

    Enumerate all six simplices in a neighbourhood, retaining only actual
    preimages. If there are multiple roots prefer the nearest to the iterate.
    An unsuccessful search stays flagged. Never replace it by a neighbour.
    """
    import itertools

    device = target.device
    orders = torch.tensor(list(itertools.permutations(range(3))), device=device)
    for radius in range(1, min(budget, 3) + 1):
        axis = torch.arange(-radius, radius + 1, device=device)
        cube = torch.cartesian_prod(axis, axis, axis)
        if radius > 1:
            cube = cube[cube.abs().amax(1) == radius]
        offsets = cube.repeat_interleave(6, 0)
        perm = orders.repeat(len(cube), 1)
        still = []
        for ids in left.split(max(1, 65536 // len(offsets))):
            anchor = points[ids].floor().long()
            cell = anchor[:, None] + offsets
            flip = (cell - parity[ids, None]) & 1
            layout = ((cell + flip).reshape(-1, 3), (1 - 2 * flip).reshape(-1, 3),
                      perm.repeat(len(ids), 1))
            probe = target[ids].repeat_interleave(len(offsets), 0)
            candidates, inside = _step(data, probe, None, None, explicit=layout)
            candidates = candidates.view(len(ids), -1, 3)
            valid = inside.view(len(ids), -1)
            distances = (candidates - points[ids, None]).square().sum(2)
            choice = distances.masked_fill_(~valid, torch.inf).argmin(1)
            best = candidates[torch.arange(len(ids), device=device), choice]
            found = valid.any(1)
            points[ids] = torch.where(found[:, None], best, points[ids])
            still.append(ids[~found])
        left = torch.cat(still)
        if not len(left):
            break
    return left, radius


def _complete(offsets, outside, valid, shape):
    """Extend only verified out-of-field points by synchronous six-face means."""
    if offsets.device.type == "cpu":
        # Only exterior points may change. Gather their six neighbours from
        # the previous layer before publishing any new values. A point on
        # index 1 cannot use its lower neighbour under the FSL stencil.
        pending = outside.reshape(-1).nonzero().flatten()
        result = offsets.reshape(-1, 3).clone()
        ready = valid.reshape(-1).clone()
        layers = 0
        strides = (shape[1] * shape[2], shape[2], 1)
        while pending.numel():
            total = result.new_zeros((len(pending), 3))
            count = torch.zeros(len(pending), dtype=torch.int32)
            for size, step in zip(shape, strides):
                coordinate = (pending // step) % size
                for shift, allowed in ((-step, coordinate > 1), (step, coordinate + 1 < size)):
                    other = torch.where(allowed, pending + shift, 0)
                    ok = allowed & ready[other]
                    total += torch.where(ok[:, None], result[other], 0.)
                    count += ok
            accept = count > 0
            indices = pending[accept]
            if not len(indices):
                break
            result[indices] = total[accept] / count[accept, None]
            ready[indices] = True
            pending = pending[~accept]
            layers += 1
        return result, ready.new_tensor(len(pending), dtype=torch.int64), layers
    offsets = offsets.reshape(*shape, 3)
    mask = valid.reshape(*shape)
    pending = outside.reshape(*shape)
    layers = 0
    while pending.any():
        total = torch.zeros_like(offsets)
        weight = torch.zeros_like(mask, dtype=torch.int32)
        for axis, n in enumerate(shape):
            # Match the reference's asymmetric lower-face stencil.
            for dst, src in ((slice(2, n), slice(1, n - 1)), (slice(0, n - 1), slice(1, n))):
                if n < 2:
                    continue
                source = [slice(None)] * 3
                source[axis] = src
                dest = [slice(None)] * 3
                dest[axis] = dst
                ok = mask[tuple(source)]
                total[tuple(dest)] += torch.where(ok[..., None], offsets[tuple(source)], 0.)
                weight[tuple(dest)] += ok
        update = pending & (weight > 0)
        if not update.any():
            break
        offsets = torch.where(update[..., None], total / weight.clamp_min_(1)[..., None], offsets)
        mask = mask | update
        pending = pending & ~update
        layers += 1
    return offsets.view(-1, 3), pending.sum(), layers


def _evaluate(data, target, point, parity):
    """Evaluate the original piecewise linear field, including exterior queries."""
    if len(point) > 262144:
        output = torch.empty_like(point)
        for start in range(0, len(point), 262144):
            sl = slice(start, start + 262144)
            output[sl] = _evaluate(data, target[sl], point[sl], parity[sl])
        return output
    return _step(data, target, point, parity, evaluate=True)


def _inverse_spline(field, reference, grid, output_convention, iterations, tolerance, spent,
                    inverse_linear):
    device = field.values.device
    shape = grid.shape[1:]
    sizes = torch.as_tensor(np.diag(field.scaled)[:3].copy(), device=device)
    matrix = torch.as_tensor(np.linalg.inv(field.embedded_inverse.cpu().numpy()), device=device)
    linear = matrix[:3, :3]
    seed = ((linear @ grid.reshape(3, -1) + matrix[:3, 3:4]) / sizes[:, None])
    base = seed.T.contiguous()
    first = 0 if _fsl_voxel_matrix(reference)[0, 0] > 0 else -1
    row = seed.view(3, *shape)[:, first].movedim(0, -1).long()
    parity = row.expand(*shape, 3).reshape(-1, 3)
    offsets = (linear @ field.values.view(3, -1)) / sizes[:, None]
    data = F.pad(offsets.view(3, *field.shape), (1,) * 6, mode="replicate").movedim(0, -1).contiguous()
    # A unit-cell trust region avoids jumps across steep gradients. If the
    # point still moves between simplices, test nearby cells explicitly.
    budget = min(10, iterations - spent)
    accelerated = False
    if device.type == "cuda":
        from ._simplex_cuda import solve, available, complete, evaluate
        accelerated = available
    if accelerated:
        points, left, used = solve(data, base, parity, budget)
    else:
        points, left, used = _torch_solve(data, base, parity, budget)
    spent += used
    if len(left) and spent < iterations:
        left, used = _repair(data, base, points, parity, left, iterations - spent)
        spent += used
    unresolved = torch.zeros(len(points), device=device, dtype=torch.bool)
    unresolved[left] = True
    extent = torch.tensor(field.shape, device=device) - 1
    exterior = ((points < 0) | (points > extent)).any(1) & ~unresolved
    valid = ~(exterior | unresolved)
    if not accelerated:
        complete, evaluate = _complete, _evaluate
    # Include *every* output point, even those beyond the stored lattice, in
    # the stopping check. Extrapolation modifies those inverse coordinates
    # afterwards. Measure the delivered field again without excluding any voxels.
    check = (evaluate(data, base, points, parity) * sizes).abs().amax(1)
    peak = check.max()
    # The reference stencil is defined in FSL order, where the low x face
    # can coincide with the last index of a neurological NIfTI array.
    if first == -1:
        def orient(value):
            return value.view(*shape, *value.shape[1:]).flip(0).reshape_as(value)

        delta, missing, layers = complete(
            orient(points - base), orient(exterior), orient(valid), shape)
        delta = orient(delta)
    else:
        delta, missing, layers = complete(points - base, exterior, valid, shape)
    points = base + delta
    output = (points * sizes).T.reshape_as(grid)
    if output_convention == "relative":
        output = output - grid
    output = output.permute(0, 3, 2, 1).to(
        dtype=torch.float32, memory_format=torch.contiguous_format).permute(0, 3, 2, 1)
    # Reconstruct the coordinates from the exact FP32 values given to the user.
    # Reuse the original trilinear sampler and inverse-affine correction for the
    # public stopping flag. A locally solved simplex is not sufficient.
    returned = output.double()
    if output_convention == "relative":
        returned = returned + grid
    points = returned.reshape(3, -1).T.contiguous() / sizes
    correction = evaluate(data, base, points, parity) * sizes
    final_error = (correction @ field.embedded_inverse[:3, :3].T).norm(dim=1)
    median = final_error.masked_fill(~valid, torch.nan).nanmedian()
    mapped, sampled = field.sample(returned, prepared_source=(
        field.values[None].contiguous(memory_format=torch.channels_last_3d)
        if device.type == "cpu" else field.values[None]))
    remainder = grid - mapped
    linear_error = torch.linalg.vector_norm(remainder, dim=0)
    delivered = (inverse_linear @ remainder.reshape(3, -1)).abs().amax(0)
    image = _field_image(reference, output, copy_data=False, intent_code=(
        FSL_FNIRT_DISPLACEMENT_FIELD if output_convention == "relative" else 0))
    stats = torch.stack((valid.sum(), exterior.sum(), missing, peak, median, final_error.max(),
                         (check >= tolerance).sum(), (correction.abs().amax(1) >= tolerance).sum(),
                         sampled.double().mean(), linear_error.max(),
                         linear_error.masked_fill(~sampled, torch.nan).nanmedian(),
                         (linear_error >= tolerance).sum(), delivered.max(),
                         (delivered >= tolerance).sum())).cpu().tolist()
    (nvalid, nout, miss, worst, center, full, failed, after, fraction,
     linear_max, linear_median, linear_count, returned_max, returned_count) = stats
    solved = bool(nvalid and not len(left) and not miss and worst < tolerance)
    passes = returned_max < tolerance
    return WarpFieldResult(image, fraction, {
        "device": str(device), "output_convention": output_convention,
        "input_convention": field.convention, "iterations": iterations,
        "iterations_used": spent, "tolerance_mm": tolerance,
        "converged": solved and passes, "solver_converged": solved,
        "returned_field_within_tolerance": passes,
        "returned_max_correction_mm": returned_max,
        "returned_above_tolerance": int(returned_count),
        "solver": "simplex", "unresolved_voxels": len(left),
        "solved_inside_voxels": int(nvalid), "outside_voxels": int(nout),
        "unfilled_voxels": int(miss), "extrapolation_layers": layers,
        "max_correction_mm_before_extrapolation": worst,
        "above_tolerance_before_extrapolation": int(failed),
        "above_tolerance_after_extrapolation": int(after),
        "simplex_median_residual_mm_in_field": center if nvalid else None,
        "simplex_max_residual_mm_full_grid": full,
        "median_residual_mm_in_field": linear_median if fraction else None,
        "trilinear_max_residual_mm_full_grid": linear_max,
        "trilinear_at_or_above_tolerance": int(linear_count),
        "matrix_coordinates": "FSL scaled-mm",
    })
