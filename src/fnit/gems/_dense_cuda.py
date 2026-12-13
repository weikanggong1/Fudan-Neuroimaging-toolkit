"""Full GEMS volumes with width-grouped CUDA ownership queries."""

import math

import numpy as np
import torch

from ._raster_triton import lookup_candidates, supports_compact_lookup


def _batches(index):
    """Reproduce the batch sizes used by the original FP32 batched solves.

    cuBLAS can change dot-product rounding with the matrix batch length. Keep
    the original solve boundaries and build padding only inside a chunk.
    """
    size = index.block_size
    shape = np.asarray(index.shape)
    grid = (shape + size - 1) // size
    lengths = np.fromiter(map(len, index.candidates), dtype=np.int64)
    nonempty = np.flatnonzero(lengths)
    origins = np.array(np.unravel_index(nonempty, grid)).T * size
    extents = np.minimum(shape - origins, size)
    volumes = extents.prod(axis=1)
    groups = {}
    for row, (count, width) in enumerate(zip(volumes, lengths[nonempty])):
        padded_width = 1 << (int(width) - 1).bit_length()
        groups.setdefault((int(count), padded_width), []).append(row)

    batches, rows = [], []
    for (volume, width), indices in groups.items():
        limit = max(1, min(16, 8_388_608 // (volume * width)))
        for start in range(0, len(indices), limit):
            part = indices[start:start + limit]
            rows.extend(part)
            batches.append((len(part), volume, width))
    ordered = nonempty[rows]
    starts = lengths.cumsum() - lengths
    layout = np.column_stack((origins[rows], extents[rows, 1:],
                              starts[ordered], lengths[ordered]))
    return layout, batches


def fill_dense(index, tetrahedra, alphas, origins, inverse, singular, tolerance,
               out, covered, assigned_cells, assigned_weights):
    """Handle FP32 inference only. Differentiable calls retain the Torch path."""
    if (not supports_compact_lookup(origins, inverse, singular)
            or alphas.dtype != torch.float32 or tetrahedra.dtype != torch.long
            or alphas.device != origins.device or tetrahedra.device != origins.device
            or (torch.is_grad_enabled() and any(t.requires_grad for t in
                                                (origins, inverse, alphas)))):
        return False
    if not math.prod(index.shape):
        return True
    layout, batches = _batches(index)
    if not batches:
        return True
    device = origins.device
    blocks = torch.as_tensor(layout, device=device)
    ids = torch.as_tensor(np.concatenate(index.candidates), dtype=torch.long, device=device)
    # Keep the largest temporary (point, corner, label) bounded.
    limit = min(262144, max(1, 4194304 // max(1, alphas.shape[1])))
    block_start = start = 0
    while start < len(batches):
        stop = start
        total = 0
        while stop < len(batches):
            count, volume, width = batches[stop]
            if (batches[stop][1:] != batches[start][1:] or (total and
                    ((total + count) * volume > limit or (total + count) * width > 8388608))):
                break
            total += count
            stop += 1
        volume, width = batches[start][1:]
        group = blocks[block_start:block_start + total]
        block_start += total
        row = torch.arange(volume, device=device)[None]
        ny, nz = group[:, 3:4], group[:, 4:5]
        x = group[:, 0:1] + row // (ny * nz)
        y = group[:, 1:2] + (row // nz) % ny
        z = group[:, 2:3] + row % nz
        points = torch.stack((x, y, z), dim=-1).float()
        column = torch.arange(width, device=device)[None]
        mask = column < group[:, 6:7]
        table = ids[(group[:, 5:6] + column).masked_fill(~mask, 0)]
        selected, valid = lookup_candidates(
            points, table, mask, origins, inverse, singular,
            torch.arange(total * volume, device=device), tolerance=tolerance)
        selected = selected.view(total, volume)
        valid = valid.view(total, volume)
        cells = tetrahedra[selected]
        relative = points - origins[selected]
        matrices = inverse[selected]
        solves = []
        offset = 0
        for count, _, _ in batches[start:stop]:
            part = slice(offset, offset + count)
            solves.append(torch.einsum("bpij,bpj->bpi", matrices[part], relative[part]))
            offset += count
        w = torch.cat(solves)
        weights = torch.cat((1.0 - w.sum(-1, keepdim=True), w), dim=-1)
        values = (alphas[cells] * weights[..., None]).sum(2).clamp_min_(0)
        values.div_(values.sum(-1, keepdim=True).clamp_min_(torch.finfo(values.dtype).eps))
        out[x, y, z] = torch.where(valid[..., None], values, 0)
        covered[x, y, z] = valid
        if assigned_cells is not None:
            assigned_cells[x, y, z] = torch.where(valid[..., None], cells, 0)
            assigned_weights[x, y, z] = torch.where(valid[..., None], weights, 0)
        start = stop
    return True
