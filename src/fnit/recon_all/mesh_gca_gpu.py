"""GPU selection of regional white-matter control points on the fitted GCA."""
import torch
from torch.nn import functional as F

from .mesh_anatomy_gpu import _field, _window, _u8, mask_tensor

_CLASSES = (2, 41, 7, 46, 16)


def _sites(atlas, matrix, device):
    if (atlas.prior_shape != (128,)*3 or atlas.node_shape != (64,)*3
            or atlas.prior_spacing != 2 or atlas.node_spacing != 4):
        raise ValueError("Expected 2/4 mm RB_all atlas")
    inverse = torch.linalg.inv(torch.as_tensor(matrix, device=device, dtype=torch.float64))
    pl = torch.as_tensor(atlas.prior_labels, device=device).long()
    nl = torch.as_tensor(atlas.node_labels, device=device).long()
    cells = torch.repeat_interleave(torch.as_tensor(atlas.prior_offsets, device=device).long().diff(),
                                    output_size=len(pl))
    nodes = torch.repeat_interleave(torch.as_tensor(atlas.node_offsets, device=device).long().diff(),
                                    output_size=len(nl))
    pp = torch.as_tensor(atlas.prior_values, device=device)
    mu = torch.as_tensor(atlas.node_means, device=device)
    var = torch.as_tensor(atlas.node_variances, device=device)
    result = []
    for label in _CLASSES:
        prior = pp.new_zeros(128**3)
        sel = pl == label
        prior[cells[sel]] = pp[sel]
        strong = (prior >= .6).view(128, 128, 128)
        p = (strong & _window((prior >= .5).view_as(strong), 3)).nonzero()
        xyz = 2 * p.double() @ inverse[:3, :3].T + inverse[:3, 3]
        source = (xyz + .5).floor().long()
        index = ((p[:, 0]//2)*64 + p[:, 1]//2)*64 + p[:, 2]//2
        sel = nl == label
        table = nodes.new_full((64**3,), -1)
        table[nodes[sel]] = torch.where(sel)[0]
        rec = table[index]
        valid = (rec >= 0) & (mu[rec] > 0) & (var[rec] > 0)
        valid &= ((source > 1) & (source < 254)).all(1)
        result.append((label, source[valid], mu[rec[valid]], var[rec[valid]].sqrt()))
    return result


def _regional_mask(samples, values, ranges, sigma, n):
    """Use local residual limits and select the nearest homogeneous 3x3x3 box."""
    lower, upper = samples.amin(0), samples.amax(0)
    partition = n * (samples - lower) // (upper - lower + 1)
    ids = ((partition[:, 0] * n + partition[:, 1]) * n + partition[:, 2])
    spread = torch.minimum(torch.maximum(sigma, .05*values), .10*values).clamp_min(1.)
    ratio = ranges / spread
    limits = 1.1 ** torch.arange(12, device=values.device)
    ok = (values >= 66) & (values <= 165)
    within = ok[:, None] & (ratio[:, None] <= limits)
    count = torch.zeros((n**3, len(limits)), dtype=torch.long, device=values.device)
    count.index_add_(0, ids, within.long())
    enough = count >= 8
    bins = enough.long().argmax(1)
    chosen = within.gather(1, bins[ids, None]).squeeze(1) & enough.any(1)[ids]
    histogram = torch.bincount((ids*256 + values.long())[chosen], minlength=n**3*256)
    kernel = torch.exp(-torch.arange(-6, 7, device=values.device).square().float()/8)
    peaks = F.conv1d(histogram.reshape(-1, 1, 256).float(), kernel[None, None],
                     padding=6)[:, 0].argmax(1)
    return chosen & ((values - peaks[ids]).abs() < 3*sigma) & (values >= 88) & (values <= 132)


@torch.no_grad()
def normalize_gca(nu, brainmask, matrix, atlas, scale):
    """Return intensity-corrected uint8 MRI, three GCA labels and three target frames."""
    if not nu.is_cuda or nu.shape != (256,)*3 or nu.shape != brainmask.shape or nu.device != brainmask.device:
        raise ValueError("Expected matched CUDA LIA volumes")
    if not 0 < float(scale) < float('inf'):
        raise ValueError('Invalid image-to-atlas peak ratio')
    sites = _sites(atlas, matrix, nu.device)
    closed = _window(~_window(~(brainmask > 1), 3), 3)
    masked = mask_tensor(nu, closed).float()
    # Preserve low positive mask intensities when scaling down the WM peak.
    x = torch.where(masked > 0, (masked * scale).floor().clamp_(1, 255), 0)
    points, targets, counts = [], [], []
    for n in (1, 2, 3):
        labels = torch.zeros_like(x)
        means = torch.zeros_like(x)
        local = F.max_pool3d(x[None, None], 3, 1, 1) + F.max_pool3d(-x[None, None], 3, 1, 1)
        nearest = -F.max_pool3d(-local, 3, 1, 1)[0, 0]
        for label, xyz, mu, sigma in sites:
            if len(xyz) < 8:
                continue
            select = _regional_mask(xyz, x[tuple(xyz.T)], nearest[tuple(xyz.T)], sigma, n)
            ids = tuple(xyz[select].T)
            labels[ids] = label
            means[ids] = mu[select]
        keep = labels > 0
        if not keep.any():
            raise ValueError("No usable regional GCA controls")
        ratio = means / x.clamp_min(1)
        sample = ratio[keep].double()
        limit = 4 * sample.std(correction=0)
        use = keep & ((ratio - sample.mean()).abs() <= limit)
        field = _field(ratio, use, 32)
        x = _u8(x * field).float()
        points.append(labels)
        targets.append(means)
        counts.append(int(keep.sum()))
    return x.byte(), torch.stack(points+targets, -1), counts
