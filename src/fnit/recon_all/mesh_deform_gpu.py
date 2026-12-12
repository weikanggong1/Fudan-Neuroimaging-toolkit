"""FP32 graph deformation on a pair of ico7 meshes, batched over hemispheres.

Checkpoint architecture: Hammonds et al., ScaleSurfer MeshNet 1.1 (Voytek Lab,
Apache-2.0, revision b102700ed680c2b051e9627b10b33bab5a3a663d).
Independent inference implementation with GPU placement, compact adjacency,
chunked normal profiles and a separate geometric collision solver.
"""
import numpy as np
import torch
from torch.nn import functional as F

CROP = (176, 240, 160)


def ras(volume):
    return volume.permute(0, 2, 1).flip((0, 2))


def _prepare(image, segmentation, directory):
    device = image.device
    # Table columns are WM, cortex, deep GM, CSF, infratentorial, other, side.
    groups = [(2, 41, 251, 252, 253, 254, 255, 77),
              (3, 42, *range(1000, 1036), *range(2000, 2036)),
              (10, 11, 12, 13, 17, 18, 26, 28, 49, 50, 51, 52, 53, 54, 58, 60),
              (4, 5, 14, 15, 24, 31, 43, 44, 63, 72), (7, 8, 16, 46, 47)]
    lut = torch.zeros(2036, 7, device=device)
    lut[1:, 5] = 1
    for i, group in enumerate(groups):
        lut[list(group), 5] = 0
        lut[list(group), i] = 1
    lut[[2, 3, 4, 5, 10, 11, 12, 13, 17, 18, 26, 28, 30, 31, *range(1000, 1036)], 6] = 1
    lut[[41, 42, 43, 44, 49, 50, 51, 52, 53, 54, 58, 60, 62, 63, *range(2000, 2036)], 6] = -1
    coord = torch.nonzero(segmentation)
    ids = segmentation[tuple(coord.T)].long()
    counts = torch.zeros(len(lut), device=device, dtype=torch.float64)
    counts.index_add_(0, ids, counts.new_ones(len(ids)))
    total = counts.new_zeros(len(lut), 3).index_add_(0, ids, coord.double())
    side = lut[:, -1].abs().double()
    center = (total * side[:, None]).sum(0) / (counts * side).sum().clamp_min(1)
    half = center.new_tensor(CROP) / 2
    origin = torch.minimum((center - half).round().clamp_min(0), 256 - 2 * half).float()
    axes = [torch.arange(n, device=device) + o.long() for o, n in zip(origin, CROP)]
    crop = torch.meshgrid(*axes, indexing="ij")
    t = image[crop].float()
    channels = lut[segmentation[crop].long()].movedim(3, 0)
    volume = torch.cat((((t - t.mean()) / t.std().clamp_min(1e-6))[None], channels))[None]
    with np.load(directory / "fsaverage_label_centroids.npz", allow_pickle=False) as table:
        atlas_ids = torch.as_tensor(table["labels"], device=device).long()
        xyz = torch.as_tensor(table["xyz"], device=device).double()
    keep = counts[atlas_ids] >= 50
    common = atlas_ids[keep]
    if common.numel() < 12:
        raise ValueError("Not enough structures to place the cortical template")
    weights = counts[common, None] ** 0.25
    design = torch.cat((xyz[keep], torch.ones_like(weights)), 1)
    centers = total[common] / counts[common, None]
    affine = torch.linalg.lstsq(design * weights, centers * weights).solution
    return volume, origin, affine


def _encode(volume, params):
    def block(x, path):
        name = "unet." + path + ".0."
        x = F.conv3d(x, params[name + "0.weight"], params[name + "0.bias"], padding=1)
        return F.prelu(F.instance_norm(x), params[name + "2.weight"])
    skip, maps = [], []
    x = volume
    for level in range(5):
        x = block(F.max_pool3d(x, 2) if level else x, f"enc.{level}")
        skip.append(x)
    skip.pop()
    for level in range(4):
        x = block(torch.cat((F.interpolate(x, scale_factor=2), skip.pop()), 1), f"dec.{level}")
        maps.append(x)
    return maps


def _sample(images, points):
    # The checkpoint uses the same endpoint grid for every resolution.
    grid = (2 * points / points.new_tensor([n - 1 for n in CROP]) - 1).flip(-1)
    grid = grid.reshape(1, 1, 1, -1, 3)
    rows = [F.grid_sample(im, grid, align_corners=True, padding_mode="border")
            .reshape(im.shape[1], -1).T for im in images]
    return torch.cat(rows, -1).reshape(*points.shape[:-1], -1)


def _linear(x, p, name):
    return F.linear(x, p[name + ".weight"], p.get(name + ".bias"))


def _act(x, w):
    return torch.where(x >= 0, x, w * x)


class Ico:
    def __init__(self, directory, device):
        self.neighbors, self.parents = [], []
        with np.load(directory / "fsaverage_ico.npz", allow_pickle=False) as template:
            self.names = template["aparc_names"].tolist()
            self.colors = template["aparc_ctab"]
            self.initial = torch.stack([torch.as_tensor(template[h + "_white_smooth"][:42],
                                                        device=device) for h in ("lh", "rh")])
            for order in range(8):
                faces = torch.as_tensor(template[f"faces_{order}"], device=device).long()
                n = 10 * 4 ** order + 2
                # Each oriented edge of this closed template occurs exactly once.
                source = faces.flatten()
                target = faces.roll(-1, 1).flatten()
                idx = source.argsort(stable=True)
                deg = torch.bincount(source, minlength=n)
                pos = torch.arange(len(source), device=device) - (deg.cumsum(0) - deg)[source[idx]]
                rows = faces.new_zeros(n, 6)
                rows[source[idx], pos] = target[idx]
                self.neighbors.append((rows, deg))
                if order < 7:
                    self.parents.append(torch.as_tensor(template[f"parents_{order}"], device=device).long())
            self.faces = faces
            # Reuse the ico7 face order at every refinement step. Atomic
            # FP32 sums can move a vertex across a collision threshold.
            self.incident = faces.new_full((n, 6), len(faces))
            self.incident[source[idx], pos] = idx // 3

    def mean(self, x, level):
        adj, deg = self.neighbors[level]
        # Bounded memory, even for the 240-channel features of both hemispheres.
        accum = x[:, adj[:, 0]]
        for k in range(1, 5):
            accum.add_(x[:, adj[:, k]])
        accum.add_(x[:, adj[:, 5]] * (deg == 6)[None, :, None])
        return accum / deg[None, :, None]

    def expand(self, x, level, midpoint=False):
        i, j = self.parents[level].T
        a, b = x[:, i], x[:, j]
        return torch.cat((x, (a + b) * 0.5 if midpoint else torch.maximum(a, b)), 1)

    def pool(self, x, level):
        n = 10 * 4 ** level + 2
        out = x[:, :n].clone()
        for ids in self.parents[level].T:
            out.scatter_reduce_(1, ids[None, :, None].expand_as(x[:, n:]), x[:, n:], "amax")
        return out


def _graph(x, graph, params, prefix, level):
    def conv(feat, k, path, head=False):
        stem = prefix + "." + path + ("." if head else ".conv.")
        diff = graph.mean(feat, k) - feat
        y = _linear(feat, params, stem + "self_lin") + _linear(diff, params, stem + "nbr_lin")
        if head:
            return y
        return _act(F.instance_norm(y.transpose(1, 2)).transpose(1, 2),
                    params[prefix + "." + path + ".act.weight"])
    steps = min(3, level)
    skips = []
    for j in range(steps + 1):
        if j:
            x = graph.pool(x, level - j)
        x = conv(x, level - j, f"enc.{j}")
        skips.append(x)
    skips.pop()
    for j in range(steps):
        k = level - steps + j
        x = conv(torch.cat((graph.expand(x, k), skips.pop()), -1), k + 1, f"dec.{j}")
    return conv(x, level, "head", True)


def normals(vertices, graph):
    faces = graph.faces
    a, b, c = (vertices[..., i, :] for i in faces.T)
    cross = torch.linalg.cross(b-a, c-a)
    padded = F.pad(cross, (0, 0, 0, 1))
    result = padded[..., graph.incident, :].sum(dim=-2)
    return F.normalize(result, dim=-1)


def _column_features(volume, maps, points, axis, offsets, params, name):
    context = _linear(_sample(maps, points), params, name + ".ctx_lin")
    chunks = []
    for v, direction in zip(points.split(16384, 1), axis.split(16384, 1)):
        profile = v[..., None, :] + direction[..., None, :] * offsets[:, None]
        x = _sample((volume, maps[-1]), profile).flatten(0, 1).transpose(1, 2)
        for i in (0, 2):
            layer = name + f".col.{i}."
            x = F.conv1d(x, params[layer + "weight"], params[layer + "bias"], padding=1)
            x = F.prelu(x, params[name + f".col.{i+1}.weight"])
        y = _linear(x.flatten(1), params, name + ".col_lin")
        chunks.append(y.reshape(v.shape[0], v.shape[1], -1))
    return _act(context + torch.cat(chunks, 1), params[name + ".act.weight"])


def deform(image, seg, directory, graph, params, solver):
    volume, origin, affine = _prepare(image, seg, directory)
    solver.crop_origin = origin
    maps = _encode(volume, params)
    current = (graph.initial.double() @ affine[:3] + affine[3]).float() - origin
    for level in range(1, 8):
        if level > 1:
            current = graph.expand(current, level - 1, midpoint=True)
        n = 1 if level == 7 else 2
        for _ in range(n):
            delta = _graph(_sample(maps, current), graph, params, f"white.{level}", level)
            current = current + delta[..., :3] / n
    white = pial = current
    for _ in range(10):
        features = _linear(_sample(maps, pial), params, "pial.inp")
        updates = _linear(_act(features, params["pial.act.weight"]), params, "pial.out")
        pial = pial + updates[..., :3] / 10
    base = (white, pial)
    for step, radius in enumerate((2.0, 1.0)):
        key = f"refiners.{step}"
        offsets = torch.linspace(-radius, radius, 17, device=image.device)
        axes = [normals(x, graph) for x in (white, pial)]
        collision, bounds = solver.constraints((white, pial), axes, step)
        embedding = torch.cat([_column_features(volume, maps, x, axis, offsets, params, key)
                               for x, axis in zip((white, pial), axes)], -1)
        embedding += _linear(collision.float(), params, key + ".coll_lin")
        distance = pial - white
        geom = torch.stack((distance.norm(dim=-1), (distance * axes[0]).sum(-1)), -1)
        scores = _graph(torch.cat((embedding, geom), -1), graph, params, key + ".graph", 7)
        moves = scores.unflatten(-1, (2, 17)).softmax(-1) @ offsets
        moves = moves.clamp(min=bounds[0], max=bounds[1])
        white, pial = [x + delta[..., None] * axis for x, delta, axis in
                       zip((white, pial), moves.unbind(-1), axes)]
    out, quality = solver.finish(base, (white, pial))
    return out[0] + origin, out[1] + origin, quality
