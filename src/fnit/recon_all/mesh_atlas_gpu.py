"""CUDA atlas transfer, probabilistic parcellation and extended mesh morphometry."""
from time import perf_counter

import nibabel as nib
import nibabel.freesurfer.io as fs
import numpy as np
import torch
from torch.nn import functional as F

from .gcsa_initial import read_initial_atlas
from .mesh_labels_gpu import mapped_annotation
from .mesh_metrics_gpu import _areas, _stats
from .mesh_metrics_gpu import _adjacency
from .mesh_wm_labels_gpu import closest, voxel_tkr
from .surface_roi_curvature_gpu import _principal_curvatures_tensor
from .surface_thickness_gpu import _normals


def _map(vertices, target):
    _, indices = closest(vertices, target)
    if (indices < 0).any():
        raise ValueError("atlas mapping contains an unmapped vertex")
    return indices


def _prior_nodes(sphere, ico7):
    """Project sphere.reg around its bounding-box center before GCSA lookup."""
    center = ((sphere.amin(0).double() + sphere.amax(0).double()) * .5).to(sphere.dtype)
    shifted = (sphere - center).double()
    radius = torch.linalg.vector_norm(shifted, dim=1, keepdim=True)
    if not (torch.isfinite(radius) & (radius > 0)).all():
        raise ValueError("Degenerate canonical sphere")
    projected = (shifted - (1. - 100. / radius) * shifted).to(sphere.dtype)
    return _map(projected, ico7)


def _ico(path, device):
    with path.open("r") as stream:
        n = int(stream.readline())
        coords = np.loadtxt(stream, max_rows=n, usecols=(1, 2, 3), dtype="f")
    return F.normalize(torch.as_tensor(coords, device=device), dim=1) * 100


def _lookup(atlas, device):
    """Unpack sparse GCS records once. The per-vertex solver runs on CUDA."""
    table = atlas.color_table
    colors = {r + (g << 8) + (b << 16): i for i, (_, r, g, b, _) in table.items()}
    n = max(table) + 1
    prior = torch.zeros((len(atlas.prior_nodes), n), device=device)
    # Convert variable length binary records to contiguous COO columns.
    entries = [(i, colors[key], p) for i, node in enumerate(atlas.prior_nodes)
               for key, p in node if key in colors]
    rows = torch.as_tensor(np.asarray(entries, dtype="f"), device=device)
    prior[rows[:, 0].long(), rows[:, 1].long()] = rows[:, 2]
    model = torch.zeros((len(atlas.classifier_nodes), n, 2), device=device)
    entries = [(i, colors[key], m, v) for i, node in enumerate(atlas.classifier_nodes)
               for key, _, m, v in node if key in colors]
    rows = torch.as_tensor(np.asarray(entries, dtype="f"), device=device)
    model[rows[:, 0].long(), rows[:, 1].long()] = rows[:, 2:]
    return prior, model, [table[i][0] for i in range(n)], [table[i][1:] for i in range(n)]


def mode_filter(labels, second, mask, nclasses, iterations=10):
    """FNIT two-ring synchronous mode filter. Include the center, retain ties."""
    valid = mask.float()
    votes = valid.new_empty(len(labels), nclasses)
    center = valid.new_ones(len(labels), 1)
    for _ in range(iterations):
        votes.zero_()
        votes.scatter_add_(1, labels[second], valid)
        votes.scatter_add_(1, labels[:, None], center)
        keep = votes.gather(1, labels[:, None]).flatten() == votes.amax(1)
        winner = votes[:, 1:].argmax(1) + 1
        labels = torch.where(keep, labels, winner)
    return labels


def _average(values, adj):
    valid = adj != torch.arange(len(adj), device=adj.device)[:, None]
    count = 1 + valid.sum(1, keepdim=True)
    for _ in range(5):
        values = (values + (values[adj] * valid[:, :, None]).sum(1)) / count
    return values


def _surface_posterior(unary, cortex, adj, support):
    """Damped cortical messages shared by DK, DKT and Destrieux."""
    known = cortex & support
    valid = adj != torch.arange(len(adj), device=adj.device)[:, None]
    prob = (unary / 1.5).softmax(dim=1) * known[:, None]
    for _ in range(8):
        mass = (prob[adj] * valid[:, :, None]).sum(1)
        known = cortex & (known | (mass.sum(1) > 0))
        proposal = ((unary + .9 * mass) / 1.5).softmax(dim=1)
        prob = torch.lerp(prob, proposal * known[:, None], .6)
    return prob.argmax(1).masked_fill(~known, 0)


def _atlas_posterior(score, cortex, adj, banned):
    """Smooth only supported likelihoods. Never softmax an all -inf row."""
    score[:, banned] = -torch.inf
    support = score.amax(1) > -30
    likelihood = score.masked_fill(~support[:, None], 0.).softmax(1) * support[:, None]
    unary = _average(likelihood, adj).clamp_min(1e-5).log()
    unary[:, banned] = -torch.inf
    return _surface_posterior(unary, cortex, adj, support)


def _classify(path, prior_ids, classifier_ids, curvature, cortex, adj, second, mask, dk):
    atlas = read_initial_atlas(path)
    prior, model, names, colors = _lookup(atlas, curvature.device)
    prob = prior[prior_ids]
    mu, var = model[classifier_ids].unbind(-1)
    valid = (var > 0) & (prob > 0)
    # DKT uses coarser anatomical parcels than Destrieux. Account for
    # the variability of curvature inside each DKT parcel.
    dkt = "DKTaparc" in path.name
    var = var.clamp_min(1e-6) + (.01 if dkt else 0.)
    weight = .5 if dkt else .25
    residual = mu - .9 * curvature[:, None]
    score = prob.clamp_min(1e-8).log() - weight * (residual.square()/var + var.log())
    if dkt:
        # DK and DKT share the same 36 LUT indices.
        score += .15 * F.one_hot(dk, len(names))
    else:
        # The cortex mask can truncate a substantial fraction of a small
        # parcel's spatial prior. Use the same bounded correction for all
        # Destrieux classes without introducing new spatial support.
        mass = prob.sum(0).clamp_min(1.)
        visible = (prob * cortex[:, None]).sum(0).clamp_min(1.)
        score += 2 * (mass / visible).log().clamp(0., 2.)
    score.masked_fill_(~valid, -torch.inf)
    wall = names.index("corpuscallosum" if dkt else "Medial_wall")
    skip = [i for i, name in enumerate(names) if name.lower() == "unknown"
            or (dkt and name in ("bankssts", "frontalpole", "temporalpole"))]
    labels = _atlas_posterior(score, cortex, adj, skip + [wall])
    labels = mode_filter(labels, second, mask, len(names))
    # Any cortical holes with no valid GCS candidate are filled by nearest
    # labelled vertices on the same subject's sphere in run_atlases.
    return labels.masked_fill(~cortex, 0), names, colors


def _regions(path, labels, names, faces, thickness, area, wt, pt, principal):
    table = _stats(labels, names, faces, thickness, area, wt, pt, principal)
    if not torch.isfinite(table).all():
        raise ValueError("nonfinite multi-atlas table")
    lines = ["# FNIT CUDA subject-specific spherical parcellation",
             "# NTableCols 10",
             "# ColHeaders StructName NumVert SurfArea GrayVol ThickAvg ThickStd MeanCurv GausCurv FoldInd CurvInd"]
    for i, values in enumerate(table.tolist()):
        n, a, v, m, s, c, g, f, k = values
        if i and n:
            lines.append(f"{names[i]:<40}  {int(n):5d}  {a:5.0f}  {v:5.0f}  "
                         f"{m:5.3f} {s:5.3f}  {c:8.3f}  {g:8.3f}  {f:7.0f}  {k:6.1f}")
    path.write_text("\n".join(lines) + "\n")
    return len(lines)-3


def _surface(subject, hemi, key, device):
    data, faces = fs.read_geometry(subject/"surf"/f"{hemi}.{key}")
    return (torch.as_tensor(data.astype("f"), device=device),
            torch.as_tensor(faces.astype("int64"), device=device))


def _projection_indices(points, xyz, pial, faces, cortex):
    """One geometric search per hemisphere for atlases with identical support."""
    tkr = voxel_tkr(points)
    keep = torch.where(cortex)[0]
    dw, iw = closest(tkr, xyz, -_normals(xyz, faces), keep)
    dp, ip = closest(tkr, pial, _normals(pial, faces), keep)
    return torch.where(dp < dw, ip, iw)


@torch.inference_mode()
def run_atlases(root, weights, device):
    """Assign DKT, Destrieux, BA and VPNL labels from a fitted registration."""
    output = {}
    image = nib.load(root/"mri/aseg.mgz")
    aseg = torch.as_tensor(np.asarray(image.dataobj).astype("int32"), device=device)
    ico7 = _ico(weights/"lib/bem/ic7.tri", device)
    ico4 = _ico(weights/"lib/bem/ic4.tri", device)
    classifier = _map(ico7, ico4)
    volumes = {"aparc.DKTatlas": aseg.clone(), "aparc.a2009s": aseg.clone()}
    for side, hemi in enumerate(("lh", "rh")):
        start = perf_counter()
        sphere, faces = _surface(root, hemi, "sphere.reg", device)
        white, _ = _surface(root, hemi, "white", device)
        pial, _ = _surface(root, hemi, "pial", device)
        surf = root / "surf"
        dk_ids = fs.read_annot(root / "label" / f"{hemi}.aparc.annot")[0]
        dk = torch.as_tensor(dk_ids.astype("int64"), device=device).clamp_min(0)
        thickness = torch.as_tensor(fs.read_morph_data(surf/f"{hemi}.thickness").astype("f"), device=device)
        cortex = torch.zeros(len(white), dtype=torch.bool, device=device)
        cortex[torch.as_tensor(fs.read_label(root/"label"/f"{hemi}.cortex.label").astype("int64"), device=device)] = True
        adj = _adjacency(faces, len(white))
        center = torch.arange(len(white), device=device)[:, None]
        candidates = torch.cat((adj, adj[adj].flatten(1)), dim=1).sort(1).values
        unique = (candidates != center) & (candidates != candidates.roll(1, 1))
        second = candidates.masked_fill(~unique, len(white)).sort(1).values[:, :18]
        mask = second < len(white)
        second = second.masked_fill(~mask, 0)
        principal = _principal_curvatures_tensor(white, _normals(white, faces), second, mask)
        # GCSA classifies curvature on smoothwm; the anatomical tables
        # above use unsmoothed final white-surface principal curvatures.
        smooth, _ = _surface(root, hemi, "smoothwm", device)
        curvature = _principal_curvatures_tensor(
            smooth, _normals(smooth, faces), second, mask).mean(1)
        valid = adj != center
        for _ in range(5):
            curvature = (curvature + (curvature[adj]*valid).sum(1)) / (1+valid.sum(1))
        wt, area = _areas(white, faces)
        pt = _areas(pial, faces)[0]
        prior_ids = _prior_nodes(sphere, ico7)
        points = torch.nonzero(aseg == (3 if side == 0 else 42))
        winner = _projection_indices(points, white, pial, faces, cortex)
        for name, tag in (("aparc.DKTatlas", "DKT"), ("aparc.a2009s", "CD"),
                          ("BA_exvivo", "BA"), ("BA_exvivo.thresh", "BA_thresh"),
                          ("mpm.vpnl", "vpnl")):
            if name in volumes:
                path = weights/"average"/f"{hemi}.{tag}aparc.atlas.acfb40.noaparc.i12.2016-08-02.gcs"
                labels, names, colors = _classify(path, prior_ids, classifier[prior_ids],
                                                  curvature, cortex, adj, second, mask, dk)
                holes = cortex & (labels == 0)
                if holes.any():
                    keep = torch.where(labels > 0)[0]
                    labels[holes] = labels[keep[_map(sphere[holes], sphere[keep])]]
                base = (1000 if tag == "DKT" else 11100) + 1000*side
                if not torch.equal(labels > 0, cortex):
                    raise ValueError(f"{hemi}.{name} labels disagree with projection mask")
                volumes[name][tuple(points.T)] = torch.where(
                    winner >= 0, labels[winner] + base, 0).int()
            else:
                labels, names, colors = mapped_annotation(root, weights, hemi, tag, device)
            outname = f"{hemi}.{name}"
            annotation = labels.cpu().numpy()
            if name in volumes:
                annotation[annotation == 0] = -1
            fs.write_annot(root/"label"/(outname+".annot"), annotation,
                           np.asarray(colors, dtype="int32"), names)
            count = int((labels > 0).sum())
            output[outname] = {"nonzero_vertices": count}
            if tag != "vpnl":
                output[outname]["rows"] = _regions(
                    root/"stats"/(outname+".stats"), labels*cortex, names, faces,
                    thickness, area, wt, pt, principal)
        output[hemi+"_seconds"] = perf_counter()-start
    for name, labels in volumes.items():
        nib.save(nib.MGHImage(labels.cpu().numpy(), image.affine), root/"mri"/(name+"+aseg.mgz"))
    return output
