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


def _regularize(labels, adj, cortex, nclasses):
    """Only move small islands or corners surrounded by another class."""
    for _ in range(4):
        neighbors = labels[adj]
        votes = torch.zeros((len(labels), nclasses), device=labels.device)
        votes.scatter_add_(1, neighbors, (neighbors > 0).float())
        current = votes.gather(1, labels[:, None]).flatten()
        peak, winner = votes.max(1)
        isolated = (current <= 1) & (winner > 0)
        corner = (peak >= 4) & (current <= 2)
        labels = torch.where(cortex & (isolated | corner), winner, labels)
    return labels


def _classify(path, prior_ids, classifier_ids, curvature, cortex, adj, dk):
    atlas = read_initial_atlas(path)
    prior, model, names, colors = _lookup(atlas, curvature.device)
    # Weighted log-likelihood and a synchronous neighborhood prior. The
    # historical serial Gibbs sampler is intentionally not used here.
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
    score.masked_fill_(~valid, -30.)
    allowed = prob.sum(0) > 0
    allowed[0] = False
    for i, name in enumerate(names):
        if (name.lower() in ("unknown", "medial_wall", "corpuscallosum")
                or ("DKTaparc" in path.name and name in ("bankssts", "frontalpole", "temporalpole"))):
            allowed[i] = False
    score[:, ~allowed] = -torch.inf
    if dkt:
        # Weak agreement with the subject's independent T1-derived DK
        # label. Unsupported DKT classes remain excluded by the atlas.
        score += .15 * F.one_hot(dk, len(names))
    labels = score.argmax(1)
    labels = torch.where(cortex & (score.amax(1) > -30), labels, 0)
    for _ in range(8):
        neighbors = labels[adj]
        votes = torch.zeros_like(score).scatter_add_(1, neighbors, (neighbors > 0).float())
        update = (score + (.6 if "CDaparc" in path.name else .9)*votes).argmax(1)
        vote = votes.argmax(1)
        update = torch.where((votes.amax(1) >= 5) | (labels == 0), vote, update)
        labels = torch.where(cortex, update, 0)
    # Interior holes with no non-medial GCS mass receive the nearest
    # classified cortical vertex on this subject's sphere in the caller.
    return _regularize(labels, adj, cortex, len(names)), names, colors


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


def _project(tissue, points, xyz, pial, faces, labels, base):
    tkr = voxel_tkr(points)
    keep = torch.where(labels > 0)[0]
    dw, iw = closest(tkr, xyz, -_normals(xyz, faces), keep)
    dp, ip = closest(tkr, pial, _normals(pial, faces), keep)
    winner = torch.where(dp < dw, ip, iw)
    tissue[tuple(points.T)] = torch.where(winner >= 0, labels[winner] + base, 0).int()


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
        valid = adj != center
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
        for _ in range(5):
            curvature = (curvature + (curvature[adj]*valid).sum(1)) / (1+valid.sum(1))
        wt, area = _areas(white, faces)
        pt = _areas(pial, faces)[0]
        prior_ids = _map(sphere, ico7)
        points = torch.nonzero(aseg == (3 if side == 0 else 42))
        for name, tag in (("aparc.DKTatlas", "DKT"), ("aparc.a2009s", "CD"),
                          ("BA_exvivo", "BA"), ("BA_exvivo.thresh", "BA_thresh"),
                          ("mpm.vpnl", "vpnl")):
            if name in volumes:
                path = weights/"average"/f"{hemi}.{tag}aparc.atlas.acfb40.noaparc.i12.2016-08-02.gcs"
                labels, names, colors = _classify(path, prior_ids, classifier[prior_ids],
                                                  curvature, cortex, adj, dk)
                holes = cortex & (labels == 0)
                if holes.any():
                    keep = torch.where(labels > 0)[0]
                    labels[holes] = labels[keep[_map(sphere[holes], sphere[keep])]]
                base = (1000 if tag == "DKT" else 11100) + 1000*side
                _project(volumes[name], points, white, pial, faces, labels, base)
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
