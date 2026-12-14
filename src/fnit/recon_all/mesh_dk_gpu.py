"""Post-registration DK parcellation from a subject's T1 and fixed GCS priors."""
from pathlib import Path
from time import perf_counter

import nibabel as nib
import numpy as np
import torch
from torch.nn import functional as F

from .gcsa_initial import read_initial_atlas
from .mesh_atlas_gpu import _ico, _lookup, _map, _prior_nodes, _surface, mode_filter
from .mesh_labels_gpu import _cortex, _nearest, _prepare_aseg, _topology, _voxel
from .surface_roi_curvature_gpu import _principal_curvatures_tensor
from .surface_thickness_gpu import _normals


def _ambiens(xyz, faces, ento, scanner_rotation, hemi):
    """Eleven inward samples and the scanner-facing rule of label_cortex_fix_ga."""
    normals, _ = _topology(xyz, faces)
    depths = torch.arange(-10, 1, device=xyz.device).double() * .1
    points = xyz.double()[:, None] + normals.double()[:, None] * depths[:, None]
    labels = _nearest(ento, _voxel(points))
    on_ga = (labels == (3201 if hemi == "lh" else 4201)).any(1)
    n = normals.double() @ scanner_rotation.T
    facing = (n[:, 0] >= .01) if hemi == "lh" else (n[:, 0] <= -.01)
    return on_ga & facing & (n[:, 2] <= -.01)


def _average(values, adj):
    valid = adj != torch.arange(len(adj), device=adj.device)[:, None]
    count = 1 + valid.sum(1, keepdim=True)
    for _ in range(5):
        values = (values + (values[adj] * valid[:, :, None]).sum(1)) / count
    return values


def _dk_posterior(score, seed, cortex, adj, support):
    """Diffuse atlas likelihoods before adding the subject-specific evidence.

    Use soft, damped updates at uncertain boundaries. A vertex outside the
    cortex contributes no votes, and the padded self index of a degree-five
    vertex must not act as a sixth neighbour.
    """
    valid = adj != torch.arange(len(adj), device=adj.device)[:, None]
    # The five passes use the same ordered neighbourhood as curvature.
    prior = _average(score.softmax(dim=1), adj)
    unary = prior.clamp_min(1e-5).log()
    unary[:, [0, 4]] = -torch.inf
    votes = F.one_hot(seed, 36).float()
    unary += .325 * (votes + _average(votes, adj))
    # No unsupported, unseeded island may break a flat tie in favour of
    # class 1. Only accept messages from already supported cortical sites.
    known = cortex & (support | ((seed > 0) & (seed != 4)))
    prob = (unary / 1.5).softmax(dim=1) * known[:, None]
    for _ in range(8):
        mass = (prob[adj] * valid[:, :, None]).sum(1)
        known = cortex & (known | (mass.sum(1) > 0))
        proposal = ((unary + .9 * mass) / 1.5).softmax(dim=1)
        prob = torch.lerp(prob, proposal * known[:, None], .6)
    return prob.argmax(1).masked_fill(~known, 0)


def _classify_dk(seed, prior, model, curvature, cortex, adj, second, mask, sphere):
    """Fuse T1 evidence and atlas likelihoods on the registered surface."""
    allowed = (prior > 0) & (model[..., 1] > 0)
    allowed[:, [0, 4]] = False
    support = allowed.any(1)
    if not (support & cortex).any():
        raise ValueError("No DK prior support on this cortex")
    mu, variance = model.unbind(-1)
    variance = variance.clamp_min(1e-6) + .005
    score = prior.clamp_min(.002).log() - .5 * (
        (mu - .9 * curvature).square() / variance + variance.log())
    score = score.masked_fill(~allowed, -5.)
    labels = _dk_posterior(score, seed, cortex, adj, support)
    missing = cortex & (labels == 0)
    if missing.any():
        keep = torch.where(cortex & ~missing)[0]
        labels[missing] = labels[keep[_map(sphere[missing], sphere[keep])]]
    labels = mode_filter(labels, second, mask, 36, iterations=10) * cortex
    if (labels == 4).any() or not torch.equal(labels > 0, cortex):
        raise ValueError("DK assignment disagrees with anatomical cortex")
    return labels


@torch.inference_mode()
def classify_subject(root, weights, initial, geometry, names):
    """Return two DK vectors on this run's registered ico7 meshes and per-side QC."""
    root, weights = Path(root), Path(weights)
    device = initial[0].device
    if device.type != "cuda":
        raise ValueError("extended DK classification requires CUDA")
    start = perf_counter()
    img = nib.load(root/"mri/aseg.presurf.mgz")
    seg, gray = _prepare_aseg(img, device)
    amyg = nib.load(root/"mri/entowm.mgz")
    if amyg.shape != img.shape or not np.allclose(amyg.affine, img.affine, atol=1e-4, rtol=0):
        raise ValueError("entowm and presurf must share the same grid")
    ento = torch.as_tensor(np.asarray(amyg.dataobj, dtype="int32"), device=device)
    scanner = img.affine @ np.linalg.inv(img.header.get_vox2ras_tkr())
    rotation = torch.as_tensor(scanner[:3, :3], device=device, dtype=torch.float64)
    ico7 = _ico(weights/"lib/bem/ic7.tri", device)
    classifier = _map(ico7, _ico(weights/"lib/bem/ic4.tri", device))
    expected = [x.decode() if isinstance(x, bytes) else x for x in names]
    output, report = [], {}
    for i, h in enumerate(("lh", "rh")):
        xyz, faces = _surface(root, h, "white.preaparc", device)
        sphere, sf = _surface(root, h, "sphere.reg", device)
        smooth, sm = _surface(root, h, "smoothwm", device)
        if not torch.equal(faces, sm) or not torch.equal(faces, sf):
            raise ValueError("DK surfaces differ in their triangle order")
        gray_mask = _cortex(xyz, faces, seg, gray, keep_hip_amyg=False)
        ga = _ambiens(xyz, faces, ento, rotation, h)
        cortex = gray_mask | ga
        adj, second, mask = (geometry[i][key] for key in ("adj", "two", "mask"))
        principal = _principal_curvatures_tensor(smooth, _normals(smooth, faces), second, mask)
        curvature = _average(principal.mean(1, keepdim=True), adj)
        path = weights/"average"/f"{h}.DKaparc.atlas.acfb40.noaparc.i12.2016-08-02.gcs"
        prior, model, regions, _ = _lookup(read_initial_atlas(path), device)
        if [s.casefold() for s in regions] != [s.casefold() for s in expected]:
            raise ValueError("DK model and output color table disagree")
        ids = _prior_nodes(sphere, ico7)
        labels = _classify_dk(initial[i], prior[ids], model[classifier[ids]], curvature,
                              cortex, adj, second, mask, sphere)
        output.append(labels)
        report[h] = dict(cortex=int(cortex.sum()), ga_additions=int((ga & ~gray_mask).sum()),
                         changed_vertices=int((initial[i] != labels).sum()),
                         parcels=int(labels[labels > 0].unique().numel()))
        if report[h]["parcels"] != 34:
            raise RuntimeError(f"Missing a DK region in {h}")
    report["total_seconds"] = perf_counter() - start
    return output, report
