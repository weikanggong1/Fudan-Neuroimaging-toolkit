"""Pre-correction topology from filled white matter on the FNIT CUDA grid."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import nibabel as nib
import nibabel.freesurfer.io as fs
import numpy as np
import torch
import torch.nn.functional as F

from .defects_label_volume_torch import project_defects
from .mesh_collisions_gpu import Grid, Solver
from .mesh_folding_gpu import _Context, _Normals, _ordered_unique
from .mesh_refinement_gpu import _geometry
from .mesh_wm_gpu import _repair
from .mesh_wm_labels_gpu import closest
from .tessellate_gpu import tessellate_quads


def _roots(n, u, v):
    """Parallel minimum-root union with pointer jumping on an undirected graph."""
    parent = torch.arange(n, device=u.device)
    for _ in range(64):
        a, b = parent[u], parent[v]
        if torch.equal(a, b):
            return parent
        parent.scatter_reduce_(0, torch.maximum(a, b), torch.minimum(a, b), reduce="amin")
        while True:
            step = parent[parent]
            if torch.equal(parent, step):
                break
            parent = step
    raise RuntimeError("surface component labeling failed to converge")


def topology_counts(faces, nvertices):
    """Validate a connected, consistently oriented closed 2-manifold, then compute genus."""
    if (faces.ndim != 2 or faces.shape[1] != 3 or not len(faces) or not 4 <= nvertices < 2**31
            or faces.dtype != torch.long or (faces < 0).any() or (faces >= nvertices).any()):
        raise ValueError("invalid triangle array")
    src = faces.flatten()
    dst = faces.roll(-1, 1).flatten()
    if (src == dst).any():
        raise ValueError("collapsed edge")
    # Each undirected edge must have exactly two opposite half edges.
    lo, hi = torch.minimum(src, dst), torch.maximum(src, dst)
    key, order = (lo * nvertices + hi).sort()
    if (len(key) % 2 or not torch.equal(key[::2], key[1::2])
            or (key[1:-1:2] == key[2::2]).any()
            or not torch.equal(src[order[::2]], dst[order[1::2]])):
        raise ValueError("open, nonmanifold or inconsistently oriented surface")
    if (_roots(nvertices, src, dst) != 0).any():
        raise ValueError("multiple surface components or unused vertices")
    # The corners around each vertex form exactly one cycle. Merely checking
    # the number of faces per edge would not reject a pinched vertex.
    reverse = torch.empty_like(order)
    reverse[order] = order.view(-1, 2).flip(1).flatten()
    successor = reverse // 3 * 3 + (reverse % 3 + 1) % 3
    link = _roots(len(src), torch.arange(len(src), device=src.device), successor)
    if int((link == torch.arange(len(src), device=src.device)).sum()) != nvertices:
        raise ValueError("disconnected vertex link")
    edges = len(order) // 2
    chi = nvertices - edges + len(faces)
    if chi > 2 or chi % 2:
        raise ValueError("invalid Euler characteristic for a closed orientable surface")
    return dict(vertices=nvertices, faces=len(faces), edges=edges, euler=chi, holes=(2-chi)//2)


def surface_holes(path, device):
    """Return measured pre-fix holes, validating the actual on-disk topology."""
    xyz, faces = fs.read_geometry(str(path))
    triangles = torch.as_tensor(faces.astype(np.int64), device=device)
    return topology_counts(triangles, len(xyz))["holes"]


def _main_component(xyz, faces):
    root = _roots(len(xyz), faces.flatten(), faces.roll(-1, 1).flatten())
    counts = torch.zeros_like(root).scatter_add_(0, root, torch.ones_like(root))
    keep = root == counts.argmax()
    retained = faces[keep[faces[:, 0]]]
    return xyz[keep], (keep.long().cumsum(0)-1)[retained].contiguous()


def _surface(volume, intensity, label, affine):
    repaired, edits = _repair((volume == label).byte()*255, intensity)
    mask = (repaired >= 5).byte()
    if not mask.any() or any(x.any() for axis in range(3)
                             for x in (mask.select(axis, 0), mask.select(axis, -1))):
        raise ValueError("empty or cropped white-matter component")
    # Reuse the GPU implementation of mri_tessellate with its original
    # vertex order. The established public API accepts and returns ndarrays.
    vertices, quad = tessellate_quads(mask.cpu().numpy(), 1, affine, str(volume.device))
    xyz = torch.as_tensor(vertices, device=volume.device)
    q = torch.as_tensor(quad, device=volume.device, dtype=torch.long)
    even = (q[:, 0] % 2 == 0)[:, None]
    faces = torch.where(even, q[:, [0, 1, 3, 2, 3, 1]], q[:, [0, 1, 2, 0, 2, 3]]).view(-1, 3)
    xyz, faces = _main_component(xyz, faces)
    counts = topology_counts(faces, len(xyz))
    counts.update(pretess=edits, excluded_vertices=len(vertices)-len(xyz))
    return xyz, faces, counts


class _Irregular(_Context):
    """Build complete one- and two-ring lists for the irregular tessellation."""
    def __init__(self, faces, n):
        self.nvertices, self.device, self.faces = n, faces.device, faces
        rows, position = faces.flatten().sort(stable=True)
        center = torch.arange(n, device=self.device)
        start = torch.searchsorted(rows, center)
        degree = torch.diff(start, append=start.new_tensor([len(rows)]))
        width = int(degree.max())
        slot = torch.arange(width, device=self.device)[None, :]
        valid = slot < degree[:, None]
        corner = position[start[:, None]+torch.where(valid, slot, 0)]
        prev = faces[corner // 3, (corner+2) % 3]
        nxt = faces[corner // 3, (corner+1) % 3]
        self.normals = _Normals(prev, nxt, valid)
        candidates = torch.stack((prev, nxt), 2).masked_fill(~valid[:, :, None], n).flatten(1)
        self.one, self.one_degree, self.one_valid = _ordered_unique(candidates, n, width)
        if not torch.equal(self.one_degree, degree):
            raise ValueError("incomplete vertex ring")
        adjacent = self.one[self.one]
        keep = self.one_valid[self.one] & valid[:, :, None] & (adjacent != center[:, None, None])
        second = torch.cat((self.one.masked_fill(~valid, n), adjacent.masked_fill(~keep, n).flatten(1)), 1)
        two, degree2, active = _ordered_unique(second, n, second.shape[1])
        limit = int(degree2.max())
        self.two, self.two_valid = two[:, :limit].contiguous(), active[:, :limit].contiguous()
        self.two_degree = degree2
        self.inverse_average_degree = degree2.double().mean().float().reciprocal()
        self.count = (degree + 1).float()[:, None]
        self.inverse = self.count.reciprocal()


def _sphere(ctx, inflated, passes):
    # Diffuse the radial map on the full, uncorrected mesh. Renormalizing
    # every five iterations preserves unit radius even in narrow folds.
    unit = F.normalize(inflated, dim=1)
    for _ in range(passes // 5):
        unit = F.normalize(ctx.average(unit, 5, positions=True), dim=1)
    return 100 * unit


def _defects(qsphere, faces, neighbors, valid):
    """Detect non-injective regions before correction. Return three morph maps."""
    n = len(qsphere)
    a, b, c = qsphere[faces].unbind(1)
    signed = (torch.linalg.cross(b-a, c-a)*a).sum(1)
    reversed_tri = signed <= 0
    # Cast rays through vertices, excluding their incident faces. For points
    # on a sphere, the chord bound encloses every possible intersection.
    radius2 = (a-b).square().sum(1).max()
    lower = torch.sqrt((1 - radius2 / 10000).clamp_min(0)) - .002
    ids = torch.arange(n, device=faces.device)[:, None].expand(-1, 2)
    t, touched = Grid(qsphere, faces).query(lower * qsphere, 1.002 * qsphere, ids, edge=True)
    ambiguous = touched | (t < 1.)
    ambiguous[faces[reversed_tri].flatten()] = True
    u, v = faces.flatten(), faces.roll(-1, 1).flatten()
    m = ambiguous[u] & ambiguous[v]
    roots = _roots(n, u[m], v[m])
    labels = torch.zeros_like(roots)
    labels[ambiguous] = torch.unique(roots[ambiguous], sorted=True, return_inverse=True)[1] + 1
    if labels.max() >= 1000:
        raise ValueError("too many defects for distinct 1000/2000 hemisphere codes")
    # Highest region number wins when consecutive one- or two-ring writes overlap.
    def expand(values):
        return torch.maximum(values, values[neighbors].masked_fill(~valid, 0).amax(1))
    border = expand(labels)
    outer = expand(border)
    hull = torch.where(outer == 0, 0, 2)
    hull = torch.where((outer == border) & (border != 0), -1, hull)
    hull = torch.where(outer == labels, labels, hull)
    return labels, border, hull, dict(reversed_faces=int(reversed_tri.sum()),
                                    overlapped_vertices=int((t < 1.).sum()),
                                    defect_vertices=int(ambiguous.sum()), regions=int(labels.max()))


def _pointset(xyz, labels, affine, tkr, count):
    """Write one scanner-RAS centroid per numbered pre-correction patch."""
    transform = xyz.new_tensor(affine, dtype=torch.float64) @ torch.linalg.inv(xyz.new_tensor(tkr, dtype=torch.float64))
    # Integer sums on the half-voxel lattice avoid nondeterministic reductions.
    sums = torch.zeros((count+1, 3), device=xyz.device, dtype=torch.long)
    sums.index_add_(0, labels, (xyz*2).round().long())
    sizes = torch.bincount(labels, minlength=count+1)[1:]
    centers = sums[1:][sizes > 0].double() / (2*sizes[sizes > 0, None])
    scanner = centers @ transform[:3, :3].T + transform[:3, 3]
    points = [dict(coordinates=dict(zip(("x", "y", "z"), p)), index=0, value=1,
                   count=0, legacy_stat=1) for p in scanner.tolist()]
    return dict(data_type="fs_pointset", points=points, vox2ras="scanner_ras")


def _premesh(path, smooth, device):
    """Fit the subject's own genus-zero prior to its uncorrected WM boundary."""
    coords, triangles = fs.read_geometry(str(path))
    prior = torch.as_tensor(coords, device=device, dtype=torch.float32)
    faces = torch.as_tensor(triangles.astype(np.int64), device=device)
    if not torch.isfinite(prior).all() or prior.abs().max() > 256:
        raise ValueError("invalid coordinates for a conformed surface")
    report = topology_counts(faces, len(prior))
    if report["holes"]:
        raise ValueError("pre-mesh prior is not genus zero")
    ctx = _Context(faces, len(prior))
    solver = Solver(SimpleNamespace(faces=faces))
    distance, hit = closest(prior, smooth, max_mm=2.)
    score = (1 - distance / 4).clamp_min(0)
    shift = (smooth[hit.clamp_min(0)] - prior) * score[:, None]
    shift = ctx.average(shift, 3, positions=True)
    proposed, fit = _checked_premesh_fit(prior, faces, shift, ctx, solver)
    report.update(fit_vertices=int((score > 0).sum()), **fit)
    return proposed, faces, report


def _checked_premesh_fit(prior, faces, shift, ctx, solver):
    """Backtrack a single WM surface, checking the full mesh after each update."""
    a, b, c = prior[faces].unbind(1)
    reference = torch.linalg.cross(b-a, c-a)
    original_steps, extra_steps = 20, 6
    extra_vertices = 0
    for iteration in range(original_steps + extra_steps + 1):
        proposed = prior + shift
        a, b, c = proposed[faces].unbind(1)
        bad = solver.intersections(proposed)
        bad[faces[(torch.linalg.cross(b-a, c-a)*reference).sum(1) <= 0].flatten()] = True
        if not bad.any():
            break
        if iteration == original_steps + extra_steps:
            raise ValueError("could not resolve intersections in premesh fit")
        if iteration < 3:
            shift[bad] *= .5
        else:
            # Revert an expanding local patch to the already checked prior.
            conservative = bad
            rings = 1 + (iteration-3)//4
            if iteration >= original_steps:
                # The twentieth update reached five rings. Check that update
                # before expanding further, one ring per additional attempt.
                rings = 6 + iteration - original_steps
            for _ in range(rings):
                conservative = conservative | (conservative[ctx.one] & ctx.one_valid).any(1)
            if iteration >= original_steps:
                # A zeroed shift stays zero, so count each reverted vertex once.
                extra_vertices += int((conservative & (shift != 0).any(1)).sum())
                if extra_vertices > len(prior) // 50:
                    raise ValueError("could not resolve intersections in premesh fit")
            shift[conservative] = 0.
    report = dict(backtracks=iteration, mean_shift_mm=float(shift.norm(dim=1).mean()))
    if iteration >= original_steps:
        report["extra_rollback_vertices"] = extra_vertices
    if not report["mean_shift_mm"] > 0:
        raise ValueError("no template support on the pre-correction WM boundary")
    return proposed, report


def _class_stats(brain, wm):
    white = wm >= 5
    clipped = torch.where(white, brain.clamp_max(110), brain)
    def sigma(sample):
        values = sample.double()
        if not len(values):
            raise ValueError("no gray/white interface intensities")
        return (values.square().mean()-values.mean().square()).clamp_min(0).sqrt().float()
    def near(mask):
        return F.max_pool3d(mask[None, None].float(), 3, 1, 1)[0, 0].bool()
    sw = sigma(clipped[white & near(~white) & (clipped >= 70)])
    sg = sigma(clipped[~white & near(white) & (clipped >= 30) & (clipped <= 110)])
    return clipped, sw, sg


def _sample_mode(clipped, positions, ras_to_voxel):
    x, y, z = positions.unbind(1)
    ijk = (x[:, None]*ras_to_voxel[:3, 0]+y[:, None]*ras_to_voxel[:3, 1]
           + z[:, None]*ras_to_voxel[:3, 2]+ras_to_voxel[:3, 3])
    valid = ((ijk >= -.5) & (ijk < 255.5)).all(1)
    xyz = ijk.clamp(0, 255).double()
    lo = xyz.long()
    hi = (lo+1).clamp_max(255)
    weight = xyz-lo
    values = torch.zeros(len(xyz), device=xyz.device, dtype=torch.float64)
    for corner in range(8):
        keys = [(hi if corner & bit else lo)[:, axis] for axis, bit in enumerate((4, 2, 1))]
        a, b, c = [weight[:, j] if corner & bit else 1-weight[:, j]
                   for j, bit in enumerate((4, 2, 1))]
        values += a*b*c*clipped[tuple(keys)]
    bins = torch.bincount((values[valid]+.5).floor().long(), minlength=256)
    if not bins[1:].any():
        raise ValueError("no valid samples at the gray/white boundary")
    return (bins[1:].argmax()+1).float()


def _autodet(xyz, faces, stats, ras_to_voxel, hemi):
    """Use the same border modes and interface sigmas as autodet_gwstats_python."""
    from .mesh_labels_gpu import _topology
    clipped, sw, sg = stats
    normals, _ = _topology(xyz, faces)
    white = _sample_mode(clipped, xyz-normals, ras_to_voxel)
    gray = _sample_mode(clipped, xyz+normals, ras_to_voxel)
    low, high = gray-3*sg, gray-sg
    csf = (gray.double()-2*sg.double()).float()
    border, gray_limit = white+sw, white-sw
    w, g, ws, gs, lo, hi, c, b, top, mid, out = torch.stack(
        (white, gray, sw, sg, low, high, csf, border, gray_limit,
         (gray_limit+low)*.5, (csf+high)*.5)).tolist()
    return dict(hemicode=1 if hemi == "lh" else 2, white_border_hi=b, white_border_low=g,
                white_outside_low=hi, white_inside_hi=120., white_outside_hi=b,
                pial_border_hi=hi, pial_border_low=lo, pial_outside_low=10.,
                pial_inside_hi=top, pial_outside_hi=out, use_mode=1, variablesigma=3.,
                std_scale=1., adWHITE_MATTER_MEAN=110., MAX_WHITE=120., MIN_BORDER_WHITE=85.,
                MAX_BORDER_WHITE=105., MAX_GRAY=95., MID_GRAY=mid, MIN_GRAY_AT_CSF_BORDER=40.,
                MAX_GRAY_AT_CSF_BORDER=75., MIN_CSF=10., adMAX_CSF=40., white_mean=w,
                white_mode=w, white_std=ws, gray_mean=g, gray_mode=g, gray_std=gs,
                min_border_white=g, max_border_white=b, min_gray_at_white_border=hi,
                max_gray=top, min_gray_at_csf_border=lo, max_gray_at_csf_border=hi,
                min_csf=10., max_csf=c, max_gray_scale=0., max_scale_down=.2)


@torch.no_grad()
def run_topology(root, device, *, defer_sphere_alias=False, sphere_passes=1100):
    """Build pre-correction meshes and CUDA defect diagnostics.

    If registration runs later, defer_sphere_alias leaves both registered
    sphere links to the caller. Curvature aliases are still required.
    The quick sphere uses five-pass groups. Set sphere_passes=900 for v14.
    """
    from .mesh_labels_gpu import _cortex, _prepare_aseg
    from .autodet_gwstats_python import format_autodet_stats
    root = Path(root)
    target = torch.device(device)
    if target.type != "cuda" or target.index is None:
        raise ValueError("expected explicit cuda:N")
    if not isinstance(sphere_passes, int) or sphere_passes <= 0 or sphere_passes % 5:
        raise ValueError("sphere_passes must be a positive multiple of five")
    surf = root / "surf"
    aliases = {"white.H": "white.preaparc.H", "white.K": "white.preaparc.K"}
    if not defer_sphere_alias:
        aliases["fsaverage.sphere.reg"] = "sphere.reg"
    names = ("orig.nofix", "smoothwm.nofix", "inflated.nofix", "qsphere.nofix", "orig.premesh",
             "defect_labels", "defect_borders", "defect_chull", "defects.pointset")
    paths = [surf/f"{hemi}.{name}" for hemi in ("lh", "rh") for name in (*names, *aliases)]
    paths.extend(surf/f"autodet.gw.stats.{h}.dat" for h in ("lh", "rh"))
    paths.append(root/"mri/surface.defects.mgz")
    for path in paths:
        if path.exists() or path.is_symlink():
            raise FileExistsError(path)
    for hemi in ("lh", "rh"):
        for key in (*aliases.values(), "orig"):
            if not (surf/f"{hemi}.{key}").is_file():
                raise FileNotFoundError(surf/f"{hemi}.{key}")
    tick = perf_counter()
    report = {"device": str(target), "defer_sphere_alias": defer_sphere_alias,
              "sphere_passes": sphere_passes, "outputs": [str(p.relative_to(root)) for p in paths],
              "defect_method": "spherical overlaps and flipped faces on uncorrected tessellation",
              "premesh_method": "genus-zero prior fitted to individual uncorrected WM"}
    original, filled, norm = [nib.load(root/"mri"/(key+".mgz")) for key in ("orig", "filled", "norm")]
    brain, wm, aseg = [nib.load(root/"mri"/(key+".mgz")) for key in ("brain.finalsurfs", "wm", "aseg.presurf")]
    if any(image.get_data_dtype() != np.dtype("uint8") for image in (filled, norm, brain, wm)):
        raise ValueError("filled, norm, brain.finalsurfs and wm must be uint8")
    for image in (original, filled, norm, brain, wm, aseg):
        if image.shape != (256, 256, 256) or not np.allclose(image.affine, original.affine, atol=.0001, rtol=0):
            raise ValueError("mismatched topology input geometry")
    affine = original.header.get_vox2ras_tkr()
    with torch.cuda.device(target):
        seg, gray = _prepare_aseg(aseg, target)
        stats = _class_stats(*(torch.as_tensor(np.asarray(im.dataobj, dtype=np.uint8), device=target)
                               for im in (brain, wm)))
        raw = torch.as_tensor(np.asarray(filled.dataobj, dtype=np.int32), device=target)
        if ((raw != 0) & (raw != 127) & (raw != 255)).any():
            raise ValueError("invalid hemisphere codes in filled.mgz")
        intensity = torch.as_tensor(np.asarray(norm.dataobj, dtype=np.float32), device=target)
        if not torch.isfinite(intensity).all():
            raise ValueError("nonfinite norm")
        defects = torch.zeros_like(raw)
        world = torch.linalg.inv(torch.as_tensor(affine, device=target, dtype=torch.float64)).float()
        for index, (hemi, code) in enumerate((("lh", 255), ("rh", 127))):
            start = perf_counter()
            xyz, faces, summary = _surface(raw, intensity, code, affine)
            summary["tessellation_seconds"] = perf_counter()-start
            ctx = _Irregular(faces, len(xyz))
            smooth = ctx.average(xyz, 3, positions=True)
            state = ctx.integrate(vertices=smooth, niterations=10, rms_target=.015)
            inflated, _ = ctx.finalize(coordinates=state["coordinates"], original_vertices=smooth,
                                       sulc=state["sulc"])
            qsphere = _sphere(ctx, inflated, sphere_passes)
            if not torch.isfinite(qsphere).all() or (qsphere.norm(dim=1) < 99.99).any():
                raise ValueError("degenerate quick sphere")
            for name, points in zip(names[:4], (xyz, smooth, inflated, qsphere)):
                _geometry(root, f"{hemi}.{name}", points, faces, original.header)
            summary["inflation_sphere_seconds"] = perf_counter()-start-summary["tessellation_seconds"]
            patch_start = perf_counter()
            labels, border, hull, details = _defects(qsphere, faces, ctx.one, ctx.one_valid)
            if summary["holes"] and not details["regions"]:
                raise RuntimeError("sphere did not localize any defects on nonzero-genus mesh")
            for key, data in zip(names[5:8], (labels, border, hull)):
                fs.write_morph_data(surf/f"{hemi}.{key}", data.float().cpu().numpy(), fnum=len(faces))
            cortex = _cortex(xyz, faces, seg, gray, keep_hip_amyg=False, largest_only=False)
            filtered = torch.where(cortex, labels, 0)
            details["projected_defect_vertices"] = int((filtered != 0).sum())
            points = _pointset(xyz, filtered, original.affine, affine, details["regions"])
            (surf/f"{hemi}.defects.pointset").write_text(json.dumps(points, indent=4, allow_nan=False)+"\n")
            details["cortical_regions"] = len(points["points"])
            defects = project_defects(xyz, faces, filtered, defects, world, offset=1000*(index+1),
                                      voxel_size_x=1., merge=bool(index))
            summary.update(details, defect_seconds=perf_counter()-patch_start)
            fit_start = perf_counter()
            premesh, triangles, result = _premesh(surf/f"{hemi}.orig", smooth, target)
            _geometry(root, f"{hemi}.orig.premesh", premesh, triangles, original.header)
            ad = _autodet(premesh, triangles, stats, world, hemi)
            (surf/f"autodet.gw.stats.{hemi}.dat").write_text(format_autodet_stats(ad))
            summary["autodet"] = {key: ad[key] for key in ("white_mean", "gray_mean", "white_std", "gray_std")}
            for name, source in aliases.items():
                (surf/f"{hemi}.{name}").symlink_to(f"{hemi}.{source}")
            summary.update(premesh=result, fit_seconds=perf_counter()-fit_start,
                           total_seconds=perf_counter()-start)
            report[hemi] = summary
        header = original.header.copy()
        header.set_data_dtype(np.int32)
        nib.save(nib.MGHImage(defects.cpu().numpy(), original.affine, header=header), paths[-1])
        report.update(defect_voxels=int((defects > 0).sum()),
                      holes=report["lh"]["holes"]+report["rh"]["holes"],
                      total_seconds=perf_counter()-tick)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--defer-sphere-alias", action="store_true")
    parser.add_argument("--sphere-passes", type=int, default=1100)
    args = parser.parse_args()
    report = run_topology(args.root, args.device, defer_sphere_alias=args.defer_sphere_alias,
                          sphere_passes=args.sphere_passes)
    print(json.dumps(report, indent=2, allow_nan=False))
