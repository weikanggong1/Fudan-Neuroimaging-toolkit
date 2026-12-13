"""CUDA surface label projection and anatomical masks for the extended mesh profile."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import perf_counter

import nibabel as nib
import nibabel.freesurfer.io as fs
import numpy as np
import torch
import torch.nn.functional as F

from fnit.weights import verify_file
from .assets import ASSET_FILES
from .label2annot_python import _color_table
from .mesh_folding_gpu import _Normals
from .mesh_wm_labels_gpu import closest


_GROUPS = {"BA": 14, "BA_thresh": 14, "vpnl": 8}
_CTABS = {"aparc": "aparc.annot", "aparc.DKTatlas": "aparc.annot.DKTatlas",
          "aparc.a2009s": "aparc.annot.a2009s", "BA_exvivo": "BA_exvivo",
          "BA_exvivo.thresh": "BA_exvivo.thresh"}


def _asset(weights, key):
    size, sha, _ = ASSET_FILES[key]
    path = Path(weights) / key
    if not verify_file(path, size, sha):
        raise ValueError(f"missing or unverified label asset {key}")
    return path


def _table(weights, suffix):
    if suffix not in _GROUPS:
        raise ValueError("expected BA, BA_thresh or vpnl")
    entries = _color_table(_asset(weights, f"average/colortable_{suffix}.txt"))
    entries.setdefault(0, ("unknown", (0, 0, 0, 0)))
    if set(entries) != set(range(1 + _GROUPS[suffix])):
        raise ValueError("unexpected label lookup table")
    names, colors = zip(*(entries[i] for i in range(len(entries))))
    return list(names), list(colors)


def _geometry(path, device):
    points, faces = fs.read_geometry(path)
    xyz = torch.as_tensor(points, device=device, dtype=torch.float32)
    tri = torch.as_tensor(faces.astype("int64"), device=device)
    if (not len(xyz) or not len(tri) or not torch.isfinite(xyz).all()
            or (tri < 0).any() or (tri >= len(xyz)).any()):
        raise ValueError(f"invalid geometry in {path}")
    return xyz, tri


def _scaled(xyz):
    """Same radius convention as FNIT SurfaceLabelMapper. Retain the origin."""
    v = xyz.double()
    center = (v.amin(0) + v.amax(0)) / 2
    radius = (v - center).norm(dim=1).mean()
    if not (radius > 0):
        raise ValueError("empty registration sphere")
    return xyz * (100 / radius).float()


def _read(path, device):
    ids, values = fs.read_label(path, read_scalars=True)
    return (torch.as_tensor(np.atleast_1d(ids), device=device, dtype=torch.long),
            torch.as_tensor(np.atleast_1d(values), device=device, dtype=torch.float32))


def _write(path, subject, xyz, ids, values=None):
    if values is None:
        values = xyz.new_zeros(len(ids))
    rows = torch.cat((ids[:, None], xyz[ids], values[:, None]), dim=1)
    header = f"#!ascii label  , from subject {subject} vox2ras=TkReg\n{len(ids)}"
    with path.open("x", encoding="ascii", newline="\n") as stream:
        np.savetxt(stream, rows.cpu().numpy(), fmt="%d  %.3f  %.3f  %.3f %.10f",
                   header=header, comments="")


def _transfer(forward, reverse, ids, values):
    """First source row wins. Add unmapped reverse hits in target-ID order."""
    n = len(ids)
    rows = torch.arange(n, device=ids.device)
    first = torch.full_like(reverse, n)
    mapped = forward[ids]
    first.scatter_reduce_(0, mapped, rows, "amin")
    use = first[mapped] == rows
    source = torch.full_like(forward, n)
    source.scatter_reduce_(0, ids, rows, "amin")
    back = source[reverse]
    extra = torch.where((first == n) & (back < n))[0]
    output = torch.cat((mapped[use], extra))
    stats = torch.cat((values[use], values[back[extra]]))
    return output, stats, len(extra)


def _project(root, weights, hemi, target):
    surf = root / "surf"
    white, mesh = _geometry(surf / f"{hemi}.white", target)
    sphere, faces = _geometry(surf / f"{hemi}.sphere.reg", target)
    if len(white) != len(sphere) or not torch.equal(mesh, faces):
        raise ValueError("white and sphere.reg must share vertex order and faces")
    path = _asset(weights, f"subjects/fsaverage/surf/{hemi}.sphere.reg")
    source = _scaled(_geometry(path, target)[0])
    sphere = _scaled(sphere)
    forward, reverse = closest(source, sphere)[1], closest(sphere, source)[1]
    if (forward < 0).any() or (reverse < 0).any():
        raise ValueError("incomplete nearest-neighbor mapping")
    counts = {}
    for group in _GROUPS:
        for name in _table(weights, group)[0][1:]:
            filename = f"{hemi}.{name}.label"
            ids, values = _read(_asset(weights, "subjects/fsaverage/label/" + filename), target)
            indices, stats, added = _transfer(forward, reverse, ids, values)
            _write(root / "label" / filename, root.name, white, indices, stats)
            counts[name] = {"vertices": len(indices), "reverse_only": added}
    return counts


@torch.inference_mode()
def mapped_annotation(root, weights, hemi, suffix, device):
    """Resolve overlapping projected labels with FreeSurfer's last max-stat winner."""
    root, target = Path(root), torch.device(device)
    if hemi not in ("lh", "rh") or target.type != "cuda" or target.index is None:
        raise ValueError("expected lh/rh and cuda:N")
    names, colors = _table(weights, suffix)
    n = len(fs.read_geometry(root / "surf" / f"{hemi}.white")[0])
    labels = torch.zeros(n, device=target, dtype=torch.long)
    best = torch.zeros(n, device=target)
    for i, name in enumerate(names[1:], 1):
        ids, values = _read(root / "label" / f"{hemi}.{name}.label", target)
        if (ids < 0).any() or (ids >= n).any() or not torch.isfinite(values).all():
            raise ValueError(f"invalid projected label {name}")
        # Thresholded templates can contain only zeros. A tie goes to the
        # later label in color-table order, including the initial zero tie.
        take = values >= best[ids]
        active = ids[take]
        labels[active] = i
        best[active] = values[take]
    return labels, names, colors


def _topology(xyz, faces):
    """Incidence in face order. A nofix mesh may have repeated neighbors."""
    n = len(xyz)
    row, order = faces.flatten().sort(stable=True)
    degree = torch.bincount(row, minlength=n)
    width = int(degree.max())
    if width > 128 or not degree.all():
        raise ValueError("invalid or unsupported vertex degree")
    slots = torch.arange(width, device=xyz.device)
    good = slots < degree[:, None]
    indices = order[(degree.cumsum(0) - degree)[:, None] + torch.where(good, slots, 0)]
    tri, corner = indices // 3, indices % 3
    prev, nxt = faces[tri, (corner + 2) % 3], faces[tri, (corner + 1) % 3]
    normals = _Normals(prev, nxt, good).evaluate_tensor(xyz)
    self_id = torch.arange(n, device=xyz.device)[:, None]
    adjacent = torch.cat([torch.where(good, v, self_id) for v in (prev, nxt)], 1)
    return normals, adjacent


def _largest(mask, faces):
    """Union by smaller root with concurrent path compression and stable ties."""
    parent = torch.arange(len(mask), device=mask.device)
    a, b = faces.flatten(), faces.roll(-1, 1).flatten()
    keep = mask[a] & mask[b]
    a, b = a[keep], b[keep]
    if not len(a):
        return mask & (mask.int().cumsum(0) == 1)
    for _ in range(64):
        u, v = parent[a], parent[b]
        if torch.equal(u, v):
            break
        parent.scatter_reduce_(0, torch.maximum(u, v), torch.minimum(u, v), "amin")
        parent = parent[parent[parent]]
    else:
        raise RuntimeError("surface component union did not converge")
    counts = torch.bincount(parent[mask], minlength=len(mask))
    return mask & (parent == counts.argmax())


def _prepare_aseg(image, device):
    if (image.shape != (256,) * 3 or nib.aff2axcodes(image.affine) != ("L", "I", "A")
            or not np.allclose(image.header.get_zooms()[:3], 1., rtol=0, atol=1e-5)):
        raise ValueError("expected aseg.presurf on the 256³ 1 mm LIA grid")
    seg = torch.as_tensor(np.asarray(image.dataobj, dtype="int32"), device=device).contiguous()
    z = torch.arange(256, device=device)
    for code in (4, 43):
        select = seg == code
        last = torch.where(select.any((0, 1)), z, -1).amax()
        seg.masked_fill_(select & (z > last - 4), 0)
    gray = ((seg == 3) | (seg == 42)).float()[None, None]
    for kernel in ((11, 1, 1), (1, 11, 1), (1, 1, 11)):
        gray = F.max_pool3d(gray, kernel, 1, tuple(w // 2 for w in kernel))
    return seg, gray[0, 0].bool()


def _voxel(points):
    x, y, z = points.unbind(-1)
    return torch.stack((128 - x, 128 - z, 128 + y), -1)


def _nearest(seg, voxel):
    index = (voxel + .5).floor().long()
    inside = ((index >= 0) & (index < 256)).all(-1)
    return seg[tuple(index.clamp_(0, 255).unbind(-1))].masked_fill_(~inside, 0)


def _white(values):
    ids = values.new_tensor([2, 41, 187, 186, 28, 60, 7, 46])
    return torch.isin(values, ids) | ((values >= 251) & (values <= 255))


def _cortex(xyz, faces, seg, gray, keep_hip_amyg, *, largest_only=True):
    """FNIT cortex_label_mask with outward samples and graph morphology on CUDA."""
    normals, adj = _topology(xyz, faces)
    xyz = xyz.double()
    depths = torch.arange(5, device=xyz.device).double() * .5
    profile = _nearest(seg, _voxel(xyz[:, None] + depths[:, None] * normals[:, None].double()))
    initial = profile[:, :1]
    exclude = [4, 43, 5, 44, 14, 11, 50, 13, 52, 10, 49, 16, 28, 60]
    if not keep_hip_amyg:
        exclude += [17, 18, 53, 54]
    lesion = ((profile == 25) | (profile == 57)).any(1)
    bad = torch.isin(profile, profile.new_tensor(exclude)) | ((profile >= 251) & (profile <= 255))
    bad |= _white(initial) & _white(profile) & (profile != initial)
    non = bad.any(1) | lesion

    voxel = _voxel(xyz)
    center = (voxel + .5).floor().long().clamp_(0, 255)
    delta = torch.arange(-2, 3, device=xyz.device)
    offsets = torch.cartesian_prod(delta, delta, delta)
    # Sample 5³ neighborhoods only at surface vertices, clamping at image edges.
    for i in range(0, len(xyz), 32768):
        sl = slice(i, i + 32768)
        box = (center[sl, None] + offsets).clamp_(0, 255)
        labels = seg[tuple(box.unbind(-1))]
        left, right = (labels == 10).sum(1), (labels == 49).sum(1)
        non[sl] |= ((left > 0) & (left >= right) & (labels == 4).any(1)
                    | (right > left) & (labels == 43).any(1))
    shifted = voxel[:, None].expand(-1, 21, -1).clone()
    shifted[..., 1] -= torch.arange(21, device=xyz.device) * .5
    samples = _nearest(seg, shifted)
    putamen = (samples == 12) | (samples == 51)
    non |= putamen[:, :3].any(1) & (putamen.sum(1) > 10)
    non |= ~gray[tuple(voxel.floor().long().clamp_(0, 255).T)]
    non |= non[adj].any(1)
    non &= non[adj].all(1)
    mask = ~(_largest(non, faces) | (non & lesion))
    for _ in range(4):
        mask &= mask[adj].all(1)
    for _ in range(4):
        mask |= mask[adj].any(1)
    # A topological defect can disconnect an otherwise valid cortical
    # patch. Retain such patches only for pre-repair defect projection.
    return _largest(mask, faces) if largest_only else mask


@torch.inference_mode()
def run_labels(root, weights, device):
    """Write 72 projected and four anatomical labels before atlas annotation."""
    root, weights, target = Path(root), Path(weights), torch.device(device)
    if target.type != "cuda" or target.index is None:
        raise ValueError("surface labels require cuda:N")
    for hemi in ("lh", "rh"):
        for surface in ("orig.nofix", "white.preaparc", "white", "sphere.reg"):
            path = root / "surf" / f"{hemi}.{surface}"
            if not path.is_file():
                raise FileNotFoundError(path)
    directory = root / "label"
    directory.mkdir(parents=True, exist_ok=True)
    if any((directory / Path(key).name).exists() for key in ASSET_FILES
           if key.startswith("subjects/fsaverage/label/") and key.endswith(".label")):
        raise FileExistsError("projected labels already present")
    for hemi in ("lh", "rh"):
        for name in ("nofix.cortex", "cortex+hipamyg"):
            if (directory / f"{hemi}.{name}.label").exists():
                raise FileExistsError("anatomical labels already present")
    report = {"device": str(target), "labels": {}, "seconds": {}}
    with torch.cuda.device(target), torch.autocast("cuda", enabled=False):
        torch.cuda.synchronize(target)
        start = perf_counter()
        seg, gray = _prepare_aseg(nib.load(root / "mri/aseg.presurf.mgz"), target)
        for hemi in ("lh", "rh"):
            for name, surf, keep in (("nofix.cortex", "orig.nofix", False),
                                     ("cortex+hipamyg", "white.preaparc", True)):
                xyz, faces = _geometry(root / "surf" / f"{hemi}.{surf}", target)
                ids = torch.where(_cortex(xyz, faces, seg, gray, keep))[0]
                if not len(ids):
                    raise ValueError(f"empty {hemi}.{name}")
                _write(directory / f"{hemi}.{name}.label", "", xyz, ids)
                report["labels"][f"{hemi}.{name}"] = {"vertices": len(ids)}
        midpoint = perf_counter()
        for hemi in ("lh", "rh"):
            projected = _project(root, weights, hemi, target)
            report["labels"].update({f"{hemi}.{key}": value for key, value in projected.items()})
        finish = perf_counter()
    report["seconds"].update(cortex=midpoint-start, projection=finish-midpoint, total=finish-start)
    return report


def write_ctabs(root):
    """Export the five color tables from this subject's generated annotations."""
    label = Path(root) / "label"
    report = {}
    for key, base in _CTABS.items():
        _, table, names = fs.read_annot(label / f"lh.{key}.annot", orig_ids=True)
        path = label / f"{base}.ctab"
        with path.open("x", encoding="utf-8", newline="\n") as stream:
            for i, (name, row) in enumerate(zip(names, table)):
                r, g, b, t = row[:4]
                stream.write(f"{i:3d}  {name.decode():<31} {r:3d} {g:3d} {b:3d}  {t:3d}\n")
        report[path.name] = len(names)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    result = run_labels(args.root, args.weights, args.device)
    result["ctabs"] = write_ctabs(args.root)
    print(json.dumps(result, indent=2, allow_nan=False))
