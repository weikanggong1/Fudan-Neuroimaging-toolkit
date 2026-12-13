"""Offline comparison of all 261 scientific files in an extended single-T1 run."""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import nibabel as nib
import nibabel.freesurfer.io as fs
import numpy as np
from scipy.spatial import cKDTree

from audit_mesh_extended import audit as audit_standard
from compare_mesh_more_metrics import curvature
from fnit.recon_all.expected_outputs import paths
from fnit.recon_all.mesh_outputs import extended_paths


def _numeric(a):
    a = np.asarray(a)
    if not np.isfinite(a).all():
        raise ValueError("Nonfinite values")
    return a


def _matrix(path, *, reference=False):
    text = path.read_text()
    if path.suffix == ".lta":
        lines = text.splitlines()
        i = next(i for i, row in enumerate(lines) if row.split() == ["1", "4", "4"])
        x = np.array([row.split() for row in lines[i+1:i+5]], float)
        mode = int(re.search(r"(?m)^type\s*=\s*(\d+)", text).group(1))
    else:
        x = np.eye(4)
        x[:3] = np.asarray(re.split(r"Linear_Transform\s*=", text)[1].split(";")[0].split(),
                           float).reshape(3, 4)
        mode = 1
    # Native float32 matrix inversion can leave the homogeneous scale
    # one ULP either side of 1. Keep the FNIT export test stricter.
    tol = 2 * np.finfo(np.float32).eps if reference else 1e-7
    if (x.shape != (4, 4) or not np.allclose(x[3], (0, 0, 0, 1), rtol=0, atol=tol)
            or abs(np.linalg.det(x[:3, :3])) < 1e-9):
        raise ValueError("Invalid homogeneous transform")
    return mode, _numeric(x)


def _vertices(path):
    x, f = fs.read_geometry(path)
    if (x.ndim != 2 or x.shape[1] != 3 or f.ndim != 2 or f.shape[1] != 3
            or not len(f) or f.min() < 0 or f.max() >= len(x)):
        raise ValueError("Invalid surface geometry")
    return _numeric(x)


def _labels(path, count, *, reference=False):
    ids, scalars = fs.read_label(path, read_scalars=True)
    ids = np.atleast_1d(ids).astype(np.int64)
    repeated = len(ids) - len(np.unique(ids))
    if len(ids) and (ids.min() < 0 or ids.max() >= count or (repeated and not reference)):
        raise ValueError("Invalid label vertices")
    text = path.read_text().splitlines()
    if int(text[1]) != len(ids):
        raise ValueError("Label count disagrees with header")
    if len(ids):
        _numeric(np.loadtxt(path, skiprows=2, ndmin=2)[:, 1:5])
    mask = np.zeros(count, bool)
    mask[ids] = True
    return mask, repeated


def _holes(root):
    measures = {}
    for line in (root/"stats/aseg.stats").read_text().splitlines():
        if line.startswith("# Measure "):
            key = line.split(",")[0].split()[-1]
            if key in ("lhSurfaceHoles", "rhSurfaceHoles", "SurfaceHoles"):
                measures[key] = float(line.split(",")[-2])
    for h in ("lh", "rh"):
        v, f = fs.read_geometry(root/"surf"/(h+".orig.nofix"))
        # Euler characteristic for a closed triangular surface. Explicitly
        # check that each undirected edge occurs exactly twice.
        a = f.flatten().astype(np.int64)
        b = f[:, (1, 2, 0)].flatten().astype(np.int64)
        _, count = np.unique(np.minimum(a, b)*len(v)+np.maximum(a, b), return_counts=True)
        if not np.all(count == 2):
            raise ValueError("Nonmanifold raw mesh")
        if measures[h+"SurfaceHoles"] != (2-len(v)+len(count)-len(f))/2:
            raise ValueError("Hole count disagrees with raw mesh")
    if measures["SurfaceHoles"] != measures["lhSurfaceHoles"] + measures["rhSurfaceHoles"]:
        raise ValueError("Hole totals do not match")
    return measures


def compare(candidate, reference):
    if candidate.resolve() == reference.resolve():
        raise ValueError("Use two independent subject directories")
    for name in extended_paths():
        a, b = candidate/name, reference/name
        for p, base_dir in ((a, candidate), (b, reference)):
            if (not p.is_file() or not p.stat().st_size
                    or not p.resolve().is_relative_to(base_dir.resolve())):
                raise ValueError(f"Missing, empty or external file: {name}")
        if a.samefile(b):
            raise ValueError(f"Candidate and reference share a file: {name}")
    base = audit_standard(candidate, reference)
    results, errors = base["results"], base["errors"]
    for name, row in results.items():
        if row.get("absent") or row.get("extra"):
            errors[name] = "Unmatched data rows"
        if name.endswith(".curv.stats"):
            x, y = curvature(candidate/name), curvature(reference/name)
            row["absolute_errors"] = {k: abs(v - y[k]) for k, v in x.items()}
    # Establish identity before interpolation. Conform is a measured output,
    # so report even a one-level rounding difference on the common grid.
    for key in ("mri/rawavg.mgz", "mri/orig/001.mgz"):
        if results.get(key, {}).get("different") != 0:
            raise ValueError(f"Unmatched native T1w: {key}")
    key = "mri/orig.mgz"
    if key in results:
        x, y = (nib.load(d/key).get_fdata(dtype=np.float32) for d in (candidate, reference))
        results[key]["max_abs"] = float(np.abs(x-y).max())
    maps = {}
    for h in ("lh", "rh"):
        for kind in ("white", "orig.nofix"):
            x, y = (_vertices(root/"surf"/(h+"."+kind)) for root in (candidate, reference))
            maps[h, kind] = (len(x), len(y), cKDTree(y).query(x)[1])
    extra = sorted(set(extended_paths())-set(paths()))
    for name in extra:
        a, b = candidate/name, reference/name
        try:
            h, _, key = a.name.partition(".")
            if a.suffix in (".lta", ".xfm"):
                t1, x = _matrix(a)
                t2, y = _matrix(b, reference=True)
                out = {"candidate_type": t1, "reference_type": t2,
                       "bottom_row": x[3].tolist(), "reference_bottom_row": y[3].tolist()}
                if t1 != t2:
                    raise ValueError("Different coordinate conventions")
                out["matrix_max_abs"] = float(np.abs(x-y).max())
            elif a.name == "aseg.auto_noCCseg.mgz":
                x, y = nib.load(a), nib.load(b)
                if x.shape != y.shape or not np.allclose(x.affine, y.affine, atol=1e-4, rtol=0):
                    raise ValueError("Grid differs")
                out = {"voxel_disagreements": int(np.count_nonzero(
                    _numeric(x.dataobj) != _numeric(y.dataobj)))}
            elif a.suffix == ".label":
                n, m, lookup = maps[h, "orig.nofix" if key == "nofix.cortex.label" else "white"]
                x, _ = _labels(a, n)
                # Some native cortex.label files repeat valid vertex IDs.
                # Retain their row counts and measure the unique support.
                y, duplicates = _labels(b, m, reference=True)
                mapped = y[lookup]
                total = int(x.sum()+mapped.sum())
                out = {"vertices": int(x.sum()), "reference_vertices": int(y.sum()),
                       "reference_duplicate_rows": duplicates,
                       "projected_dice": float(2*(x & mapped).sum()/total) if total else None}
            elif a.suffix == ".ctab":
                def table(path):
                    entries = [row.split() for row in path.read_text().splitlines()
                               if row.strip() and not row.startswith("#")]
                    for row in entries:
                        if len(row) != 6 or not all(0 <= int(v) <= 255 for v in row[2:]):
                            raise ValueError("Malformed color table")
                    return entries
                x, y = table(a), table(b)
                if not x or x != y:
                    raise ValueError("Color table entry mismatch")
                out = {"rows": len(x), "same_entries": x == y}
            elif a.suffix == ".pointset":
                def points(path):
                    pts = json.loads(path.read_text())["points"]
                    _numeric([[p["coordinates"][axis] for axis in "xyz"] for p in pts])
                    return len(pts)
                out = {"points": points(a), "reference_points": points(b)}
            elif a.suffix == ".dat":
                def values(path):
                    return _numeric([float(z) for z in re.findall(
                        r"(?<![A-Za-z0-9_])[+-]?\d+(?:\.\d+)?(?:e[+-]?\d+)?", path.read_text(), re.I)])
                x, y = values(a), values(b)
                if not len(x) or x.shape != y.shape:
                    raise ValueError("Statistics columns differ")
                out = {"count": len(x), "mae": float(np.abs(x-y).mean())}
            elif key in ("defect_labels", "defect_borders", "defect_chull", "white.H", "white.K"):
                x, y = (_numeric(fs.read_morph_data(p)) for p in (a, b))
                n, m, idx = maps[h, "orig.nofix" if key.startswith("defect") else "white"]
                if (len(x), len(y)) != (n, m):
                    raise ValueError("Incompatible morphometry vertex count")
                out = {"vertices": n, "reference_vertices": m}
                if key.startswith("defect"):
                    out.update(nonzero=int(np.count_nonzero(x)), reference_nonzero=int(np.count_nonzero(y)))
                else:
                    out.update(mapped_mae=float(np.abs(x-y[idx]).mean()))
            else:
                x, y = _vertices(a), _vertices(b)
                out = {"vertices": len(x), "reference_vertices": len(y)}
                if key in ("orig.nofix", "orig.premesh", "smoothwm.nofix"):
                    out["symmetric_nearest_vertex_mm"] = float(np.mean(
                        np.r_[cKDTree(y).query(x)[0], cKDTree(x).query(y)[0]]))
            results[name] = out
        except Exception as exc:
            errors[name] = str(exc).replace(str(candidate), "candidate").replace(str(reference), "reference")
    return dict(checked=len(results), expected=len(extended_paths()), errors=errors,
                holes=_holes(candidate), reference_holes=_holes(reference), results=results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("candidate", "reference", "output"):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    report = compare(args.candidate, args.reference)
    with args.output.open("x") as f:
        json.dump(report, f, allow_nan=False, indent=2)
        f.write("\n")
    print(report["checked"], report["errors"])
    if report["errors"] or report["checked"] != report["expected"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
