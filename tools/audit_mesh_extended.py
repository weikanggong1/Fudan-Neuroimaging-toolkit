"""Offline, paired audit of the 138 FNIT paths. No model-stage inputs."""
import argparse
import csv
import json
from pathlib import Path

import nibabel as nib
import nibabel.freesurfer.io as fs
import numpy as np
from scipy.spatial import cKDTree

from fnit.recon_all.expected_outputs import paths, SURFACES


def _summary(x):
    return dict(mean=float(x.mean(dtype=np.float64)),
                p95=float(np.percentile(x, 95)), maximum=float(x.max()))


def _different(a, b):
    return int(np.count_nonzero(a != b))


def _dice(x, y):
    n = int(x.sum()) + int(y.sum())
    return float(2 * np.count_nonzero(x & y) / n) if n else None


def _overlap(x, y):
    """Label Dice without building a full grid per parcel."""
    if (x < 0).any() or (y < 0).any() or x.max() > 2**24 or y.max() > 2**24:
        raise ValueError("invalid nonnegative labels")
    n = int(max(x.max(), y.max()))+1
    counts = np.bincount(x, minlength=n) + np.bincount(y, minlength=n)
    same = np.bincount(x[x == y], minlength=n)
    ids = np.flatnonzero(counts > 0)
    ids = ids[ids != 0]
    return {int(i): float(2*same[i] / counts[i]) for i in ids}


def _image(a, b):
    first, second = nib.load(a), nib.load(b)
    x, y = [np.array(img.dataobj, dtype=np.float32) for img in (first, second)]
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("nonfinite image")
    result = dict(shape=list(x.shape), reference_shape=list(y.shape),
                  same_grid=bool(x.shape == y.shape and
                                 np.allclose(first.affine, second.affine, atol=1e-4, rtol=0)))
    if not result["same_grid"]:
        raise ValueError(f"mismatched grid {result}")
    result["different"] = _different(x, y)
    if a.name.startswith("warp."):
        if x.shape[-1] != 3:
            raise ValueError("expected three components")
        error = np.linalg.norm(x-y, axis=-1)
        result["displacement_error_mm"] = _summary(error)
        if ".inv." in a.name:
            brain = nib.load(b.parents[2] / "synthstrip.mgz")
            mask = np.asarray(brain.dataobj) > 0
            if mask.shape != error.shape[:3] or not np.allclose(
                    first.affine, brain.affine, atol=1e-4, rtol=0):
                raise ValueError("inverse warp and reference brain grids differ")
            result["brain_displacement_error_mm"] = _summary(error[mask])
        result["intent"] = first.header.get_intent()[0]
        return result
    result["positive_dice"] = _dice(x > 0, y > 0)
    if (y > 0).any():
        result["reference_positive_mae"] = float(np.abs(x-y)[y > 0].mean(dtype=np.float64))
    if a.name.startswith(("filled.", "aparc", "aseg", "synthseg.", "wmparc", "entowm",
                          "vsinus", "mca-dura", "ribbon.")):
        score = _overlap(x.ravel().astype(np.int32), y.ravel().astype(np.int32))
        result.update(labels=len(score), macro_dice=float(np.mean(list(score.values()))) if score else None)
    return result


def _surface(x, y, nearest, is_sphere):
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("nonfinite surface coordinates")
    if is_sphere:
        unit_a = x/np.linalg.norm(x, axis=1)[:, None]
        unit_b = y/np.linalg.norm(y, axis=1)[:, None]
        d = np.clip((unit_a*unit_b[nearest]).sum(1), -1, 1)
        return {"angular_error_deg": _summary(np.degrees(np.arccos(d)))}
    return {"symmetric_nearest_vertex_mm": _summary(
        np.r_[cKDTree(x).query(y)[0], cKDTree(y).query(x)[0]])}


def _text(path):
    lines = path.read_text().splitlines()
    if not any(x.strip() for x in lines):
        raise ValueError("empty table")
    if path.name == "brainvol.stats":
        return {line.split(",")[1].strip(): [float(line.split(",")[-2])]
                for line in lines if line.startswith("# Measure ")}
    if path.name.endswith(".curv.stats"):
        return {"nonempty_lines": [sum(bool(line.strip()) for line in lines)]}
    data = [line for line in lines if line.strip() and not line.startswith("#")]
    if path.suffix == ".dat":
        return {"tiv": [float(data[0])]}
    if path.suffix == ".csv":
        header, values = list(csv.reader(data))
        return dict(zip(header[1:], ([float(v)] for v in values[1:])))
    table = {}
    for line in data:
        fields = line.split()
        if len(fields) < 5:
            raise ValueError("short stats row")
        if fields[0].isdigit():
            table[fields[4]] = [float(fields[3])]
        else:
            table[fields[0]] = [float(fields[k]) for k in (1, 2, 3, 4)]
    return table


def _compare_text(a, b):
    left, right = _text(a), _text(b)
    common = sorted(set(left) & set(right))
    if not common:
        raise ValueError("no text rows matched")
    delta = np.array([left[k] for k in common])-np.array([right[k] for k in common])
    if not np.isfinite(delta).all():
        raise ValueError("nonfinite table")
    return {"rows":len(left), "matched":len(common), "reference":len(right),
            "extra":sorted(set(left)-set(right)), "absent":sorted(set(right)-set(left)),
            "column_mae":np.abs(delta).mean(0).tolist()}


def audit(candidate, reference):
    results, errors = {}, {}
    idx = {}
    for h in ("lh", "rh"):
        xyz = [fs.read_geometry(r/"surf"/f"{h}.white")[0] for r in (candidate, reference)]
        idx[h] = cKDTree(xyz[1]).query(xyz[0])[1]
    for name in paths():
        a, b = candidate/name, reference/name
        try:
            if not a.stat().st_size or not b.stat().st_size:
                raise ValueError("empty file")
            h, _, key = a.name.partition(".")
            if name.startswith("mri/"):
                out = _image(a, b)
            elif name.startswith("stats/"):
                out = _compare_text(a, b)
            elif name.startswith("label/"):
                colors = [fs.read_annot(p, orig_ids=True) for p in (a, b)]
                x, y = (c[0].astype(np.int32) for c in colors)
                # Remap sparse color IDs to a common compact table, omit unknown.
                palette = np.unique(np.r_[0, x, y])
                x, y = np.searchsorted(palette, x), np.searchsorted(palette, y[idx[h]])
                score = _overlap(x, y)
                values = [v for i, v in score.items() if palette[i] != 1639705]
                out = {"parcels":len(values), "projected_macro_dice":float(np.mean(values))}
            elif key in SURFACES:
                x, y = [fs.read_geometry(p)[0] for p in (a,b)]
                out = _surface(x, y, idx[h], key.startswith("sphere"))
            else:
                x, y = [np.asarray(nib.load(p).dataobj).flatten() if p.suffix==".mgh"
                        else fs.read_morph_data(p) for p in (a,b)]
                if len(x) != len(idx[h]) or not np.isfinite(x).all() or not np.isfinite(y).all():
                    raise ValueError("invalid morphometry")
                out = {"mapped_vertex_mae":float(np.abs(x-y[idx[h]]).mean(dtype=np.float64))}
            results[name] = out
        except Exception as exc:
            errors[name] = str(exc).replace(str(candidate), "candidate").replace(str(reference), "reference")
    return dict(checked=len(results), expected=len(paths()), errors=errors, results=results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("reference", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    report = audit(args.candidate, args.reference)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")
    print(report["checked"], report["errors"])
    raise SystemExit(2 if report["errors"] else 0)
