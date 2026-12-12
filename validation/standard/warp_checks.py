"""Read-only FNIRT and invwarp diagnostics for one standard run or batch1..batch5."""
import argparse
import hashlib
import json
from pathlib import Path
from statistics import median

import nibabel as nib
import numpy as np


def _pair(folder, metric):
    images = []
    for role in ("candidate", "reference"):
        path = folder / metric[role + "_file"]
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(2**20), b""):
                digest.update(chunk)
        if digest.hexdigest() != metric[role + "_sha256"]:
            raise ValueError(f"Output changed: {path}")
        images.append(nib.load(path))
    a, b = images
    if a.shape != b.shape or not np.allclose(a.affine, b.affine, atol=1e-3, rtol=0):
        raise ValueError(f"Geometry mismatch: {folder}")
    values = [np.asarray(img.dataobj, dtype=np.float64) for img in images]
    if not all(np.isfinite(v).all() for v in values):
        raise ValueError(f"Nonfinite values: {folder}")
    return b, *values


def jacobian(folder, record):
    _, a, b = _pair(folder, record["metrics"]["jacobian"])
    result = dict(n=a.size, both_nonpositive=int(((a <= 0) & (b <= 0)).sum()))
    for key, v in (("fnit", a), ("fsl", b)):
        result[key] = dict(nonpositive=int((v <= 0).sum()),
                           outside_range=int(((v < 0.01) | (v > 100)).sum()),
                           minimum=float(v.min()), maximum=float(v.max()))
    return result


def _scaled(img):
    # FSL scaled-mm coordinates, including the x flip for neurological storage.
    sizes = np.asarray(img.header.get_zooms()[:3], dtype=np.float64)
    m = np.diag([*sizes, 1.])
    if np.linalg.det(img.affine[:3, :3]) > 0:
        m[0, 0], m[0, 3] = -sizes[0], (img.shape[0]-1) * sizes[0]
    return m


def _grid(matrix, shape):
    axes = np.ogrid[tuple(slice(0, n) for n in shape)]
    return np.stack([sum(row[i]*axes[i] for i in range(3)) + row[3]
                     for row in matrix[:3]], axis=-1)


def inverse(folder, record):
    b0, a, b = _pair(folder, record["metrics"]["displacement_mm"])
    bold = nib.load(folder / "b0_to_bold.nii")
    sb, sd = _scaled(bold), _scaled(b0)
    # This standard task deliberately uses the header-derived affine pull field.
    # Refuse to apply that analytic inverse to other, e.g. nonlinear, warps.
    dwi_to_bold = np.linalg.solve(bold.affine, b0.affine)
    forward = _grid(sd @ np.linalg.inv(dwi_to_bold) - sb, bold.shape[:3])
    if not np.allclose(np.asarray(bold.dataobj), forward, rtol=0, atol=1e-3):
        raise ValueError(f"Not a header-based warp: {folder}")
    query = _grid(dwi_to_bold, b0.shape[:3])
    high = np.array(bold.shape[:3]) - 1
    inside = ((query >= 0) & (query <= high)).all(axis=-1)
    core = ((query >= 1) & (query <= high-1)).all(axis=-1)
    del query
    exact = _grid(sb @ dwi_to_bold - sd, b0.shape[:3])
    distance = np.linalg.norm(a-b, axis=-1)
    fnit = np.linalg.norm(a-exact, axis=-1)
    fsl = np.linalg.norm(b-exact, axis=-1)
    result = {}
    for region, mask in (("inside", inside), ("core", core),
                         ("rim", inside & ~core), ("outside", ~inside)):
        count = int(mask.sum())
        info = result[region] = {"n": count}
        if count:
            values = distance[mask]
            info.update(mean_mm=float(values.mean()), p99_mm=float(np.percentile(values, 99)),
                        fnit_vs_affine_mm=float(fnit[mask].mean()),
                        fsl_vs_affine_mm=float(fsl[mask].mean()))
    return result


def summarize(rows):
    summary = {}
    jac = [r["jacobian"] for r in rows if "jacobian" in r]
    if jac:
        info = summary["jacobian"] = dict(
            pairs=len(jac), n=sum(x["n"] for x in jac),
            both_nonpositive=sum(x["both_nonpositive"] for x in jac))
        for key in ("fnit", "fsl"):
            info[key] = dict(nonpositive=sum(x[key]["nonpositive"] for x in jac),
                             affected_pairs=sum(x[key]["nonpositive"] > 0 for x in jac),
                             outside_range=sum(x[key]["outside_range"] for x in jac))
    inv = [r["inverse"] for r in rows if "inverse" in r]
    if inv:
        info = summary["inverse"] = {"pairs": len(inv)}
        for region in ("inside", "core", "rim", "outside"):
            group = [r[region] for r in inv if r[region]["n"]]
            n = sum(x["n"] for x in group)
            item = info[region] = {"n": n}
            if n:
                item["median_subject_mean_mm"] = median(x["mean_mm"] for x in group)
                for key in ("mean_mm", "fnit_vs_affine_mm", "fsl_vs_affine_mm"):
                    item[key] = sum(x[key]*x["n"] for x in group) / n
        inside, outside = info["inside"], info["outside"]
        info["overlap_fraction"] = inside["n"] / (inside["n"] + outside["n"])
        error = [x.get("mean_mm", 0)*x["n"] for x in (inside, outside)]
        info["outside_error_fraction"] = error[1] / sum(error) if sum(error) else None
    return summary


def collect(root):
    children = [root / f"batch{i}" for i in range(1, 6)]
    runs = [path for path in children if path.is_dir()] or [root]
    rows, skipped, seen = [], [], set()
    for run in runs:
        for task, fn in (("FNIT_fnirt", jacobian), ("FNIT_invwarp", inverse)):
            for path in sorted(run.glob(f"sub-*/{task}/*/record.json")):
                rec = json.loads(path.read_text())
                entry = dict(subject=rec["subject"], function=task, repeat=rec["repeat"])
                index = (entry["subject"], task, entry["repeat"])
                if index in seen or rec["function"] != task or rec["subject"] != path.parents[2].name:
                    raise ValueError(f"Duplicate or mismatched record: {path}")
                seen.add(index)
                if rec["status"] != "paired":
                    skipped.append({**entry, "status": rec["status"]})
                    continue
                rows.append({**entry, fn.__name__: fn(path.parent, rec)})
    if not rows:
        raise ValueError(f"No paired FNIRT or invwarp records under {root}")
    return dict(summary=summarize(rows), rows=rows, skipped=skipped)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    report = collect(args.root)
    if args.out:
        args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps(report["summary"], indent=2, allow_nan=False))
