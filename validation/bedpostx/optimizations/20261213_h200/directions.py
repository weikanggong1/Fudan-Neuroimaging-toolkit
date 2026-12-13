"""Offline axis errors and fractions on the paired, unfiltered central cubes."""
import argparse
import json
from pathlib import Path

import nibabel as nib
import numpy as np

from reference import SEEDS, digest


def angles(left, right):
    products = np.abs((left * right).sum(axis=1))
    scale = np.linalg.norm(left, axis=1) * np.linalg.norm(right, axis=1)
    if not np.all(scale > 0):
        raise ValueError("Cannot compare a degenerate axis")
    return np.rad2deg(np.arccos(np.clip(products / scale, 0., 1.)))


def one(case, candidate, references, fibre):
    scores = {}
    for role, directory in zip(("fnit", "fsl1", "fsl2"), (candidate, *references)):
        suffix = ".nii.gz" if role == "fnit" else ".nii"
        f = directory/f"mean_f{fibre}samples{suffix}"
        d = directory/f"dyads{fibre}{suffix}"
        expected = case["output_sha256"][f.name] if role == "fnit" else (
            case["reference"][int(role[-1])-1]["maps"][f"f{fibre}"])
        if digest(f) != expected or (role == "fnit" and digest(d) != case["output_sha256"][d.name]):
            raise ValueError("Changed posterior")
        if role != "fnit":
            scores[role+"_dyads_sha256"] = digest(d)
        images = [nib.load(p) for p in (f, d)]
        if role == "fnit":
            affine = images[0].affine
        if any(not np.allclose(img.affine, affine, rtol=0, atol=1e-3) for img in images):
            raise ValueError("Geometry mismatch")
        x, y = [img.get_fdata() for img in images]
        if x.shape != (8, 8, 8) or y.shape != (8, 8, 8, 3) or not all(np.isfinite(z).all() for z in (x, y)):
            raise ValueError("Unexpected image")
        scores[role] = (x.reshape(-1), y.reshape(-1, 3))
    return scores


def aggregate(rows):
    result = {}
    pooled = {}
    for key in ("fnit", "fsl1", "fsl2"):
        fraction, vectors = [np.concatenate([row[key][i] for row in rows]) for i in (0, 1)]
        result[key] = dict(voxels=len(fraction), median_fraction=float(np.median(fraction)),
                           mean_fraction=float(fraction.mean()), fraction_ge_01=int((fraction >= .1).sum()))
        pooled[key] = fraction, vectors
    for key, other in (("fnit_vs_fsl", "fnit"), ("fsl_repeat", "fsl2")):
        left, a = pooled[other]
        right, b = pooled["fsl1"]
        support = (left >= .1) & (right >= .1)
        error = angles(a, b)
        result[key] = dict(median_deg=float(np.median(error)), supported=int(support.sum()),
                           supported_median_deg=float(np.median(error[support])) if support.any() else None)
    result["native_dyads_sha256"] = [[row[v+"_dyads_sha256"] for v in ("fsl1", "fsl2")] for row in rows]
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--reference", type=Path, required=True)
    p.add_argument("--reports", type=Path, required=True)
    p.add_argument("--multishell", type=Path, required=True)
    a = p.parse_args()
    data = {}
    for protocol in ("short", "long", "multishell"):
        report = json.loads((a.reports/(protocol+".json")).read_text())
        if protocol == "multishell":
            case_paths = [(report, a.multishell/"candidate", [a.multishell/str(seed) for seed in SEEDS])]
        else:
            case_paths = []
            for item in report["cases"]:
                loc = Path(protocol)/f"{item['case']:02d}"
                case_paths.append((item, a.out/loc/"candidate", [a.reference/loc/str(seed) for seed in SEEDS]))
        data[protocol] = {f"f{k}": aggregate([one(*row, k) for row in case_paths])
                          for k in range(1, 4 if protocol == "multishell" else 3)}
    with (a.reports/"directions.json").open("x") as f:
        f.write(json.dumps(data, indent=2, allow_nan=False)+"\n")
