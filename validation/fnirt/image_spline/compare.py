"""Score same-grid FNIRT image, displacement and Jacobian results within a fixed mask."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import nibabel as nib
import numpy as np


def read(path, reference, vector=False):
    image = nib.load(path)
    expected = reference.shape + ((3,) if vector else ())
    if image.shape != expected or not np.allclose(image.affine, reference.affine, rtol=0, atol=1e-4):
        raise ValueError(f"Expected mask grid and shape {expected} for {path}")
    return np.asarray(image.dataobj, dtype=np.float32)


def compute(mask_path, manifest, output_directory):
    mask_image = nib.load(mask_path)
    if mask_image.ndim != 3:
        raise ValueError("Use a three-dimensional binary mask")
    mask = np.asarray(mask_image.dataobj) > 0.5
    if not mask.any():
        raise ValueError("The mask is empty")
    rows = []
    with manifest.open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream, delimiter="\t"):
            per_method = {name: {} for name in ("linear", "spline")}
            for field in ("image", "jacobian", "warp"):
                vector = field == "warp"
                fixed = read(manifest.parent / row["reference_" + field], mask_image, vector)[mask]
                if not np.isfinite(fixed).all():
                    raise ValueError("Nonfinite reference value within mask")
                for method, values in per_method.items():
                    test = read(manifest.parent / row[method + "_" + field], mask_image, vector)[mask]
                    if not np.isfinite(test).all():
                        raise ValueError("Nonfinite candidate value within mask")
                    diff = test.astype(np.float64) - fixed
                    if vector:
                        length = np.linalg.norm(diff, axis=1)
                        values["epe_mean_mm"] = float(length.mean())
                        values["epe_p95_mm"] = float(np.percentile(length, 95))
                    else:
                        values[field + "_r"] = float(np.corrcoef(test, fixed)[0, 1])
                        values[field + "_mae"] = float(abs(diff).mean())
                        values[field + "_rmse"] = float(np.sqrt((diff ** 2).mean()))
            rows.append(per_method)
    if not rows:
        raise ValueError("The input manifest needs at least one paired record")
    report = {"n": len(rows), "mask_voxels": int(mask.sum())}
    for key in rows[0]["linear"]:
        values = np.asarray([[r["linear"][key], r["spline"][key]] for r in rows])
        if not np.isfinite(values).all():
            raise ValueError("Undefined statistics, check image intensity variation")
        delta = (values[:, 1] - values[:, 0]) * (1 if key.endswith("_r") else -1)
        report[key] = {"linear": float(values[:, 0].mean()), "spline": float(values[:, 1].mean()),
                       "better": int(sum(delta > 0)), "worse": int(sum(delta < 0)),
                       "tie": int(sum(delta == 0))}
    output_directory.mkdir(parents=True, exist_ok=True)
    (output_directory / "summary.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--mask", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    print(compute(args.mask, args.manifest, args.out))
