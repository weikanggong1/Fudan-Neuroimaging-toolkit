"""Audit native-order vertices, triangles and signed sphere orientations."""

import argparse
import json
from pathlib import Path

import nibabel as nib
import numpy as np
from validation.standard.anatomy import digest
from validation.standard.run import write
from validation.standard.expanded import surface_native as native
from validation.standard.expanded.surface_pair import check_protocol


def sphere(path):
    g = nib.load(path)
    (xyz,) = g.get_arrays_from_intent("NIFTI_INTENT_POINTSET")
    (tri,) = g.get_arrays_from_intent("NIFTI_INTENT_TRIANGLE")
    v = xyz.data.astype(np.float64)
    f = tri.data
    if (
        not np.isfinite(v).all()
        or v.shape[1] != 3
        or f.shape[1] != 3
        or f.min() < 0
        or f.max() >= len(v)
        or np.min(np.linalg.norm(v, axis=1)) < 1
    ):
        raise ValueError("Invalid sphere")
    a, b, c = v[f].transpose(1, 0, 2)
    signs = np.sign(np.einsum("ij,ij->i", a, np.cross(b - a, c - a)))
    return v, f, signs


def verify_schedule(d, gpu, reference):
    for run in (gpu, reference):
        if (run.get("threads"), run.get("threads_per_hemisphere"), run.get("schedule")) != (
            2, 1, native.CONFIG
        ):
            raise ValueError("Expected one registration thread per hemisphere")
    if (reference["binary"] != native.TOOLS["msm"] or
            reference["libraries"] != native.MSM_LIBRARIES or
            reference["effective_config"] != native.SINGLE_THREAD_CONFIG or
            digest(d / "native" / "sulc.cnf") != native.SINGLE_THREAD_CONFIG):
        raise ValueError("Unexpected newMSM build or thread configuration")
    for h in "LR":
        log = d / "native" / (h + ".log")
        if digest(log) != reference["logs"][h]:
            raise ValueError("Changed newMSM registration log")
        native.verify_msm_log(log)
    report = d / "gpu" / "spheres" / "registration_report.json"
    if digest(report) != gpu["registration_report"]:
        raise ValueError("Changed candidate registration report")
    check_protocol(json.loads(report.read_text()))


def compare(d):
    prepared = json.loads((d / "prepared.json").read_text())
    a, b = [json.loads((d / k / "record.json").read_text()) for k in ("gpu", "native")]
    if not a["host"] == b["host"] or not a["subject"] == b["subject"] == d.name:
        raise ValueError("Unmatched pair")
    if not a["inputs"] == b["inputs"] == digest(d / "prepared.json"):
        raise ValueError("Input changed")
    verify_schedule(d, a, b)
    result = dict(
        subject=d.name,
        threads_per_hemisphere=1,
        fnit_s=a["seconds"],
        reference_s=b["seconds"],
        ratio=b["seconds"] / a["seconds"],
        allocated=a["allocated"],
    )
    distances = []
    for h in "LR":
        for run in (a, b):
            if run["sha"][h] != digest(run["paths"][h]):
                raise ValueError("Changed sphere")
        path = prepared["paths"][h]["native_sphere"]
        if digest(path) != prepared["sha"][h]["native_sphere"]:
            raise ValueError("Changed native sphere")
        x, tx, sx = sphere(a["paths"][h])
        y, ty, sy = sphere(b["paths"][h])
        z, tz, sz = sphere(path)
        if (
            not np.array_equal(tx, ty)
            or not np.array_equal(tx, tz)
            or not x.shape == y.shape == z.shape
        ):
            raise ValueError("Native topology differs")
        dist = np.linalg.norm(x - y, axis=1)
        distances.append(dist)
        orientation = np.sign(np.median(sz))
        result[h] = dict(
            vertices=len(x),
            native_folds=int((sz != orientation).sum()),
            fnit_folds=int((sx != orientation).sum()),
            cpu_folds=int((sy != orientation).sum()),
            mean_mm=float(dist.mean()),
            max_mm=float(dist.max()),
            unequal=int((dist != 0).sum()),
        )
    total = np.concatenate(distances)
    result.update(
        mean_mm=float(total.mean()),
        max_mm=float(total.max()),
        p99_mm=float(np.quantile(total, 0.99)),
    )
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    a = p.parse_args()
    for d in sorted(a.root.glob("sub-*")):
        if (
            all((d / k / "record.json").is_file() for k in ["native", "gpu"])
            and not (d / "paired.json").exists()
        ):
            row = compare(d)
            write(d / "paired.json", row)
            print(d.name, row["mean_mm"], row["ratio"], flush=True)
