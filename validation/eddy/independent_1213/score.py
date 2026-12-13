"""Pair one 52-frame development or held-out FNIT EDDY run with the independent CPU result."""

from __future__ import annotations

import argparse
import importlib
import json
import math
import re
from pathlib import Path

import nibabel as nib
import numpy as np
from validation.standard.anatomy import digest
from validation.standard.metrics import compare

if __package__:
    from .audit import reference_receipt
    from .prepare import COHORT, FROZEN, NAMES, protocol, read, require, verify_data
else:
    from audit import reference_receipt
    from prepare import COHORT, FROZEN, NAMES, protocol, read, require, verify_data

old = importlib.import_module("validation.eddy.optimizations.20261213_h200.compare")
DRIVER = Path(old.__file__).with_name("measure.py")
# Pinned parent 68ad3c15. Its timing driver predates the explicit CLI presets.
PARENT_TIMER = "d4b21fb20bf5578aa80aaa8b6a1a0ce8ea21899587e2ce1ab9c2b361cc7109f9"
SHELL_TIMER = "1d5f16a62675ce93491f01735286d0e6373d5dff1bda1015ba35c46372508a77"
CPU_FILES = (
    "native.nii",
    "native.eddy_parameters",
    "native.eddy_rotated_bvecs",
    "native.eddy_outlier_map",
)
TABLES = (
    "parameters",
    "rotated_bvecs",
    "outlier_map",
    "movement_rms",
    "restricted_movement_rms",
    "outlier_n_stdev_map",
    "outlier_n_sqr_stdev_map",
    "outlier_report",
    "qc.json",
)


def independent(groups):
    """Deny aliases, including hard links, before reading metrics."""
    seen = set()
    for directory, names in groups:
        for name in names:
            path = directory / name
            require(
                path.is_file()
                and not path.is_symlink()
                and path.resolve().parent == directory,
                "Output or receipt missing, linked or outside its directory: " + name,
            )
            stat = path.stat()
            identity = stat.st_dev, stat.st_ino
            require(identity not in seen, "Repeated file identity: " + name)
            seen.add(identity)


def identify(data):
    _, frozen = protocol()
    sha = digest(data / "dwi.nii")
    matches = [item for item in frozen["cases"] if item["sha256"]["dwi.nii"] == sha]
    require(len(matches) == 1, "Unknown or ambiguous subject")
    case = matches[0]
    receipt = read(data / "provenance.json")
    require(
        all(receipt[k] == case[k] for k in ("subject", "case", "split", "sha256"))
        and (receipt["dataset"], receipt["version"], receipt["visit"])
        == ("ds003138", "1.0.1", "ses-1"),
        "Subject or split differs from the pre-run freeze",
    )
    if "manifest" in receipt:
        require(
            receipt["manifest"] == digest(COHORT), "Wrong public acquisition manifest"
        )
    else:
        require(
            digest(data / "provenance.json") == case["provenance"],
            "Original receipt changed",
        )
    verify_data(case, data)
    return case


def candidate_receipt(candidate, case, source=None):
    trial = candidate / "1"
    require(
        trial.is_dir() and not trial.is_symlink(), "Expected an independent first trial"
    )
    meta = read(candidate / "metadata.json")
    require(
        meta["inputs"] == {k: case["sha256"][k] for k in NAMES}, "Different FNIT inputs"
    )
    require(
        meta["script"] in (digest(DRIVER), PARENT_TIMER, SHELL_TIMER)
        and meta["iterations"] == 2
        and not meta["topup"]
        and meta["device"] == "NVIDIA H200"
        and meta["threads"] > 0
        and meta["output_fov"] in ("fsl_cuda", "fsl_cpu"),
        "Unexpected measurement driver or protocol",
    )
    code = meta["source"]
    require(
        "fsl2111_strict/pipeline.py" in code
        and all(
            not Path(k).is_absolute()
            and ".." not in Path(k).parts
            and k.endswith(".py")
            and re.fullmatch("[0-9a-f]{64}", v)
            for k, v in code.items()
        ),
        "Invalid implementation manifest",
    )
    if source is not None:
        actual = {str(p.relative_to(source)): digest(p) for p in source.rglob("*.py")}
        require(
            code == actual,
            "Candidate source does not match the measured implementation",
        )
    timing = read(trial / "timing.json")
    image = "fnit.nii" if meta["filetype"] == "NIFTI" else "fnit.nii.gz"
    inventory = {"fnit.eddy_" + key for key in TABLES} | {image}
    require(set(timing["outputs"]) == inventory, "Unexpected candidate inventory")
    independent([(candidate, ["metadata.json"]), (trial, ["timing.json", *inventory])])
    # Legacy measurement() checks all ten file hashes, then omits QC from scientific outputs.
    measured_meta, row = old.measurement(candidate)
    require(
        measured_meta == meta
        and row["seconds"] == timing["seconds"]
        and math.isfinite(row["seconds"])
        and 0 < row["allocated"] <= 20_000_000_000
        and row["reserved"] >= row["allocated"],
        "Invalid candidate timing or memory",
    )
    qc = read(trial / "fnit.eddy_qc.json")
    require(
        qc["output_fov"] == meta["output_fov"]
        and qc["tf32"]
        and str(qc["device"]).startswith("cuda")
        and qc["gp_seed_override"] == 12345
        and [(r["stage"], r["fwhm_mm"]) for r in qc["iterations"]]
        == [("b0", 4.0), ("b0", 0.0), ("dwi", 4.0), ("dwi", 0.0)],
        "Candidate QC differs from protocol",
    )
    for key, default in (("outlier_statistics", "pooled"), ("offset_model", "linear")):
        measured = qc.get(key, default)
        require(
            measured == meta.get(key, default), "QC and requested settings disagree"
        )
    return meta, timing, image


def positive_counts(predicted, truth):
    require(
        predicted.shape == truth.shape
        and predicted.ndim == 2
        and np.isin(predicted, [0, 1]).all()
        and np.isin(truth, [0, 1]).all(),
        "Bad outlier maps",
    )
    pred = predicted.astype(bool)
    ref = truth.astype(bool)
    tp = int(np.count_nonzero(pred & ref))
    fp = int(np.count_nonzero(pred & ~ref))
    fn = int(np.count_nonzero(~pred & ref))
    denom = 2 * tp + fp + fn
    return {
        "n": int(ref.size),
        "frames": int(ref.shape[0]),
        "fnit": tp + fp,
        "fsl": tp + fn,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": int(ref.size) - tp - fp - fn,
        "differing": fp + fn,
        "positive_dice": 2 * tp / denom if denom else None,
    }


def additional_metrics(data, trial, ref):
    b = np.loadtxt(data / "bval").ravel()
    pred, true = [
        np.loadtxt(f, skiprows=1)
        for f in (trial / "fnit.eddy_outlier_map", ref / "native.eddy_outlier_map")
    ]
    require(pred.shape == true.shape == (52, 68), "Expected 52 frames and 68 slices")
    groups = {
        "all": np.ones_like(b, dtype=bool),
        "b0": b == 0,
        "dwi": b > 0,
        "b1000": b == 1000,
        "b2000": b == 2000,
    }
    outliers = {
        name: positive_counts(pred[idx], true[idx]) for name, idx in groups.items()
    }
    angles = {}
    x, y = [
        np.loadtxt(f).T
        for f in (trial / "fnit.eddy_rotated_bvecs", ref / "native.eddy_rotated_bvecs")
    ]
    require(
        x.shape == y.shape == (52, 3)
        and all(
            np.isfinite(a).all()
            and np.allclose(np.linalg.norm(a[b > 0], axis=1), 1.0, atol=1e-3, rtol=0)
            for a in (x, y)
        ),
        "Incorrect rotated gradients",
    )
    for name in ("dwi", "b1000", "b2000"):
        u, v = x[groups[name]], y[groups[name]]
        angle = np.degrees(
            np.arctan2(np.linalg.norm(np.cross(u, v), axis=1), (u * v).sum(axis=1))
        )
        angles[name] = {
            "n": int(angle.size),
            "mean": float(angle.mean()),
            "median": float(np.median(angle)),
            "p95": float(np.percentile(angle, 95)),
            "max": float(angle.max()),
        }
    return outliers, angles


def score(data, ref, candidate, source=None):
    data, ref, candidate = (p.resolve(strict=True) for p in (data, ref, candidate))
    trial = candidate / "1"
    require(
        len({data, ref, candidate, trial.resolve()}) == 4,
        "Self-comparison or reused directory",
    )
    case = identify(data)
    meta, timing, image = candidate_receipt(candidate, case, source)
    independent(
        [
            (data, [*NAMES, "provenance.json"]),
            (candidate, ["metadata.json"]),
            (trial, ["timing.json", *timing["outputs"]]),
            (
                ref,
                [
                    "started.json",
                    "reference.json",
                    "native.eddy_command_txt",
                    *CPU_FILES,
                ],
            ),
        ]
    )
    cpu = reference_receipt(data, ref, case)
    raw = read(ref / "reference.json")
    require(
        (ref / "native.eddy_command_txt").read_text().split() == raw["command"],
        "Recorded native command does not match the original invocation",
    )
    fsl = old.verify_reference(ref, meta)
    require(
        cpu["outputs"] == fsl["outputs"] and cpu["seconds"] == fsl["seconds"],
        "Native EDDY receipts disagree",
    )
    dwi = nib.load(data / "dwi.nii")
    fit = nib.load(trial / image)
    require(
        fit.shape == dwi.shape
        and np.allclose(fit.affine, dwi.affine, rtol=0, atol=1e-3),
        "Candidate geometry does not match input",
    )
    default = old.score(trial, ref, data / "mask.nii")
    full = compare(trial / image, ref / "native.nii", "image")
    require("r" in default["image"] and "r" in full, "Undefined image correlation")
    outliers, angles = additional_metrics(data, trial, ref)
    require(
        all(outliers["all"][k] == v for k, v in default["outliers"].items()),
        "Outlier counts disagree with the original comparison",
    )
    hashes = {
        "manifest": digest(COHORT),
        "frozen": digest(FROZEN),
        "provenance": digest(data / "provenance.json"),
        "metadata": digest(candidate / "metadata.json"),
        "timing": digest(trial / "timing.json"),
        "reference": cpu["receipt"],
        "scorer": digest(__file__),
        "legacy_compare": digest(old.__file__),
    }
    return {
        "schema": "fnit_eddy_independent_52_v1",
        "status": "paired",
        "case": case["case"],
        "split": case["split"],
        "fnit_s": timing["seconds"],
        "reference_s": cpu["seconds"],
        "ratio": cpu["seconds"] / timing["seconds"],
        "native_over_new": cpu["seconds"] / timing["seconds"],
        "peak_bytes": timing["allocated"],
        "reserved_bytes": timing["reserved"],
        "stage_s": timing["stages_s"],
        "meta": meta,
        "source_checked": source is not None,
        "outputs": timing["outputs"],
        "fsl": fsl,
        "hashes": hashes,
        "default": default,
        "image_full": full,
        "outlier_slices": outliers,
        "bvec_angle_deg": angles,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("data", "reference", "candidate", "out"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument(
        "--source", type=Path, help="Optional exact candidate src/fnit/eddy directory"
    )
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    result = score(args.data, args.reference, args.candidate, args.source)
    payload = json.dumps(result, indent=2, allow_nan=False)
    with args.out.open("x") as stream:
        stream.write(payload + "\n")
    print(
        "Verified",
        result["case"],
        result["split"],
        result["ratio"],
        result["default"]["image"]["r"],
        result["image_full"]["r"],
    )


if __name__ == "__main__":
    main()
