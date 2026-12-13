"""Audit subject bindings, summarize EDDY results and preserve per-shell errors."""

import argparse
import csv
import json
import statistics
from pathlib import Path

from validation.eddy.independent_1213.score import score as pair_score
from validation.standard.anatomy import digest


def read(path):
    return json.loads(path.read_text())


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def export(path, rows):
    with path.open("x", encoding="utf-8", newline="") as target:
        writer = csv.DictWriter(target, list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def summarize(runs, root, cases):
    out, stages, by_shell = [], [], []
    mode = "within_shell_after_registration"
    protocol = None
    for i in cases:
        folder = runs / "eddy" / str(i)
        record = read(folder / "paired.json")
        reference = runs / "eddy_cuda" / str(i)
        source = Path(__file__).resolve().parents[3] / "src/fnit/eddy"
        require(record == pair_score(runs / "input" / str(i), reference, folder, source),
                "Changed reference, candidate or pairing record")
        meta = record["meta"]
        stat = record["outlier_slices"]["all"]
        bind = record["hashes"]
        result = record["outputs"]
        require(
            record["status"] == "paired"
            and record["case"] == i
            and record["source_checked"],
            "Invalid pair",
        )
        require(meta.get("outlier_check") == mode, "Wrong EDDY mode")
        require(
            digest(folder / "metadata.json") == bind["metadata"]
            and digest(folder / "1/timing.json") == bind["timing"],
            "Receipt mismatch",
        )
        timing = read(folder / "1/timing.json")
        require(
            read(folder / "metadata.json") == meta
            and timing["outputs"] == result
            and timing["seconds"] == record["fnit_s"],
            "Timing changed",
        )
        require(
            all(digest(folder / "1" / k) == v for k, v in result.items()),
            "Changed candidate output",
        )
        settings = [
            meta[k]
            for k in (
                "source",
                "output_fov",
                "iterations",
                "topup",
                "profile",
                "threads",
            )
        ]
        if protocol is None:
            protocol = settings
        require(settings == protocol, "Different source or protocol between cases")
        score = record["default"]
        tr = score["motion"]
        out.append(
            {
                "case": i,
                "split": record["split"],
                "mode": mode,
                "reference": "eddy_cuda",
                "reference_s": record["reference_s"],
                "fnit_s": record["fnit_s"],
                "ratio": record["ratio"],
                "peak_bytes": record["peak_bytes"],
                "reserved": record["reserved_bytes"],
                "n": stat["n"],
                "fnit": stat["fnit"],
                "fsl": stat["fsl"],
                "tp": stat["tp"],
                "fp": stat["fp"],
                "fn": stat["fn"],
                "errors": stat["differing"],
                "dice": stat["positive_dice"],
                "r": score["image"]["r"],
                "mae": score["image"]["mae"],
                "rmse": score["image"]["rmse"],
                "full_mae": record["image_full"]["mae"],
                "full_r": record["image_full"]["r"],
                "translation_mm": tr["translation_mae_mm"],
                "rotation_rad": tr["rotation_mae_rad"],
                "bvec_mae": score["bvecs"]["mae"],
                "bvec_angle_deg": record["bvec_angle_deg"]["dwi"]["mean"],
                "dwi_sha256": meta["inputs"]["dwi.nii"],
                "pipeline_sha256": meta["source"]["fsl2111_strict/pipeline.py"],
                "reference_receipt": bind["reference"],
                "corrected_sha256": result.get("fnit.nii.gz", result.get("fnit.nii")),
                "flags_sha256": result["fnit.eddy_outlier_map"],
                "motion_sha256": result["fnit.eddy_parameters"],
                "bvec_sha256": result["fnit.eddy_rotated_bvecs"],
            }
        )
        if record["stage_s"]:
            stages.append({"case": i, "mode": mode, **record["stage_s"]})
        for name in ["b0", "b1000", "b2000"]:
            by_shell.append(
                {
                    "case": i,
                    "mode": mode,
                    "shell": name,
                    **record["outlier_slices"][name],
                }
            )

    summary = []
    for selection in ("development", "holdout", "all"):
        values = [v for v in out if selection in (v["split"], "all")]
        if not values:
            continue
        counts = {
            k: sum(v[k] for v in values)
            for k in ("n", "fnit", "fsl", "tp", "fp", "fn", "errors")
        }
        den = 2 * counts["tp"] + counts["errors"]
        summary.append(
            {
                "subset": selection,
                "reference": "eddy_cuda",
                "mode": mode,
                "subjects": len(values),
                **{
                    k: statistics.median(v[k] for v in values)
                    for k in ["reference_s", "fnit_s", "ratio"]
                },
                "aggregate_speedup": sum(v["reference_s"] for v in values)
                / sum(v["fnit_s"] for v in values),
                **counts,
                "dice": 2 * counts["tp"] / den if den else None,
                **{
                    k: statistics.mean(v[k] for v in values)
                    for k in [
                        "r",
                        "mae",
                        "rmse",
                        "full_mae",
                        "full_r",
                        "translation_mm",
                        "rotation_rad",
                        "bvec_mae",
                        "bvec_angle_deg",
                    ]
                },
                "peak_bytes": max(v["peak_bytes"] for v in values),
            }
        )
    root.mkdir(parents=True, exist_ok=False)
    export(root / "cases.csv", out)
    export(root / "shells.csv", by_shell)
    export(root / "summary.csv", summary)
    if stages:
        export(root / "stages.csv", stages)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runs", type=Path, required=True)
    p.add_argument(
        "--cases", type=int, choices=range(1, 5), nargs="+", default=[1, 2, 3, 4]
    )
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    if len(set(args.cases)) != len(args.cases):
        p.error("Duplicate case")
    summarize(args.runs, args.out, args.cases)


if __name__ == "__main__":
    main()
