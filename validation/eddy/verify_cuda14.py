"""Pair the published 14 H200 EDDY runs with new, direct EDDY-CUDA measurements."""
from __future__ import annotations

import argparse
from pathlib import Path
import statistics
import time

from validation.eddy.gpu_reference import CUDA_PACKAGE, CUDA_PACKAGE_SHA256, CUDA_SHA256
from validation.eddy.independent_1213.prepare import NAMES, read, require
from validation.eddy.independent_1213.score import (
    NATIVE_FILES, additional_metrics, candidate_receipt, independent, score,
)
from validation.standard.anatomy import digest
from validation.standard.dwi10.verify import score_eddy
from validation.standard.metrics import compare
from validation.standard.run import write

ROOT = Path(__file__).resolve().parents[2]
BINDING = ROOT / "docs/eddy/one_20261213/paired.json"
SOURCE = ROOT / "src/fnit/eddy"
FROZEN = "e075701189046af962020b23c66ecce935bca55164a01ef2474c8c3955d93b58"


def candidate(args, row):
    rel = Path(row["group"]) / str(row["case"])
    data = (args.data / rel).resolve(strict=True)
    fit = (args.candidate / rel).resolve(strict=True)
    trial = fit / "1"
    require(digest(fit / "metadata.json") == row["metadata"]
            and digest(trial / "timing.json") == row["timing"], "Changed published timer or metadata")
    meta, timing, image = candidate_receipt(fit, {"sha256": row["inputs"]}, SOURCE)
    require(timing["seconds"] == row["fnit_s"] and timing["stages_s"] == row["stage_s"]
            and timing["allocated"] == row["allocated"] and timing["reserved"] == row["reserved"]
            and {k: v for k, v in timing["outputs"].items() if k != "fnit.eddy_qc.json"} == row["outputs"]
            and meta["inputs"] == {name: digest(data / name) for name in NAMES},
            "Published FNIT receipt or inputs differ")
    return data, fit, image


def evaluate(args, row, ref):
    group, number = row["group"], row["case"]
    data, fit, image = candidate(args, row)
    trial = fit / "1"
    if group == "new":
        paired = score(data, ref, fit, SOURCE)
        require(paired["case"] == number, "Wrong independent subject")
        default, full = paired["default"], paired["image_full"]
        angles, slices = paired["bvec_angle_deg"], paired["outlier_slices"]
    else:
        independent([(data, NAMES), (trial, ["timing.json", *row["outputs"]]),
                     (ref, ["started.json", "reference.json", "native.eddy_command_txt", *NATIVE_FILES])])
        meta = read(data / "provenance.json")
        paired = score_eddy(argparse.Namespace(previous=None), number, data, fit, ref, meta)
        default = paired["metrics"]
        full = compare(trial / image, ref / "native.nii", "image")
        slices, angles = additional_metrics(data, trial, ref)
    native = read(ref / "reference.json")
    require(native["inputs"] == read(ref / "started.json")["inputs"] == row["inputs"],
            "Reference input receipts differ")
    require(set(native["outputs"]) == set(NATIVE_FILES)
            and all(slices["all"][k] == v for k, v in default["outliers"].items()),
            "Reference inventory or outlier counts changed")
    keep = ("group", "case", "inputs", "fnit_s", "allocated", "reserved", "outputs",
            "metadata", "timing", "stage_s")
    return dict(**{k: row[k] for k in keep}, reference_s=native["seconds"],
                ratio=native["seconds"] / row["fnit_s"], default=default, full=full,
                bvec_angles=angles, outliers=slices, reference_outputs=native["outputs"],
                reference_receipt=digest(ref / "reference.json"),
                gpu_samples=native["gpu"]["samples"], gpu_peak_mib=native["gpu"]["peak_mib"])


def summary(rows):
    results = {}
    for group in ("new", "old", "all"):
        chosen = [r for r in rows if group in ("all", r["group"])]
        if not chosen:
            continue
        counts = {k: sum(r["outliers"]["all"][k] for r in chosen) for k in ("tp", "fp", "fn")}
        tp, fp, fn = counts.values()
        clocks = {k: statistics.median(r[k] for r in chosen) for k in ("fnit_s", "reference_s", "ratio")}
        images = {k: statistics.mean(r["default"]["image"][k] for r in chosen) for k in ("r", "mae", "rmse")}
        stages = {k: statistics.median(r["stage_s"][k] for r in chosen) for k in chosen[0]["stage_s"]}
        results[group] = dict(count=len(chosen), **clocks, **images, **counts, stage_s=stages,
                              peak_bytes=max(r["allocated"] for r in chosen),
                              reference_sampled_peak_mib=max(r["gpu_peak_mib"] for r in chosen),
                              full_mae=statistics.mean(r["full"]["mae"] for r in chosen),
                              full_r=statistics.mean(r["full"]["r"] for r in chosen),
                              dice=2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else None,
                              recall=tp/(tp+fn) if tp+fn else None)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "candidate", "reference", "out"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--watch", type=int, default=0, help="Poll incomplete references every N seconds")
    args = parser.parse_args()
    if args.watch < 0:
        parser.error("Polling interval cannot be negative")
    require(digest(BINDING) == FROZEN, "Unexpected published FNIT measurements")
    binding = read(BINDING)
    rows = binding["cases"]
    require(len(rows) == len({r["inputs"]["dwi.nii"] for r in rows}) == 14
            and {(r["group"], r["case"]) for r in rows}
            == {(g, i) for g, n in [("old", 10), ("new", 4)] for i in range(1, n + 1)},
            "Incomplete or duplicated FNIT cohort")
    args.out.mkdir(exist_ok=False, parents=True)
    for row in rows:
        candidate(args, row)
        print("candidate", row["group"], row["case"], "verified", flush=True)
    report = dict(reference="eddy_cuda", package=CUDA_PACKAGE, package_sha256=CUDA_PACKAGE_SHA256,
                  executable=CUDA_SHA256, candidate="FNIT H200", binding=FROZEN, timer=binding["timer"],
                  source=binding["source"], verified=0, expected=14, complete=False, cases=[], summary={})
    write(args.out / "verified.json", report)
    seen = set()
    while True:
        for row in rows:
            key = row["group"], row["case"]
            ref = (args.reference / key[0] / str(key[1])).resolve()
            if key in seen or not (ref / "reference.json").is_file():
                continue
            pair = evaluate(args, row, ref)
            report["cases"].append(pair)
            report["cases"].sort(key=lambda r: (r["group"], r["case"]))
            seen.add(key)
            report.update(verified=len(seen), complete=len(seen) == 14, summary=summary(report["cases"]))
            write(args.out / "verified.json", report)
            print("paired", *key, pair["reference_s"], pair["fnit_s"], pair["ratio"],
                  pair["default"]["image"]["mae"], flush=True)
        if len(seen) == 14:
            break
        if not args.watch:
            raise SystemExit("Incomplete EDDY-CUDA set, see verified.json")
        time.sleep(args.watch)


if __name__ == "__main__":
    main()
