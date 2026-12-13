"""Audit same-GPU standalone MMORF receipts and export portable results."""

import argparse
import csv
import json
from pathlib import Path
from statistics import mean, median

from validation.standard import mmorf_gpu
from validation.standard.anatomy import digest
from validation.standard.independent.mm import read, review
from validation.standard.run import write


def receipt_counts(reference, candidate, cases):
    return {
        "expected": len(cases),
        "mmorf_cuda": sum((reference / key / "native.json").is_file() for key in cases),
        "fnit": sum((candidate / key / "timing.json").is_file() for key in cases),
        "paired": sum((candidate / key / "paired.json").is_file() for key in cases),
    }


def sampled_observation(reference, record, monitor):
    """Cross-check pre-existing per-process samples without modifying a receipt.

    A separately monitored run must preserve the original command log and
    filesystem timestamps. Exclude both endpoints to avoid PID changes between
    adjacent commands when the filesystem only records whole seconds.
    """
    if ("reference_observation" in record or monitor["host"] != record["host"]
            or monitor["gpu_uuid"] != record["reference_gpu_uuid"]
            or monitor["executable"] != record["executable"]
            or monitor["binary"] != record["command"][0]):
        raise ValueError("Unexpected or mismatched MMORF device log")
    end = (reference / "reference.log").stat().st_mtime
    start = (reference / "native.json").stat().st_mtime - record["seconds"]
    selected = [(pid, mib) for stamp, pid, mib in monitor["samples"]
                if start + 1 < stamp < end - 1 and mib > 0]
    pids = {pid for pid, _ in selected}
    if len(pids) != 1:
        raise ValueError("No unique MMORF process in the measured interval")
    return dict(gpu_uuid=monitor["gpu_uuid"], pid=pids.pop(), gpu_samples=len(selected),
                sampled_process_gpu_memory_peak_mib=max(mib for _, mib in selected))


def verified_row(source, reference, candidate, regression, monitor=None):
    stored = read(candidate / "paired.json")
    gpu = read(reference / "native.json")
    observed = (sampled_observation(reference, gpu, monitor)
                if monitor is not None else gpu.get("reference_observation"))
    pair = review(source, candidate, reference, regression=regression, observation=observed)
    if stored != pair:
        raise ValueError(f"Changed pair for case {source.name}")
    fnit = read(candidate / "timing.json")
    qc = read(candidate / "fnit/mmorf_report.json")
    if (len(qc["levels"]) != 5 or any(x["optimizer"] != "scg" for x in qc["levels"])
            or not 0 < qc["elapsed_seconds"] <= fnit["seconds"]):
        raise ValueError("Invalid solver receipt")
    metrics = pair["metrics"]
    return dict(
        study="ds000114" if regression else "ds003138", case=source.name,
        split="regression" if regression else ("development" if source.name in ("1", "2") else "holdout"),
        device=pair["gpu"], reference=pair["reference_version"],
        reference_s=pair["reference_s"], fnit_s=pair["fnit_s"], ratio=pair["ratio"],
        reference_gpu_samples=observed["gpu_samples"],
        reference_sampled_peak_mib=observed["sampled_process_gpu_memory_peak_mib"],
        solver_s=qc["elapsed_seconds"], peak_allocated=fnit["allocated"], peak_reserved=fnit["reserved"],
        foreground_n=metrics["jacobian_foreground"]["n"],
        foreground_mm=metrics["warp_foreground"]["mean_mm"],
        foreground_p99_mm=metrics["warp_foreground"]["p99_mm"],
        jac_mae=metrics["jacobian_foreground"]["mae"], jac_r=metrics["jacobian_foreground"]["r"],
        full_mm=metrics["warp_full"]["mean_mm"], full_jac_mae=metrics["jacobian_full"]["mae"],
        nonpositive=metrics["nonpositive"][0], reference_nonpositive=metrics["nonpositive"][1],
        backtracks=fnit["backtracks"], binary_sha256=pair["executable"], core_sha256=pair["source"],
        input_digest=pair["inputs"]["dwi"],
        reference_warp=gpu["outputs"]["native_warp.nii"],
        reference_jacobian=gpu["outputs"]["native_jacobian.nii"],
        fnit_warp=fnit["outputs"]["mmorf_warp.nii.gz"],
        fnit_jacobian=fnit["outputs"]["mmorf_jacobian.nii.gz"],
    )


def summarize(rows):
    if (not rows or len({r["input_digest"] for r in rows}) != len(rows)
            or len({r["core_sha256"] for r in rows}) != 1
            or {r["binary_sha256"] for r in rows} != {mmorf_gpu.SHA256}
            or len({r["device"] for r in rows}) != 1):
        raise ValueError("Empty, mixed or duplicate MMORF comparison")
    result = {"n": len(rows), "reference": mmorf_gpu.VERSION, "device": rows[0]["device"]}
    for aggregate, fields in (
        (median, ("reference_s", "fnit_s", "ratio", "solver_s")),
        (mean, ("foreground_mm", "foreground_p99_mm", "jac_mae", "jac_r", "full_mm", "full_jac_mae")),
        (max, ("peak_allocated", "peak_reserved", "reference_sampled_peak_mib")),
        (sum, ("nonpositive", "reference_nonpositive", "backtracks")),
    ):
        for field in fields:
            result[field] = aggregate(row[field] for row in rows)
    result["faster"] = sum(r["ratio"] > 1 for r in rows)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("inputs", "reference", "candidate"):
        parser.add_argument("--" + option, type=Path, required=True)
    parser.add_argument("--regression", action="store_true", help="Use ds000114 cases 01 to 10")
    parser.add_argument("--cases", nargs="+", help="Select one or more case identifiers")
    parser.add_argument("--samples", type=Path,
                        help="Independent time-stamped MMORF GPU process log for a pre-monitored run")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--progress", action="store_true", help="Count receipts only")
    mode.add_argument("--out", type=Path, help="New directory for audited results")
    args = parser.parse_args()
    cohort = [f"{i:02d}" for i in range(1, 11)] if args.regression else list("1234")
    cases = args.cases or cohort
    if len(cases) != len(set(cases)) or not set(cases) <= set(cohort):
        parser.error("Unexpected or repeated case identifier")
    counts = receipt_counts(args.reference, args.candidate, cases)
    print(json.dumps(counts))
    if args.progress:
        return
    if not all(n == len(cases) for n in counts.values()):
        raise ValueError("Incomplete GPU benchmark")
    monitor = read(args.samples) if args.samples else None
    rows = [verified_row(args.inputs.resolve() / key, args.reference.resolve() / key,
                         args.candidate.resolve() / key, args.regression, monitor) for key in cases]
    summary = {"overall": summarize(rows)}
    for split in ("development", "holdout"):
        group = [r for r in rows if r["split"] == split]
        if group:
            summary[split] = summarize(group)
    args.out.mkdir(parents=True, exist_ok=False)
    table = args.out / "cases.csv"
    with table.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    summary["table_sha256"] = digest(table)
    write(args.out / "summary.json", summary)
    print(json.dumps(summary, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
