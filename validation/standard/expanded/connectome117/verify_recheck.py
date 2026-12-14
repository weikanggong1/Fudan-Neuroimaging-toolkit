"""Validate the post-fix, two-case FOD receipts against the frozen report."""

import json
from pathlib import Path

from verify import check_stats, check_timing, same_summary

folder = Path(__file__).parent
read = lambda name: json.loads((folder / name).read_text(encoding="utf-8"))
original = read("results.json")
new = read("response_fod_recheck.json")
stage = read("response_native.json")
probe = read("threshold_only_fod.json")
if stage["source"]["after"] != new["response_sha256"]:
    raise ValueError("Wrong replacement module")
all_rows = stage["cases"]
if sorted(x["case"] for x in all_rows) != list(range(1, 11)):
    raise ValueError("Missing native cases")
for x in all_rows:
    if len(x["reference"]) != 9:
        raise ValueError("Reference incomplete")
    for version in ("before", "after"):
        d = x[version]
        if (
            sum(abs(n - d["counts"][k]) for k, n in x["reference"].items())
            != d["count_abs_error"]
        ):
            raise ValueError("Counts differ from report")
        if d["seconds"] <= 0 or not 0 < x["peak_reserved_bytes"] <= 20_000_000_000:
            raise ValueError("Time or memory outside the run specification")
for key in ("before", "after"):
    hits = sum(
        sum(x[key]["counts"][k] == n for k, n in x["reference"].items())
        for x in all_rows
    )
    print(f"{key}: {hits}/90 official mask counts")

cases = {row["case"] for row in new["measured"]}
if len(cases) != 2 or len(new["measured"]) != 2 or new["base"] != original["source"]:
    raise ValueError("Expected two cases paired with the frozen output")
for tag in ("cpu", "gpu"):
    control = read("threshold_" + tag + ".json")
    changed = {
        row["case"] for row in control["cases"] if any(row["mask_changes"].values())
    }
    if changed != cases or control["source"]["after"] != probe["response_sha256"]:
        raise ValueError("Unexpected subjects or response.py revision")
native_changed = {
    r["case"]
    for r in all_rows
    if any(n for k, n in r["mask_changes"].items() if k != "safe_sdm")
}
if native_changed != cases:
    raise ValueError("Native and fixed SDM cases differ")
same_summary(new["median_pre"], [row["pre"] for row in new["measured"]])
for row in new["measured"]:
    old = next(r["pre"] for r in original["measured"] if r["case"] == row["case"])
    pre = row["pre"]
    check_timing(pre)
    for k, value in pre["metrics"].items():
        check_stats(value)
        if (
            value["n"] != old["metrics"][k]["n"]
            or value["nan_both"] != old["metrics"][k]["nan_both"]
        ):
            raise ValueError("Different paired samples")
    for k, value in pre["times"].items():
        if value["original_seconds"] != old["times"][k]["original_seconds"]:
            raise ValueError("Different reference clock")
    for k in ("five_dwi.nii", "gmwmi_dwi.nii", "fa.nii"):
        if not row["unchanged"][k]:
            raise ValueError("Anatomy or FA changed")
    seconds = pre["times"]["prefix"]["fnit_seconds"]
    speed = pre["times"]["prefix"]["speedup"]
    last = pre["metrics"]["wm_norm"]["mae"]
    first = old["metrics"]["wm_norm"]["mae"]
    print(
        f"Case {row['case']}: {seconds:.3f} seconds, {speed:.3f}x, normalised FOD MAE {first:.5g} -> {last:.5g}"
    )
