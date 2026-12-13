"""Verify the paired ApplyWarp reports and print per-subject median statistics."""
import json
import sys
from pathlib import Path
from statistics import median


def read(path):
    report = json.loads(Path(path).read_text())
    return {row["subject"]: row for row in report["subjects"]}


def summarize(baseline, current):
    old, new = read(baseline), read(current)
    if old.keys() != new.keys() or not new:
        raise ValueError("Cohorts differ or are empty")
    for key, row in new.items():
        for field in ("reference_sha256", "reference_s", "valid_sha256", "header_sha256"):
            if row[field] != old[key][field]:
                raise ValueError(f"{field} changed for {key}")
        for region in ("full", "brain"):
            if row[region]["n"] != old[key][region]["n"]:
                raise ValueError(f"Voxel count changed for {key}")
    print("subjects", len(new))
    print("FSL reference (s)", median(row["reference_s"] for row in new.values()))
    for label, rows in (("baseline", old.values()), ("current", new.values())):
        print(label)
        for part in ("api_s", "save_s", "total_s"):
            print(part, median(median(t[part] for t in r["repeats"]) for r in rows))
        print("peak_bytes", max(r["peak_bytes"] for r in rows))
        print("FSL / FNIT", median(r["reference_s"] / r["median_s"] for r in rows))
        for region in ("full", "brain"):
            scores = [r[region] for r in rows]
            print(region, "voxels", sum(s["n"] for s in scores))
            for metric in ("mae", "rmse", "p99_abs", "max_abs", "r"):
                values = [s[metric] for s in scores]
                print(metric, median(values), min(values), max(values))
    ratios = [old[k]["median_s"] / new[k]["median_s"] for k in new]
    print("baseline / current", median(ratios), "faster", sum(r > 1 for r in ratios))
    for region in ("full", "brain"):
        drops = [1 - new[k][region]["mae"] / old[k][region]["mae"] for k in new]
        print(region, "relative MAE decrease", median(drops), "improved", sum(d > 0 for d in drops))


if __name__ == "__main__":
    summarize(*sys.argv[1:])
