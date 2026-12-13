"""汇总独立的十人逐区结果，保留分母和被试间离散程度。"""

import argparse
import json
from pathlib import Path
from statistics import mean, median, stdev

from .score import COHORT, digest, read, require


def distribution(values):
    return dict(n=len(values), mean=mean(values), median=median(values), min=min(values),
                max=max(values), sd=stdev(values) if len(values) > 1 else None)


def by_family(rows, labels):
    parts = {}
    for row in rows:
        label = labels[str(row["label"])]
        parent = label["parent"]
        if label["source"].startswith("hippo-amygdala"):
            parent += "_" + label["hemisphere"]
        parts.setdefault(parent, []).append(row)
    result = {}
    for name, values in parts.items():
        total = sum(v["first_voxels"] for v in values)
        require(total > 0, "整个区域的参考体积为零")
        result[name] = sum(v["first_voxels"] * v["dice"] for v in values if v["first_voxels"]) / total
    return result


def summarize(values):
    if not values:
        return None
    speed = [v["speedup"] for v in values if v["same_host"]]
    result = dict(n=len(values), gpu_s=distribution([v["gpu_s"] for v in values]),
                  cpu_s=distribution([v["cpu_s"] for v in values]),
                  speedup=distribution(speed) if speed else None,
                  faster=sum(x > 1 for x in speed) if speed else None,
                  max_reserved_bytes=max(v["gpu_reserved_max_bytes"] for v in values))
    for section in ("gpu_steps", "structure_seconds", "cpu_steps"):
        result[section] = {name: distribution([v[section][name] for v in values])
                           for name in values[0][section]}
    for resolution in ("native", "hr"):
        metrics = [v[resolution]["summary"] for v in values]
        summary = {k: distribution([m[k] for m in metrics]) for k in
                   ("mean_dice", "weighted_dice", "median_hard_relative", "median_soft_relative")}
        summary.update({k: sum(m[k] for m in metrics) for k in
                        ("total", "evaluated", "both_empty", "passed", "failed", "soft_n")})
        summary["reference_weighted_dice"] = {
            k: distribution([v[resolution]["family_dice"][k] for v in values])
            for k in values[0][resolution]["family_dice"]}
        result[resolution] = summary
    return result


def cohort(base, mode, allow_partial):
    plan = read(COHORT)
    labels = plan["canonical_label_metadata"]
    rows, missing = [], []
    for case in plan["cases"]:
        path = base / mode / (case["id"] + ".json")
        if not path.is_file():
            missing.append(case["id"])
            continue
        row = read(path)
        require(row["mode"] == mode and row["case"] == int(case["id"][4:])
                and row["cohort_sha256"] == digest(COHORT)
                and row["development_seen"] == case["development_seen"]
                and row["t1_sha256"] == case["raw_t1"]["sha256"], "受试者或模式不符")
        require(row["same_host"] == (mode == "stage") and row["speedup"] ==
                (row["cpu_s"] / row["gpu_s"] if mode == "stage" else None), "错误的加速比")
        for resolution in ("native", "hr"):
            items = row[resolution]["rows"]
            require(len(items) == 110 and {str(i["label"]) for i in items} == set(labels), "标签缺失")
            row[resolution]["family_dice"] = by_family(items, labels)
        rows.append(row)
    require(bool(rows), "没有通过审计的成对结果")
    require(len({x["score_sha256"] for x in rows}) == 1, "计分代码版本不一致")
    require(not missing or allow_partial, f"缺少 {missing}")
    return dict(mode=mode, planned=plan["planned_subjects"], n=len(rows), missing=missing,
                all_cases=summarize(rows), unseen=summarize([r for r in rows if not r["development_seen"]]),
                rows=rows)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--mode", choices=["stage", "raw"], required=True)
    cli.add_argument("--scores", type=Path, required=True)
    cli.add_argument("--allow-partial", action="store_true")
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    result = cohort(args.scores, args.mode, args.allow_partial)
    with args.out.open("x") as f:
        f.write(json.dumps(result, ensure_ascii=False, separators=(",", ":"), allow_nan=False) + "\n")
