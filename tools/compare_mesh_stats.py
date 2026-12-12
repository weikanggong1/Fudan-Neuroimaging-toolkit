"""离线比对 FNIT 组织统计和原版统计。生产函数不依赖本文件。"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import statistics
import time


def read_table(path):
    text = path.read_text(encoding="utf-8")
    measures, rows, columns = {}, {}, []
    for line in text.splitlines():
        if line.startswith("# Measure "):
            group, key, desc, value, units = (p.strip() for p in line[10:].split(","))
            if key in measures:
                raise ValueError(f"duplicate measure {key}")
            measures[key] = float(value)
        elif line.startswith("# ColHeaders"):
            columns = line.split()[2:]
        elif line.strip() and not line.lstrip().startswith("#"):
            fields = line.split()
            if len(fields) != 10 or len(columns) != 10:
                raise ValueError("unexpected columns: "+str(path))
            label = int(fields[1])
            if label in rows:
                raise ValueError(f"duplicate label {label}")
            rows[label] = dict(name=fields[4], count=int(fields[2]), volume=float(fields[3]),
                               mean=float(fields[5]), std=float(fields[6]),
                               low=float(fields[7]), high=float(fields[8]), span=float(fields[9]))
    return {"sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "measures": measures,
            "rows": rows, "intensity": columns[5].removesuffix("Mean") if columns else None}


def errors(pairs):
    diffs = [abs(a-b) for a, b in pairs]
    percent = [100*abs(a-b)/abs(b) for a, b in pairs if b != 0]
    return {"n": len(pairs), "n_equal": diffs.count(0),
            "mae": statistics.fmean(diffs) if diffs else None, "max_abs": max(diffs, default=None),
            "n_nonzero_reference": len(percent),
            "median_abs_percent": statistics.median(percent) if percent else None,
            "mean_abs_percent": statistics.fmean(percent) if percent else None}


def compare_rows(a, b):
    common = sorted(a.keys() & b.keys())
    nonempty = [k for k in common if a[k]["count"] or b[k]["count"]]
    fields = ("count", "volume", "mean", "std", "low", "high", "span")
    return {"candidate_rows": len(a), "reference_rows": len(b), "common": len(common),
            "nonempty_union": len(nonempty),
            "candidate_only": sorted(a.keys()-b.keys()), "reference_only": sorted(b.keys()-a.keys()),
            "name_mismatches": [k for k in common if a[k]["name"] != b[k]["name"]],
            "summary_nonempty": {f: errors([(a[k][f], b[k][f]) for k in nonempty]) for f in fields},
            "labels": {k: {"candidate": a[k], "reference": b[k]} for k in common}}


def fixed_cpu(root, weights_dir, key, table):
    import nibabel as nib
    import numpy as np
    from fnit.recon_all.segstats_wmparc_python import _statistics, _lut
    from fnit.recon_all.assets import ASSET_FILES
    from fnit.weights import verify_file
    seg_img = nib.load(root/"mri"/(key+".mgz"))
    seg = np.asarray(seg_img.dataobj).astype(np.int32)
    image = np.asarray(nib.load(root/"mri"/(table["intensity"]+".mgz")).dataobj).astype(np.float32)
    filename = "ASegStatsLUT.txt" if key == "aseg" else "WMParcStatsLUT.txt"
    size, digest, _ = ASSET_FILES[filename]
    if not verify_file(weights_dir/filename, size, digest):
        raise ValueError("LUT verification failed")
    names = _lut(weights_dir/filename)
    largest = int(seg.max())
    labels = [k for k in sorted(names) if 0 < k <= largest
              and (key != "aseg" or k not in (2, 3, 41, 42))]
    tick = time.perf_counter()
    values = _statistics(seg, image, labels, math.prod(map(float, seg_img.header.get_zooms()[:3])))
    dt = time.perf_counter()-tick
    rows = {}
    for k, n, pv, mean, std, lo, hi in values:
        rows[k] = dict(name=names[k], count=int(n), volume=round(float(pv), 1), mean=round(float(mean), 4),
                       std=round(float(std), 4), low=float(lo), high=float(hi), span=float(hi-lo))
    if key == "aseg":
        for k in labels:
            rows.setdefault(k, dict(name=names[k], count=0, volume=0., mean=0., std=0., low=0., high=0., span=0.))
    return {"cpu_function_seconds": dt, **compare_rows(table["rows"], rows)}


def evaluate(candidate, reference, weights_dir=None):
    output = {"scope": "offline, does not run the GPU pipeline or read references during reconstruction",
              "definition": "Absolute errors over the common IDs where either side has voxels. Percentages require a nonzero reference. Values are compared at file precision."}
    for key in ("aseg", "wmparc", "brainvol"):
        a, b = [read_table(root/"stats"/(key+".stats")) for root in (candidate, reference)]
        left, right = a["measures"], b["measures"]
        common = sorted(left.keys() & right.keys())
        if not common and key == "brainvol":
            raise ValueError("no common global measurements")
        report = {"candidate_sha256": a["sha256"], "reference_sha256": b["sha256"],
                  "global_measures": {k: {"candidate": left[k], "reference": right[k],
                      "abs_error": abs(left[k]-right[k]),
                      "abs_percent": 100*abs(left[k]-right[k])/abs(right[k]) if right[k] else None}
                      for k in common},
                  "missing_global": sorted(right.keys()-left.keys()),
                  "additional_global": sorted(left.keys()-right.keys())}
        if key != "brainvol":
            report["intensities"] = [a["intensity"], b["intensity"]]
            report["same_intensity_name"] = a["intensity"] == b["intensity"]
            report["official"] = compare_rows(a["rows"], b["rows"])
            if not report["official"]["common"]:
                raise ValueError("no common labels")
            if weights_dir is not None:
                report["matched_fnit_cpu"] = fixed_cpu(candidate, weights_dir, key, a)
        output[key] = report
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("candidate", type=Path, help="FNIT subject directory")
    parser.add_argument("reference", type=Path, help="corresponding official subject directory")
    parser.add_argument("output", type=Path, help="new JSON path")
    parser.add_argument("--weights-dir", type=Path, help="also run the FNIT CPU comparator with these LUTs")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("use a fresh output path")
    report = evaluate(args.candidate, args.reference, args.weights_dir)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as f:
        json.dump(report, f, indent=2, allow_nan=False)
    for name in ("aseg", "wmparc"):
        for mode in ("official", "matched_fnit_cpu"):
            if mode in report[name]:
                item = report[name][mode]
                print(name, mode, item["common"], item["summary_nonempty"]["volume"],
                      item.get("cpu_function_seconds"), flush=True)
    print("global measures", len(report["brainvol"]["global_measures"]),
          "missing", report["brainvol"]["missing_global"])
