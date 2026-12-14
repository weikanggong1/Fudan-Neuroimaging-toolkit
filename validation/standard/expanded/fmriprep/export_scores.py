"""Validate a score_queue snapshot and export only public ds000114 timing, accuracy and QC."""
import argparse
import csv
import hashlib
import io
import json
import math
from pathlib import Path
import re
from statistics import median
from tempfile import TemporaryDirectory


REVISION = "aea578c4ca101acc8b760c424dc2e8d07432b7c3"
SCORER = "1dd556f132e4790378f3b824fdab00dd9a0a505e6e993f2ebb0da26bef37db1f"
VALIDATOR = "3935d7060a4150cc2ee238ba949151d44f738d08c9a5cd081aee5a1f6c5c2e34"
DRIVER = "64c5b2026e53b57a0e8c0ec0268a56a2344a149eed8868c1005e9e23f5209aa6"
SOURCE = "407f6e1585af7089db513502251f8acb1d9bca8e95511e041a093d6f5c461a90"
METRICS = "def148515e3b5e913a2d2400cd4e45c4d21dd48e174fc79cca39c323d8343550"
IMAGE = "nipreps/fmriprep:25.2.4"
MASK = "e4e2b284170271afdafe26ac0997b2af5a0f5ddac35e28a7e796b52e8bc5adb1"
SUBJECTS = [f"sub-{i:02d}" for i in range(1, 11)]
SIZES = dict(mni=228483, all_91k=91282, cortex=59412, subcortex=31870)
REGIONS = {"CIFTI_STRUCTURE_BRAIN_STEM": 3472}
for name, left, right in [
    ("CORTEX", 29696, 29716), ("ACCUMBENS", 135, 140), ("AMYGDALA", 315, 332),
    ("CAUDATE", 728, 755), ("CEREBELLUM", 8709, 9144), ("DIENCEPHALON_VENTRAL", 706, 712),
    ("HIPPOCAMPUS", 764, 795), ("PALLIDUM", 297, 260), ("PUTAMEN", 1060, 1010), ("THALAMUS", 1288, 1248),
]:
    REGIONS["CIFTI_STRUCTURE_" + name + "_LEFT"] = left
    REGIONS["CIFTI_STRUCTURE_" + name + "_RIGHT"] = right
COUNTS = ("points", "undefined", "zero_candidate", "zero_reference")
CORR = ("mean_r", "median_r", "p05_r")
MEASURES = COUNTS + CORR + ("reference_rms", "rmse", "nrmse")
TIMES = ("fnit_volume_api_s", "fnit_joint_api_s", "fnit_process_s", "reference_joint_s")


def check(ok, why):
    if not ok:
        raise ValueError(why)


def finite(value):
    return type(value) in (int, float) and math.isfinite(value)


def close(left, right):
    return finite(left) and finite(right) and math.isclose(left, right, rel_tol=1e-9, abs_tol=1e-11)


def read_csv(blob, keys):
    reader = csv.DictReader(io.StringIO(blob.decode("utf-8-sig")))
    check(reader.fieldnames and len(set(reader.fieldnames)) == len(reader.fieldnames), "duplicate CSV column")
    items = {}
    for row in reader:
        key = tuple(row[k] for k in keys)
        check(None not in row and None not in row.values() and key not in items, "duplicate or incomplete row")
        items[key] = row
    return items


def metrics(group, expected):
    """Whitelist numeric outputs only. Zero series are counted even when r is undefined."""
    data = {key: group[key] for key in MEASURES}
    check(data["points"] == expected, "wrong mask or brain model")
    check(all(type(data[k]) is int and 0 <= data[k] <= expected for k in COUNTS), "invalid point counts")
    check(max(data["zero_candidate"], data["zero_reference"]) <= data["undefined"], "undefined count")
    for key in CORR:
        if data["undefined"] == expected:
            check(data[key] is None, "constant group has a correlation")
        else:
            check(finite(data[key]) and abs(data[key]) <= 1 + 1e-12, "invalid correlation")
    rms, rmse = data["reference_rms"], data["rmse"]
    check(finite(rms) and rms >= 0 and finite(rmse) and rmse >= 0, "invalid RMS")
    check((rms == 0) == (data["zero_reference"] == expected), "reference signal and zero count disagree")
    check(close(data["nrmse"], rmse / rms) if rms else data["nrmse"] is None, "inconsistent NRMSE")
    return data


def partition(total, groups):
    for key in COUNTS:
        check(total[key] == sum(x[key] for x in groups), "CIFTI counts do not add up")
    valid = total["points"] - total["undefined"]
    if valid:
        r = sum(x["mean_r"] * (x["points"] - x["undefined"]) for x in groups if x["mean_r"] is not None)
        check(close(total["mean_r"], r / valid), "inconsistent CIFTI correlation")
    for key in ("reference_rms", "rmse"):
        pooled = math.sqrt(sum(x[key] ** 2 * x["points"] for x in groups) / total["points"])
        check(close(total[key], pooled), "inconsistent pooled RMS")


def match_csv(row, values, prefix=""):
    for k, value in values.items():
        text = row[prefix + k]
        if value is None:
            check(text == "", "undefined numeric field in CSV")
        elif type(value) is float:
            check(float(text) == value, "CSV number differs from receipt")
        else:
            check(str(value) == text, "CSV field differs from receipt")


def validate_subject(row):
    for key in ("candidate_ok", "reference_ok", "paired", "score_error"):
        check(row.get(key, "") in ("", "False", "True"), "invalid success flag")
    yes = {k: row.get(k) == "True" for k in ("candidate_ok", "reference_ok", "paired")}
    check(not yes["paired"] or (yes["candidate_ok"] and yes["reference_ok"]), "missing successful exit")
    result = dict(subject=row["subject"], **yes)
    if row.get("reference_rc"):
        result["reference_rc"] = int(row["reference_rc"])
        result["reference_crash_files"] = int(row["reference_crash_files"])
        check(result["reference_crash_files"] >= 0, "invalid crash file count")
    if yes["reference_ok"]:
        check(result.get("reference_rc") == 0 and result.get("reference_crash_files") == 0
              and not row.get("reference_error"), "unaccepted reference")
    for key in TIMES:
        if yes["reference_ok" if key.startswith("reference") else "candidate_ok"]:
            value = float(row[key])
            check(finite(value) and value > 0, "invalid wall time")
            result[key] = value
    if yes["candidate_ok"]:
        check(result[TIMES[0]] < result[TIMES[1]] <= result[TIMES[2]], "clock boundaries")
        result["peak_bytes"] = int(row["peak_bytes"])
        check(0 < result["peak_bytes"] <= 20_000_000_000, "memory cap")
        for field in ("orientation", "L_qc", "R_qc"):
            check(row[field] in ("pass", "warning"), "unknown orientation label")
            result[field] = row[field]
        for side in ("L", "R"):
            field = side + "_folds"
            result[field] = int(row[field])
            check(result[field] >= 0, "negative fold count")
    return result


def validate_pair(pair, subject, row, labels):
    sub = subject["subject"]
    check((sub, row["sequence"], row["reference"]) ==
          (pair["subject"], pair["sequence"], pair["reference_tag"]), "wrong subject or run")
    check(pair["candidate_sha"] == REVISION and pair["scorer"] == SCORER and pair["metrics_sha256"] == METRICS,
          "wrong candidate or scorer")
    check(pair["validator_sha256"] == VALIDATOR and pair["driver_sha256"] == DRIVER and
          pair["source_sha256"] == SOURCE, "wrong validator, driver or runtime source")
    verdict = pair["reference_acceptance"]
    check(verdict["accepted"] is True and verdict["returncode"] == 0 and not verdict["reasons"] and
          verdict["crash_files"] == 0 and re.fullmatch(r"[a-f0-9]{64}", verdict["log_sha256"]) and
          all(type(verdict["product_bytes"][key]) is int and verdict["product_bytes"][key] > 100000
              for key in ("mni", "t1w", "cifti")), "invalid reference acceptance")
    check(pair["device"] == "NVIDIA H200" and pair["reference_image"] == IMAGE and
          pair["input_checks"] == 3 and pair["geometry_checks"] == 16, "incomplete protocol")
    hashes = pair["sha256"]
    required = {"candidate_receipt", "reference_receipt", "reference_launch", "reference_inputs", "template_mask",
                "preproc_t1w", "preproc_mni", "dtseries", "reference_t1w", "reference_mni", "reference_cifti"}
    check(required <= set(hashes) and hashes["template_mask"] == MASK and
          all(re.fullmatch("[a-f0-9]{64}", hashes[k]) for k in required), "missing output provenance")
    check(type(pair["same_host"]) is bool and pair["volume_reference_s"] is None, "timing scope")
    subject["same_host"] = pair["same_host"]
    match_csv(row, {"same_host": pair["same_host"]})
    for k in TIMES:
        check(subject[k] == pair["fnit_joint_process_s" if k == "fnit_process_s" else k], "receipt time")
    check(subject["peak_bytes"] == pair["peak_bytes"] and
          subject["orientation"] == pair["orientation"] == pair["qc"]["orientation"]["all_stages"], "QC")
    for hemi in ("L", "R"):
        audit = pair["qc"]["hemispheres"][hemi]
        check(audit["orientation_qc"] == subject[hemi + "_qc"] and
              audit["new_relative_folded_output_faces"] == subject[hemi + "_folds"], "hemisphere QC")
        for stage in ("input", "solver", "output"):
            value = audit["absolute_folded_" + stage + "_faces"]
            check(type(value) is int and value >= 0, "invalid fold count")
            subject[hemi + "_absolute_folds_" + stage] = value
    groups = {}
    for key, n in SIZES.items():
        raw = pair["mni"]["template_2mm"] if key == "mni" else pair["cifti"][key]
        data = groups[key] = metrics(raw, n)
        match_csv(row, {k: data[k] for k in COUNTS + ("mean_r", "nrmse")}, key + "_")
        subject.update({key + "_" + k: v for k, v in data.items()})
    brain = pair["cifti"]["regions"]
    check(set(brain) == set(REGIONS), "expected the 21 canonical structures")
    region_rows = []
    for label, size in sorted(REGIONS.items()):
        data = metrics(brain[label], size)
        match_csv(labels[sub, label], data)
        region_rows.append(dict(subject=sub, structure=label, **data))
    for group in ("cortex", "subcortex"):
        partition(groups[group], [r for r in region_rows if ("_CORTEX_" in r["structure"]) == (group == "cortex")])
    partition(groups["all_91k"], [groups["cortex"], groups["subcortex"]])
    return region_rows


def middle(rows, key):
    values = [r[key] for r in rows if r[key] is not None]
    return median(values) if rows and len(values) == len(rows) else None


def summarize(subjects, structures, status):
    paired = [r for r in subjects if r["paired"]]
    valid = [r for r in subjects if r["candidate_ok"]]
    warnings = [r["subject"] for r in valid if r["orientation"] == "warning"]
    pending = [r["subject"] for r in subjects if not r["paired"]]
    check(status["qc_warning"] == warnings and status["missing"] == pending, "summary rows out of sync")
    clocks = {k: middle(valid, k) for k in TIMES[:3]} if valid else {}
    peak = max((x["peak_bytes"] for x in valid), default=None)
    check(status.get("candidate_medians", {}) == clocks and status.get("candidate_max_peak_bytes") == peak,
          "candidate times out of sync")
    medians = {k: middle(paired, k) for k in TIMES} if paired else {}
    totals = {}
    if paired:
        for group in SIZES:
            for k in ("mean_r", "nrmse"):
                name = group + "_" + k
                medians[name] = middle(paired, name)
            for k in COUNTS:
                name = group + "_" + k
                totals[name] = sum(row[name] for row in paired)
    check(status["paired_medians"] == medians and status["paired_sums"] == totals, "score aggregates out of sync")
    labels = []
    if paired:
        for label in sorted(REGIONS):
            rows = [r for r in structures if r["structure"] == label]
            check(len(rows) == len(paired), "structure count")
            labels.append(dict(structure=label, n=len(rows),
                               **{k + "_sum": sum(r[k] for r in rows) for k in COUNTS},
                               **{k + "_median": middle(rows, k) for k in ("mean_r", "nrmse")}))
    report = dict(dataset="ds000114", task="fingerfootlips", frames=184, tr_seconds=2.5, candidate=REVISION,
                  reference=IMAGE, scorer_sha256=SCORER, expected=10, paired=len(paired),
                  candidate_ok=len(valid), reference_ok=sum(r["reference_ok"] for r in subjects),
                  pending=pending, paired_different_hosts=sum(not r["same_host"] for r in paired),
                  candidate_clock_medians=clocks, peak_bytes=peak, paired_medians=medians, paired_sums=totals,
                  orientation_warnings=warnings, new_folds_by_hemisphere={
                      h: sum(r[h + "_folds"] for r in valid) for h in ("L", "R")})
    return report, labels


def snapshot(scores, manifest):
    files = {}

    def read(path):
        check(path.is_file() and not path.is_symlink(), "missing or invalid score input")
        files[path] = path.read_bytes()
        return files[path]

    raw_spec = read(manifest)
    mapping = json.loads(raw_spec)
    status = json.loads(read(scores / "status.json"))
    check(sorted(mapping) == SUBJECTS and status["expected"] == len(SUBJECTS) and
          status["manifest_sha256"] == hashlib.sha256(raw_spec).hexdigest(), "wrong mapping or stale snapshot")
    table = read_csv(read(scores / "subjects.csv"), ["subject"])
    check(sorted(table) == [(s,) for s in SUBJECTS], "expected ten unique participants")
    counts = {k: sum(r.get(k) == "True" for r in table.values()) for k in
              ("candidate_ok", "reference_ok", "paired", "score_error")}
    counts.update({k: sum(bool(r.get(k)) for r in table.values()) for k in ("candidate_error", "reference_error")})
    check(status["counts"] == counts, "status counts out of sync")
    labels = read_csv(read(scores / "structures.csv"), ["subject", "structure"]) if counts["paired"] else {}
    check(len(labels) == counts["paired"] * 21, "structure table incomplete")
    subjects, structures = [], []
    for sub in SUBJECTS:
        seq, tag = mapping[sub]
        row = table[sub,]
        check(seq in {"sequence2", "sequence3"} and re.fullmatch(r"ref" + sub[-2:] + r"[a-z]?", tag)
              and [row["sequence"], row["reference"]] == [seq, tag], "invalid or stale run binding")
        selected = scores / seq / tag / "paired.json"
        item = validate_subject(row)
        if item["paired"]:
            structures.extend(validate_pair(json.loads(read(selected)), item, row, labels))
        else:
            check(not selected.exists(), "pair pending aggregation")
        subjects.append(item)
    summary, regions = summarize(subjects, structures, status)
    zero_rc = sum(r.get("reference_rc") == 0 for r in subjects)
    rejected = [s for s in SUBJECTS if table[s,].get("reference_error")]
    check(status["reference_raw_zero"] == zero_rc and status["reference_rejected"] == rejected,
          "reference exit and acceptance counts disagree")
    summary.update(reference_raw_zero=zero_rc, reference_rejected=rejected, validator_sha256=VALIDATOR)
    summary.update({k: counts[k] for k in ("candidate_error", "reference_error", "score_error")})
    check(all(p.read_bytes() == blob for p, blob in files.items()), "snapshot changed, retry later")
    return summary, subjects, structures, regions


def export(snapshot_data, target, preview=False):
    summary, subjects, structures, regions = snapshot_data
    ready = summary["paired"] == 10 and not any(summary[k] for k in
                                               ("candidate_error", "reference_error", "score_error"))
    check(ready or preview, "final export requires 10/10 valid pairs and no errors")
    check(not target.exists(), "choose a new output directory")
    target.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=target.parent) as tmp:
        staged = Path(tmp) / "snapshot"
        staged.mkdir()
        prefix = "preview_" if preview else ""
        metadata = dict(summary, final=not preview)
        (staged / (prefix + "summary.json")).write_text(json.dumps(metadata, indent=2, allow_nan=False) + "\n",
                                                       encoding="utf-8")
        for name, dataset in [("subjects", subjects), ("structures", structures), ("structure_summary", regions)]:
            if not dataset:
                continue
            with (staged / (prefix + name + ".csv")).open("w", encoding="utf-8-sig", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=list(dict.fromkeys(k for row in dataset for k in row)))
                writer.writeheader()
                writer.writerows(dataset)
        staged.rename(target)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--scores", type=Path, required=True, help="score1 directory containing status.json")
    cli.add_argument("--manifest", type=Path, default=Path(__file__).with_name("pairs.json"))
    cli.add_argument("--output", type=Path, help="new export directory, omit for read-only verification")
    cli.add_argument("--preview", action="store_true", help="write explicitly provisional files before 10/10")
    opts = cli.parse_args()
    data = snapshot(opts.scores, opts.manifest)
    print(json.dumps(data[0], indent=2, allow_nan=False))
    if opts.output:
        export(data, opts.output, opts.preview)


if __name__ == "__main__":
    main()
