"""Pair only approved ds000114 receipts. No image processing pipeline runs here."""
import argparse
import csv
from datetime import datetime
import fcntl
import io
import json
from pathlib import Path
import re
from statistics import median
import time
import traceback

if __package__:
    from .pair_fmri import candidate_qc, digest, pair, read_json, require
    from .official_reference import reference_acceptance
else:
    from pair_fmri import candidate_qc, digest, pair, read_json, require
    from official_reference import reference_acceptance


def now():
    return datetime.now().astimezone().isoformat()


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".partial")
    if not isinstance(data, str):
        data = json.dumps(data, indent=2, allow_nan=False) + "\n"
    tmp.write_text(data, encoding="utf-8")
    tmp.replace(path)


def table(path, rows):
    if not rows:
        return
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
    w.writeheader()
    w.writerows(rows)
    write(path, buf.getvalue())


def manifest(root, spec):
    """A new tag is used only after an explicit change to this file."""
    expected = {f"sub-{i:02}" for i in range(1, 11)}
    mappings = read_json(spec)
    require(set(mappings) == expected, "manifest must contain sub-01 through sub-10")
    for subject, value in mappings.items():
        sequence, tag = value
        require(re.fullmatch(r"sequence[2-9][0-9]*", sequence), "sequence")
        require(re.fullmatch(r"ref" + subject[-2:] + r"[a-z0-9_-]*", tag), "reference")
    return dict(sorted(mappings.items()))


def clocks(root, subject, sequence, tag):
    logs = root / "logs/finish2226/fmri"
    base = root / "runs/finish2226"
    fnit = base / "fmri" / sequence / subject
    ref = base / "fprep" / tag
    row = dict(subject=subject, sequence=sequence, reference=tag, candidate_ok=False, reference_ok=False)
    code = logs / f"{sequence}-{subject}.exit"
    if code.is_file() and code.stat().st_size:
        if code.read_text().strip() == "0":
            c = read_json(fnit / "candidate.json")
            require(c["subject"] == subject, "candidate subject")
            audit = candidate_qc(fnit, c)
            clocks = re.findall(rf" {subject} exit=0 process_ns=([0-9]+)", (logs / f"{sequence}.log").read_text())
            if len(clocks) == 1:
                row.update(candidate_ok=True, fnit_volume_api_s=c["volume_seconds"], fnit_joint_api_s=c["full_seconds"],
                           fnit_process_s=int(clocks[0]) / 1e9, peak_bytes=c["full_peak"], orientation=c["orientation"])
                for hemi, vals in audit["hemispheres"].items():
                    row[f"{hemi}_qc"] = vals["orientation_qc"]
                    row[f"{hemi}_folds"] = vals["new_relative_folded_output_faces"]
        else:
            row["candidate_error"] = code.read_text().strip()
    if (ref / "receipt.json").is_file():
        r = read_json(ref / "receipt.json")
        require(r["subject"] == subject, "reference subject")
        verdict = reference_acceptance(root, subject, tag, r)
        row.update(reference_rc=verdict["returncode"], reference_crash_files=verdict["crash_files"])
        if verdict["accepted"]:
            row.update(reference_ok=True, reference_joint_s=r["elapsed_s"])
        else:
            row["reference_error"] = "|".join(verdict["reasons"])
    elif (ref / "running.json").is_file():
        row["reference_started"] = True
    return row


def aggregate(out, rows, results, manifest_sha):
    table(out / "subjects.csv", rows)
    regions = []
    for res in results:
        for region, metrics in res["cifti"]["regions"].items():
            regions.append(dict(subject=res["subject"], structure=region, **metrics))
    if regions:
        table(out / "structures.csv", regions)
    counts = {key: sum(int(bool(r.get(key))) for r in rows) for key in
              ("candidate_ok", "reference_ok", "paired", "candidate_error", "reference_error", "score_error")}
    paired = [r for r in rows if r.get("paired")]
    summary = dict(updated_at=now(), expected=10, manifest_sha256=manifest_sha, counts=counts,
                   reference_raw_zero=sum(r.get("reference_rc") == 0 for r in rows),
                   reference_rejected=[r["subject"] for r in rows if r.get("reference_error")],
                   missing=[r["subject"] for r in rows if not r.get("paired")],
                   qc_warning=[r["subject"] for r in rows if r.get("orientation") == "warning"],
                   paired_medians={}, paired_sums={})
    valid = [r for r in rows if r.get("candidate_ok")]
    if valid:
        summary["candidate_medians"] = {k: median(r[k] for r in valid)
                                         for k in ("fnit_volume_api_s", "fnit_joint_api_s", "fnit_process_s")}
        summary["candidate_max_peak_bytes"] = max(r["peak_bytes"] for r in valid)
    if paired:
        for k in ("fnit_volume_api_s", "fnit_joint_api_s", "fnit_process_s", "reference_joint_s"):
            summary["paired_medians"][k] = median(r[k] for r in paired)
        for endpoint in ("mni", "all_91k", "cortex", "subcortex"):
            for metric in ("mean_r", "nrmse"):
                k = f"{endpoint}_{metric}"
                values = [r[k] for r in paired if r[k] is not None]
                summary["paired_medians"][k] = median(values) if len(values) == len(paired) else None
            for metric in ("points", "undefined", "zero_candidate", "zero_reference"):
                k = f"{endpoint}_{metric}"
                summary["paired_sums"][k] = sum(r[k] for r in paired)
    write(out / "status.json", summary)
    return counts


def refresh(root, out, spec, errors):
    spec_sha = digest(spec)
    mapping = manifest(root, spec)
    rows, results = [], []
    for subject, (sequence, tag) in mapping.items():
        row = dict(subject=subject, sequence=sequence, reference=tag)
        key = (sequence, tag, subject)
        try:
            row.update(clocks(root, subject, sequence, tag))
            if row["candidate_ok"] and row["reference_ok"]:
                saved = out / sequence / tag / "paired.json"
                if key in errors:
                    row["score_error"] = True
                else:
                    if saved.exists():
                        res = read_json(saved)
                        require((res["sequence"], res["reference_tag"], res["subject"]) == key, "stale pair")
                        base = root / "runs/finish2226"
                        ref = read_json(base / "fprep" / tag / "receipt.json")
                        require(res.get("reference_acceptance") == reference_acceptance(root, subject, tag, ref),
                                "reference acceptance changed")
                        require(res["scorer"] == digest(Path(__file__).with_name("pair_fmri.py")) and
                                res["validator_sha256"] == digest(Path(__file__).with_name("official_reference.py")),
                                "stale scorer")
                        require(res["sha256"]["candidate_receipt"] == digest(base / "fmri" / sequence / subject /
                                                                              "candidate.json"), "changed candidate")
                        require(res["sha256"]["reference_receipt"] == digest(base / "fprep" / tag / "receipt.json"),
                                "changed reference")
                    else:
                        print(now(), "scoring", subject, sequence, tag, flush=True)
                        res = pair(root, subject, sequence, tag)
                        write(saved, res)
                        print(now(), "scored", subject, sequence, tag, flush=True)
                    for endpoint in ("mni", "all_91k", "cortex", "subcortex"):
                        group = res["mni"]["template_2mm"] if endpoint == "mni" else res["cifti"][endpoint]
                        row.update({f"{endpoint}_{k}": group[k] for k in
                                    ("points", "mean_r", "nrmse", "undefined", "zero_candidate", "zero_reference")})
                    row.update(paired=True, same_host=res["same_host"])
                    results.append(res)
        except (json.JSONDecodeError, FileNotFoundError) as exc:
            if key not in errors:
                print(now(), "waiting for files", subject, type(exc).__name__, flush=True)
            row["score_error"] = True
        except Exception:
            if key not in errors:
                traceback.print_exc()
                errors.add(key)
            row["score_error"] = True
        rows.append(row)
    if spec_sha != digest(spec):
        return None
    return aggregate(out, rows, results, spec_sha)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", required=True, type=Path)
    ap.add_argument("--manifest", required=True, type=Path)
    ap.add_argument("--output", required=True, type=Path)
    ap.add_argument("--wait-hours", type=float, default=0, help="zero scores ready pairs once")
    args = ap.parse_args()
    require(0 <= args.wait_hours <= 96, "time bound")
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    errors = set()
    with (out / ".scorer.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        end = time.monotonic() + 3600 * args.wait_hours
        last = None
        while True:
            counts = refresh(args.root.resolve(), out, args.manifest, errors)
            if counts and counts != last:
                print(now(), counts, flush=True)
                last = counts
            if counts and counts["paired"] == 10:
                return
            if time.monotonic() >= end or (out / "STOP").exists():
                raise SystemExit(2)
            time.sleep(60)


if __name__ == "__main__":
    main()
