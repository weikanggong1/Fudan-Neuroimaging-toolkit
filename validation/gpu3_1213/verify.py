"""Recheck standard CUDA candidates against independent CPU references."""
import argparse
import json
import math
from pathlib import Path
from statistics import median

from validation.standard.anatomy import digest, command as wmh_command
from validation.standard.robust import command as rigid_command
from validation.standard.metrics import compare
from validation.standard.prepare_data import SUBJECTS, verify_subject, verify_fixed


TASKS = {
    "wmh": ("FNIT_WMHSynthSeg", "segmentation", "dice", "labels", "nii.gz"),
    "rigid": ("FNIT_mri_robust_register", "rigid_mm", "mean_mm", "lta", "lta"),
    "hybrid": ("FNIT_mri_robust_register", "rigid_mm", "mean_mm", "lta", "lta"),
    "dictionary": ("FNIT_dictionary_learning", "dictionary", "mean_abs_r", "atoms", "npy"),
}


def read(file):
    return json.loads(file.read_text())


def verify_native(base, task, subject, root):
    name, _, _, _, extension = TASKS[task]
    folder = base / subject / name
    receipt = folder / "timing.json"
    rec = read(receipt)
    native = folder / ("native." + extension)

    def t1(sub):
        return root / sub / "ses-test/anat" / (sub + "_ses-test_T1w.nii.gz")

    moving = t1(subject)
    inputs = [digest(moving)]
    if task == "wmh":
        expected = wmh_command(name, moving, native)
    else:
        verify_fixed(root, subject)
        fixed = t1("sub-02" if subject == "sub-01" else "sub-01")
        inputs.append(digest(fixed))
        expected = rigid_command(moving, fixed, native)
    # Transferred receipts may use different absolute paths. File digests
    # identify the inputs and output. Match every remaining command option.
    def normalize(values):
        return [Path(str(v)).name if "/" in str(v) else str(v) for v in values]

    if (rec["function"] != name or rec["subject"] != subject or rec["returncode"] != 0
            or not (math.isfinite(rec["seconds"]) and rec["seconds"] > 0)
            or rec["inputs"] != inputs or rec["output"] != digest(native)
            or not rec["executable"] or normalize(expected) != normalize(rec["argv"])):
        raise ValueError(f"Invalid CPU reference receipt for {name} {subject}")
    return native, rec, digest(receipt)


def collect(task, candidate, data, host_log=None, reference=None, subjects=SUBJECTS):
    name, output, metric, kind, extension = TASKS[task]
    env = read(candidate / "environment.json")
    host = env.get("host")
    if host_log is not None:
        logged = host_log.read_text().splitlines()[0].strip()
        if host and host != logged:
            raise ValueError("Candidate host does not match execution log")
        host = logged
    if name not in env["functions"] or "H200" not in env["gpu"]:
        raise ValueError("Missing expected H200 run")
    if task != "dictionary" and not reference:
        raise ValueError("FreeSurfer reference folder required")
    rows = []
    for subject in subjects:
        verify_subject(data, subject)
        folder = candidate / subject / name / "1"
        record = read(folder / "record.json")
        if (record["status"] != "paired" or record["function"] != name
                or record["subject"] != subject or record["repeat"] != 1
                or not record["device"].startswith("cuda")
                or not (0 < record["allocated"] <= record["reserved"] <= 20_000_000_000)
                or not (math.isfinite(record["fnit_s"]) and record["fnit_s"] > 0)
                or bool(record.get("ordered_cpu_irls")) != (task == "hybrid")):
            raise ValueError(f"Unverified GPU run for {name} {subject}")
        original = record["metrics"][output]
        fnit = folder / ("fnit." + extension)
        if digest(fnit) != original["candidate_sha256"]:
            raise ValueError("Candidate changed since measurement")
        row = dict(case=int(subject.split("-")[1]), fnit_s=record["fnit_s"],
                   allocated=record["allocated"], reserved=record["reserved"],
                   candidate_sha256=original["candidate_sha256"],
                   record_sha256=digest(folder / "record.json"))
        if task == "dictionary":
            native = folder / "native.npy"
            if (record["reference"] != "sklearn" or digest(native) != original["reference_sha256"]
                    or record.get("separate_host") or not math.isfinite(record["reference_s"])
                    or record["reference_s"] <= 0):
                raise ValueError("Invalid sklearn reference")
            row.update(reference_s=record["reference_s"], reference_version=record["reference_version"],
                       same_host=True)
        else:
            native, rec, receipt = verify_native(reference, task, subject, data)
            row.update(reference_s=rec["seconds"], reference_version=rec["version"],
                       same_host=bool(host and host == rec.get("host")),
                       reference_receipt=receipt, reference_executable=rec["executable"],
                       inputs=rec["inputs"])
        if fnit.samefile(native):
            raise ValueError("Candidate and reference must be independent")
        values = compare(fnit, native, kind)
        row.update(reference_sha256=digest(native), metrics=values)
        if row["same_host"]:
            row["ratio"] = row["reference_s"] / row["fnit_s"]
        rows.append(row)
    summary = dict(n=len(rows), fnit_s=median(x["fnit_s"] for x in rows),
                   reference_s=median(x["reference_s"] for x in rows),
                   peak_allocated=max(x["allocated"] for x in rows),
                   peak_reserved=max(x["reserved"] for x in rows),
                   median=median(x["metrics"][metric] for x in rows),
                   minimum=min(x["metrics"][metric] for x in rows),
                   maximum=max(x["metrics"][metric] for x in rows))
    if all(x["same_host"] for x in rows):
        summary.update(ratio=median(x["ratio"] for x in rows),
                       faster=sum(x["ratio"] > 1 for x in rows))
    if task == "wmh":
        available = [x["metrics"]["per_label"]["77"] for x in rows
                     if "77" in x["metrics"]["per_label"]]
        summary.update(unequal=sum(x["metrics"]["unequal"] for x in rows),
                       voxels=sum(x["metrics"]["n"] for x in rows),
                       wmh_label_count=len(available),
                       wmh_label_dice_min=min(available, default=None))
    return dict(function=name, task=task, metric=metric, summary=summary,
                gpu=env["gpu"], threads=env["threads"], torch=env["torch"],
                source_sha256=env["source_sha256"], run_scripts=env["files"], rows=rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=TASKS, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--host-log", type=Path)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--subjects", choices=SUBJECTS, nargs="+", default=SUBJECTS)
    parser.add_argument("--out", type=Path, required=True)
    a = parser.parse_args()
    if len(a.subjects) != len(set(a.subjects)):
        parser.error("Duplicate subjects")
    report = collect(a.task, a.candidate, a.data, a.host_log, a.reference, a.subjects)
    report["checker_sha256"] = digest(__file__)
    encoded = json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False)
    with a.out.open("x") as out:
        out.write(encoded + "\n")
    print(a.task, report["summary"], flush=True)


if __name__ == "__main__":
    main()
