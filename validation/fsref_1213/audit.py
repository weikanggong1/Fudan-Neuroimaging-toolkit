"""Bind a released H200 candidate to a newly measured FreeSurfer CPU reference."""
import argparse
import csv
import hashlib
import json
import math
import platform
import subprocess
from pathlib import Path
from statistics import median

from validation.standard.anatomy import command, digest
from validation.standard.metrics import compare

TASKS = {
    "FNIT_SynthStrip": ("strip", "synthstrip", "mask", "mask", "dice"),
    "FNIT_SynthSeg": ("seg", "synthseg_parc", "segmentation", "labels", "dice"),
    "FNIT_SynthSegPlus": ("plus3", "synthseg_parc", "combined", "labels", "dice"),
    "FNIT_SynthMorph": ("morph7", "synthmorph", "moved", "image", "r"),
    "FNIT_SynthSR": ("sr", "synthsr", "image", "image", "mae"),
}


def read(path):
    return json.loads(path.read_text())


def verify_pair(record, timing, env, times, host, uuids, hashes):
    name, subject = record["function"], record["subject"]
    if (record["status"] != "paired" or record["stage"] != "complete"
            or record["repeat"] != 1 or not record["device"].startswith("cuda")
            or timing["subject"] != subject or timing["function"] != name
            or timing["returncode"] != 0 or timing["inputs"] != hashes):
        raise ValueError("Mismatched input or incomplete run")
    if (timing["host"] != host or env["gpu"] != "NVIDIA H200"
            or env["gpu_uuid"].removeprefix("GPU-").lower() not in uuids):
        raise ValueError("Cannot establish a same-host H200 pair")
    f, r = record["fnit_s"], timing["seconds"]
    if (not all(math.isfinite(x) and x > 0 for x in (f, r))
            or times is not None and times.get((name, int(subject[4:]))) != f):
        raise ValueError("Clock missing, invalid or differs from standard timing")
    if "8.2.0" not in timing["version"]:
        raise ValueError("Expected FreeSurfer 8.2.0")
    return r / f


def module_hashes(root):
    return {str(p.relative_to(root)): digest(p) for p in sorted(root.rglob("*.py"))}


def verify_source(env, module, candidate_root):
    measured = Path(env["source"]).resolve(strict=True).parent / module
    files = module_hashes(measured)
    if not files or files != module_hashes(candidate_root / module):
        raise ValueError(f"Changed source in {module}")
    return hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()


def score_one(name, subject, run, native, data, uuids, times, module_sha, env):
    _, _, key, kind, endpoint = TASKS[name]
    candidate = run / subject / name / "1"
    reference = native / subject / name
    record = read(candidate / "record.json")
    timing = read(reference / "timing.json")
    if (record["function"], record["subject"]) != (name, subject):
        raise ValueError("Candidate folder does not match the receipt")

    def t1(s):
        return data / s / "ses-test" / "anat" / f"{s}_ses-test_T1w.nii.gz"

    source = t1(subject)
    fixed = t1("sub-02" if subject == "sub-01" else "sub-01")
    inputs = [digest(source)]
    if name == "FNIT_SynthMorph":
        inputs.append(digest(fixed))
    ratio = verify_pair(record, timing, env, times, platform.node(), uuids, inputs)

    left, right = candidate / "fnit.nii.gz", reference / "native.nii.gz"
    original_args = list(map(str, command(name, source, right, fixed)))
    if len(original_args) != len(timing["argv"]):
        raise ValueError("Different FreeSurfer options")
    for expected, actual in zip(original_args, timing["argv"]):
        if expected != actual and not (Path(expected).is_absolute()
                                       and Path(expected).samefile(actual)):
            raise ValueError("Different FreeSurfer options or image")
    previous = record["metrics"][key]
    if (left.samefile(right) or digest(left) != previous["candidate_sha256"]
            or digest(right) != timing["output"] or timing["executable"] != record["executable"]):
        raise ValueError("Non-independent output, changed image or wrong executable")
    if times is not None:
        prior = read(run.parent / "fs" / subject / name / "timing.json")
        if (prior["inputs"] != inputs or prior["returncode"] != 0
                or prior["output"] != previous["reference_sha256"]):
            raise ValueError("Frozen candidate does not share the reference inputs")

    score = compare(left, right, kind)
    row = dict(case=int(subject[4:]), function=name, fnit_s=record["fnit_s"],
               reference_s=timing["seconds"], speedup=ratio, output=key,
               metric=endpoint, value=score[endpoint], score=score, inputs=inputs,
               candidate_sha256=previous["candidate_sha256"], reference_sha256=timing["output"],
               version=timing["version"], binary_sha256=timing["executable"],
               candidate_module_sha256=module_sha, candidate_record=digest(candidate / "record.json"),
               reference_receipt=digest(reference / "timing.json"), peak_bytes=record["allocated"])
    return row


def summarize(rows):
    if len(rows) != 50 or len({(r["case"], r["function"]) for r in rows}) != 50:
        raise ValueError("Missing or duplicate measurements")
    groups = {}
    for name in TASKS:
        cases = [r for r in rows if r["function"] == name]
        if {r["case"] for r in cases} != set(range(1, 11)):
            raise ValueError("Each task requires cases 1–10")
        values = [r["value"] for r in cases]
        groups[name] = dict(n=len(cases), fnit_s=median(r["fnit_s"] for r in cases),
                            reference_s=median(r["reference_s"] for r in cases),
                            speedup=median(r["speedup"] for r in cases),
                            faster=sum(r["speedup"] > 1 for r in cases),
                            metric=cases[0]["metric"], median=median(values),
                            minimum=min(values), maximum=max(values),
                            peak_bytes=max(r["peak_bytes"] for r in cases))
    return groups


def run(data, native, output, standard=None, candidate=None):
    if output.exists():
        raise FileExistsError(output)
    from fnit import __file__ as fnit_file
    devices = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=uuid", "--format=csv,noheader"], text=True)
    uuids = {x.strip().removeprefix("GPU-").lower() for x in devices.splitlines()}
    times = None
    if standard is not None:
        with (standard / "verified7/timings.csv").open() as f:
            clocks = [r for r in csv.DictReader(f) if r["function"] in TASKS]
        times = {(r["function"], int(r["case"])): float(r["fnit_s"]) for r in clocks}
        if len(clocks) != 50 or len(times) != 50:
            raise ValueError("Invalid frozen timing table")
    records = []
    for name, (group, module, *_) in TASKS.items():
        folder = standard / group if standard is not None else candidate
        env = read(folder / "environment.json")
        sha = verify_source(env, module, Path(fnit_file).resolve().parent)
        for i in range(1, 11):
            records.append(score_one(name, f"sub-{i:02d}", folder, native.resolve(),
                                     data.resolve(), uuids, times, sha, env))
        print(name, "10/10", flush=True)
    result = dict(summary=summarize(records), rows=records,
                  reused_candidate=standard is not None, audit_sha256=digest(Path(__file__)))
    output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--native", type=Path, required=True)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--standard", type=Path)
    g.add_argument("--candidate", type=Path)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    run(args.data, args.native, args.output, args.standard, args.candidate)
