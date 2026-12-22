"""Freeze the BIDS visit list, then process one subject per task or GPU shard."""
import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import sys


def labels(root, prefix):
    return sorted(p.name for p in root.glob(prefix + "-*")
                  if p.is_dir() and re.fullmatch(prefix + "-[A-Za-z0-9]+", p.name))


def plan(bids, manifest):
    bids = bids.resolve(strict=True)
    if not (bids / "dataset_description.json").is_file() or manifest.resolve().is_relative_to(bids):
        raise ValueError("Choose a BIDS dataset and a new manifest outside it")
    subjects = {name: labels(bids / name, "ses") for name in labels(bids, "sub")}
    if not subjects:
        raise ValueError("No BIDS subjects")
    with manifest.open("x", encoding="utf-8") as stream:
        json.dump(dict(bids=str(bids), subjects=subjects), stream, indent=2)
    print(f"{len(subjects)} subjects, {sum(max(1,len(v)) for v in subjects.values())} visits")
    for offset in range(0, len(subjects), 1000):
        print(f"--array=1-{min(1000,len(subjects)-offset)}   --offset {offset}")


def assigned(subjects, task, offset, stride):
    if task < 1 or offset < 0 or (stride is not None and (task > stride or offset)):
        raise ValueError("Use a positive task index and either an offset or a GPU stride")
    names = sorted(subjects)
    start = task - 1 + offset
    if start >= len(names) and stride is None:
        raise ValueError("Task is outside the manifest")
    for name in names[start::stride] if stride else names[start:start+1]:
        visits = subjects[name]
        if (not re.fullmatch(r"sub-[A-Za-z0-9]+", name) or not isinstance(visits, list)
                or len(set(visits)) != len(visits)
                or any(not re.fullmatch(r"ses-[A-Za-z0-9]+", v) for v in visits)):
            raise ValueError("Invalid or duplicate BIDS labels in manifest")
        for session in visits or [None]:
            yield name, session


def command(engine, project, subject, session, cpus, check):
    opts = ["--bids", project / "bids", "--subject", subject, "--compact",
            "--supplemental", project / "supplemental"]
    if session:
        opts += ["--session", session]
    command = [sys.executable, "-Bu"]
    if engine == "orig":
        if session is None:
            raise ValueError("The original software requires a BIDS ses-* directory")
        command += [Path(__file__).resolve().parent / "FNIT_Head_orig/FNIT_Head_orig.py",
                    "--tools", project / "tools", "--out", project / "work-orig",
                    "--output-root", project / "derivatives", "--cpus", str(cpus)]
        if not check:
            command.append("--execute")
    else:
        command += ["-m", "fnit.head_fnit", "--assets", project / "assets",
                    "--work-root", project / "work-fnit", "--output-root", project / "derivatives-fnit"]
        if check:
            command.append("--check-only")
    return command + opts


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--project", required=True, type=Path)
    parser.add_argument("--manifest", type=Path, help="Defaults to PROJECT/head-visits.json")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--plan", action="store_true")
    mode.add_argument("--engine", choices=["orig", "fnit"])
    parser.add_argument("--task", type=int, default=os.environ.get("SLURM_ARRAY_TASK_ID"))
    parser.add_argument("--offset", type=int, default=0, help="0, 1000, 2000, ... for successive arrays")
    parser.add_argument("--stride", type=int, help="Worker count, e.g. 3 for GPU tasks 1, 2 and 3")
    parser.add_argument("--check", action="store_true", help="Preflight only")
    args = parser.parse_args()
    project = args.project.resolve(strict=True)
    manifest = args.manifest or project / "head-visits.json"
    if args.plan:
        plan(project / "bids", manifest)
        return 0
    if args.task is None:
        parser.error("Set --task or SLURM_ARRAY_TASK_ID")
    data = json.loads(manifest.read_text(encoding="utf-8"))
    if data["bids"] != str((project / "bids").resolve(strict=True)):
        parser.error("Manifest belongs to another BIDS root")
    cpus = min(8, int(os.environ.get("SLURM_CPUS_PER_TASK", 8)))
    if cpus < 1:
        parser.error("Invalid CPU allocation")
    failed = 0
    for sub, ses in assigned(data["subjects"], args.task, args.offset, args.stride):
        print(args.engine, sub, ses or "no session", flush=True)
        try:
            cmd = command(args.engine, project, sub, ses, cpus, args.check)
            subprocess.run(cmd, check=True)
        except (OSError, ValueError, subprocess.CalledProcessError) as exc:
            print("Failed", sub, ses, exc, file=sys.stderr, flush=True)
            failed += 1
    return int(bool(failed))


if __name__ == "__main__":
    raise SystemExit(main())
