"""Run fixed FSL reference commands on prepared FNIT standard inputs.

The executable names, flags, inputs and output names are defined here, never
taken from a stored command. The previous record supplies provenance only.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
from time import perf_counter


TASKS = {"inv": "FNIT_invwarp", "fast": "FNIT_fslfast"}
FAST_KEYS = ("seg", "pveseg", "pve_0", "pve_1", "pve_2", "mixeltype", "restore", "bias")


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def batch(number):
    return f"batch{(number - 1) % 5 + 1}"


def flat_view(args):
    """Create a fresh symlink tree for a flat standard.run or suite/standard run."""
    view = args.flat_view
    view.mkdir(parents=True, exist_ok=False)
    for number in args.subjects:
        subject = f"sub-{number:02d}"
        source = (args.data / subject).resolve(strict=True)
        group = view / batch(number)
        group.mkdir(exist_ok=True)
        (group / subject).symlink_to(source, target_is_directory=True)
    if "inv" in args.task:
        cache = (args.inputs or args.data / "inputs").resolve(strict=True)
        (view / "inputs").symlink_to(cache, target_is_directory=True)
    return view


def specification(task, base, b0, folder):
    """Mirror validation.standard.tasks and validation.standard.registration."""
    prefix = folder / "native"
    if task == "fast":
        brain = base / "brain.nii"
        argv = ["fast", "-t", "1", "-n", "3", "-B", "-b", "-o", str(prefix), str(brain)]
        return argv, (brain,), {k: f"native_{k}.nii" for k in FAST_KEYS}
    if task == "inv":
        warp = base / "b0_to_bold.nii"
        argv = ["invwarp", f"--ref={b0}", f"--out={prefix}.nii", "--rel", f"--warp={warp}"]
        return argv, (b0, warp), {"displacement_mm": "native.nii"}
    raise ValueError("Unsupported reference task")


def run_case(data, out, number, task, timeout):
    subject = f"sub-{number:02d}"
    name = TASKS[task]
    base = data / batch(number) / subject / name / "1"
    b0 = data / "inputs" / subject / "b0.nii"
    folder = out / subject / name
    argv, sources, outputs = specification(task, base, b0, folder)
    binary = shutil.which(argv[0])
    if not binary:
        raise FileNotFoundError(argv[0])
    binary = Path(binary).absolute()
    executable = digest(binary)
    previous = json.loads((base / "record.json").read_text())
    if (previous["subject"] != subject or previous["function"] != name
            or previous["repeat"] != 1 or previous["status"] != "paired"
            or previous["executable"] != executable or previous["reference"] != argv[0]
            or previous["FSLOUTPUTTYPE"] != "NIFTI"
            or set(previous["metrics"]) != set(outputs)):
        raise ValueError(f"Previous reference does not match {subject} {name}")
    old_hashes = {}
    for key, filename in outputs.items():
        item = previous["metrics"][key]
        if item["reference_file"] != filename or digest(base / filename) != item["reference_sha256"]:
            raise ValueError(f"Previous output changed for {subject} {name} {key}")
        old_hashes[filename] = item["reference_sha256"]

    inputs = {p.name: digest(p) for p in sources}
    folder.mkdir(parents=True, exist_ok=False)
    env = dict(os.environ, FSLOUTPUTTYPE="NIFTI", CUDA_VISIBLE_DEVICES="")
    with (folder / "stdout.log").open("xb") as stream:
        start = perf_counter()
        run = subprocess.run([str(binary), *argv[1:]], cwd=folder, env=env, stdout=stream,
                             stderr=subprocess.STDOUT, check=True, timeout=timeout)
        seconds = perf_counter() - start
    if any(digest(p) != inputs[p.name] for p in sources):
        raise ValueError(f"Input changed during reference run for {subject} {name}")
    digests = {}
    for filename in outputs.values():
        image = folder / filename
        if image.is_symlink() or not image.is_file() or image.stat().st_size == 0:
            raise ValueError(f"Missing or invalid reference output for {subject} {name}")
        digests[filename] = digest(image)
    receipt = dict(seconds=seconds, argv=argv, executable=executable, inputs=inputs,
                   outputs=digests, identical=digests == old_hashes, returncode=run.returncode)
    partial = folder / "receipt.partial"
    partial.write_text(json.dumps(receipt, indent=2, allow_nan=False) + "\n")
    partial.replace(folder / "receipt.json")
    print(subject, name, f"{seconds:.6f} s", f"identical={receipt['identical']}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path, help="Prepared run root, not raw BIDS")
    parser.add_argument("--reference", required=True, type=Path, help="New reference directory")
    parser.add_argument("--flat-view", type=Path, help="New batch view for a flat standard run")
    parser.add_argument("--inputs", type=Path, help="External cache for --flat-view if applicable")
    parser.add_argument("--task", nargs="+", choices=TASKS, default=list(TASKS))
    parser.add_argument("--subjects", nargs="+", type=int, choices=range(1, 11), default=list(range(1, 11)))
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--timeout", type=int, default=900, help="Seconds per reference process")
    args = parser.parse_args()
    if args.timeout <= 0 or args.jobs <= 0:
        parser.error("--timeout and --jobs must be positive")
    if len(args.task) != len(set(args.task)) or len(args.subjects) != len(set(args.subjects)):
        parser.error("Duplicate subjects or tasks")
    if args.inputs and not args.flat_view:
        parser.error("--inputs requires --flat-view")
    args.data = args.data.resolve(strict=True)
    if args.reference.exists() or args.reference.is_symlink():
        raise FileExistsError(args.reference)
    if args.flat_view:
        if args.flat_view.resolve() == args.reference.resolve():
            parser.error("Use distinct reference and flat-view directories")
        args.flat_view = args.flat_view.absolute()
        data = flat_view(args)
    else:
        data = args.data
    out = args.reference.absolute()
    out.mkdir(parents=True, exist_ok=False)
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        jobs = [pool.submit(run_case, data, out, n, task, args.timeout)
                for n in args.subjects for task in args.task]
        for job in jobs:
            job.result()
    print(f"Completed {len(jobs)} reference calls.")


if __name__ == "__main__":
    main()
