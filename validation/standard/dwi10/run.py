"""One or more matched ds003138 benchmarks on an H200 host with direct EDDY-CUDA and CPU references."""
from __future__ import annotations

import argparse
import fcntl
import os
from pathlib import Path
import subprocess
import sys
import time

from .verify import MANIFEST, read, selection_options, validate_selection

MODULE = "validation.standard.dwi10."
EDDY = "validation.eddy.optimizations.20261213_h200."


def child(module, options, threads, gpu=None):
    cmd = [sys.executable, "-u", "-m", module, *map(str, options)]
    env = dict(os.environ, FSLOUTPUTTYPE="NIFTI_GZ", CUDA_VISIBLE_DEVICES="",
               OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS=str(threads),
               MKL_NUM_THREADS=str(threads), NUMBA_NUM_THREADS=str(threads),
               FSL_NUM_THREADS=str(threads))
    if gpu is None:
        subprocess.run(cmd, check=True, env=env)
        return
    with Path(f"/tmp/fnit-gpu-{gpu}.lock").open("a") as lock:
        for _ in range(300):
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                time.sleep(4)
                continue
            report = subprocess.check_output(["nvidia-smi", "-i", str(gpu),
                    "--query-gpu=name,utilization.gpu,memory.free", "--format=csv,noheader,nounits"],
                    text=True)
            name, busy, free = report.strip().split(",")
            if "H200" not in name:
                raise ValueError("Select an H200 by its physical GPU index")
            if int(busy) < 24 and int(free) > 32000:
                time.sleep(1)
                util = subprocess.check_output(["nvidia-smi", "-i", str(gpu),
                       "--query-gpu=utilization.gpu", "--format=csv,noheader,nounits"], text=True)
                if int(util) < 24:
                    env["CUDA_VISIBLE_DEVICES"] = str(gpu)
                    subprocess.run(cmd, check=True, env=env)
                    return
            fcntl.flock(lock, fcntl.LOCK_UN)
            time.sleep(4)
    raise TimeoutError(f"GPU {gpu} stayed busy")


def execute(args, case):
    root = args.runs
    i = str(case)
    source = root / "input" / read(MANIFEST)["subjects"][case - 1]
    if not (source / "provenance.json").is_file():
        child("validation.standard.prepare_advanced_dwi",
              ["--case", i, "--cache", root / "raw", "--out", root / "input"], 2)
    base = ["--runs", root, "--case", i]

    def both(task):
        folder = root / task / i
        if not (folder / "candidate.json").is_file():
            child(MODULE + "pair", [*base, "--task", task, "--side", "candidate"], 2, args.gpu)
        if not (folder / "reference.json").is_file():
            child(MODULE + "pair", [*base, "--task", task, "--side", "reference"], 4)
        if not (folder / "record.json").is_file():
            child(MODULE + "pair", [*base, "--task", task], 2)

    if "topup" in args.tasks:
        both("topup")
    if "eddy" in args.tasks or "noddi" in args.tasks:
        fit = root / "eddy_gpu" / i
        if not (fit / "1/timing.json").is_file():
            child(EDDY + "measure", ["--data", source, "--out", fit, "--profile"], 2, args.gpu)
    if "noddi" in args.tasks:
        if not (root / "fixed" / i / "binding.json").is_file():
            child(MODULE + "pair", [*base, "--task", "correct"], 2)
        both("noddi")
    if "eddy" in args.tasks:
        ref = root / "eddy_cuda" / i
        if not (ref / "reference.json").is_file():
            child(EDDY + "reference", ["--data", source, "--out", ref], 1, args.gpu)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True, help="New summary directory")
    parser.add_argument("--gpu", type=int, required=True, help="Physical H200 index")
    selection_options(parser)
    args = parser.parse_args()
    validate_selection(args, parser)
    if args.gpu < 0 or args.out.exists():
        parser.error("Use a nonnegative physical GPU index and a new summary directory")
    args.runs = args.runs.resolve()
    args.runs.mkdir(parents=True, exist_ok=True)
    for case in args.cases:
        execute(args, case)
    child(MODULE + "verify", ["--runs", args.runs, "--out", args.out, "--cases", *args.cases,
                              "--tasks", *args.tasks], 2)


if __name__ == "__main__":
    main()
