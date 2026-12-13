"""Pair verified whole-brain FNIT candidate outputs with fresh FSL GPU runs."""

import argparse
import json
import os
from pathlib import Path

from validation.bedpostx.whole_brain.prepare import digest, identity, PROTOCOLS, write
from validation.bedpostx.whole_brain.score import score
from validation.standard.gpu_reference import reserve
from validation.standard.metrics import compare
from validation.standard.tracking_gpu import run_cuda


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read(file):
    return json.loads(file.read_text())


def pair(task, case, source, paths, result):
    folder = result / task / case
    folder.mkdir(parents=True)
    root = source / case
    meta = identity(root)
    fnit = root / "fnit"
    fit = read(fnit / "receipt.json")
    cfg = fit["config"]
    require(
        meta["method"] == "synthstrip_b0"
        and meta["config"] == PROTOCOLS["single"]
        and all(cfg[k] == v for k, v in meta["config"].items())
        and fit["gpu"] == "NVIDIA H200"
        and not fit["previous_eager"]
        and 0 < fit["peak_allocated"] <= 20_000_000_000
        and fit["input_sha256"] == digest(root / "inputs.json"),
        "Mismatched H200 candidate",
    )
    for k, h in fit["outputs"].items():
        require(digest(fnit / k) == h, "Changed posterior")
    native = folder / "native"
    inputs = root / "input"
    mask = inputs / "nodif_brain_mask.nii.gz"
    rec = dict(
        subject=case,
        task=task,
        candidate_source=fit["core"],
        fit_receipt=digest(fnit / "receipt.json"),
        input_sha256=fit["input_sha256"],
    )
    if task == "bedpostx":
        rec["fnit_s"] = fit["fnit_s"]
        argv = [
            "xfibres_gpu",
            "-k",
            inputs / "data.nii.gz",
            "-m",
            mask,
            "-b",
            inputs / "bvals",
            "-r",
            inputs / "bvecs",
            f"--ld={native}",
            "--forcedir",
            "--nospat",
            "--nf=2",
            "--model=1",
            "--fudge=1.0",
            "--burnin=200",
            "--njumps=200",
            "--sampleevery=10",
            f"--seed={cfg['seed']}",
        ]
    else:
        previous = paths / case
        seed = previous / "seed.nii.gz"
        cand = previous / "fnit/fdt_paths.nii.gz"
        info = read(previous / "record.json")
        require(
            read(paths / "environment.json")["gpu"] == "NVIDIA H200"
            and info["status"] == "paired"
            and info["subject"] == case
            and info["function"] == "FNIT_probtrackx2"
            and info["fit_receipt"] == rec["fit_receipt"]
            and info["seed_sha256"] == digest(seed)
            and info["metrics"]["density"]["candidate_sha256"] == digest(cand)
            and info["seeds"] == 8
            and info["nsamples"] == 5000
            and info["nsteps"] == 2000
            and all(fit["outputs"][k] == h for k, h in info["input_sha256"].items()),
            "Mismatched tracking candidate",
        )
        rec.update(
            fnit_s=info["fnit_s"],
            candidate_receipt=digest(previous / "record.json"),
            candidate_source=read(paths / "environment.json")["source_sha256"],
        )
        mask = fnit / "nodif_brain_mask.nii.gz"
        argv = [
            "probtrackx2_gpu",
            "-s",
            fnit / "merged",
            "-m",
            mask,
            "-x",
            seed,
            f"--dir={native}",
            "--forcedir",
            "--opd",
            "-P",
            "5000",
            "-S",
            "2000",
            "--steplength=0.5",
            "--cthr=0.2",
            "--fibthresh=0.01",
            "--rseed=12345",
        ]
    try:
        print("waiting", task, case, flush=True)
        with reserve(os.environ["FNIT_GPU_INDEX"]) as slot:
            print("acquired", task, case, slot["gpu_index"], flush=True)
            rec["reference_s"] = run_cuda(argv, folder, rec, 3600, slot)
        if task == "bedpostx":
            metrics = score(fnit, native, mask, audit_native=True)
            require(metrics["nvoxels"] == fit["nvoxels"], "Incomplete mask")
        else:
            ref = native / "fdt_paths.nii"
            metrics = dict(
                density=compare(cand, ref, "image", mask),
                native_sha256=digest(ref),
                candidate_sha256=digest(cand),
                fnit_waytotal=float((previous / "fnit/waytotal").read_text()),
                native_waytotal=float((native / "waytotal").read_text()),
            )
        rec.update(
            metrics=metrics, status="paired", ratio=rec["reference_s"] / rec["fnit_s"]
        )
        write(folder / "paired.json", rec)
        print(task, case, rec["fnit_s"], rec["reference_s"], rec["ratio"], flush=True)
    except Exception as e:
        rec.update(status="failed", error=str(e))
        write(folder / "failure.json", rec)
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ["posterior", "paths", "out"]:
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--task", choices=["probtrackx2", "bedpostx"], required=True)
    parser.add_argument(
        "--cases", nargs="+", type=int, choices=range(1, 11), default=range(1, 11)
    )
    args = parser.parse_args()
    for i in args.cases:
        pair(
            args.task,
            f"sub-{i:02d}",
            args.posterior.resolve(),
            args.paths.resolve(),
            args.out.resolve(),
        )
