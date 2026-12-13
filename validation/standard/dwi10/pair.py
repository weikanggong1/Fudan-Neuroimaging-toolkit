"""Run one side of TOPUP or NODDI and preserve independently verifiable receipts."""
from __future__ import annotations

import argparse
import fcntl
import os
from pathlib import Path
import shutil
import socket
import time

import nibabel as nib
import torch

from validation.standard import advanced_dwi
from validation.standard.anatomy import digest
from validation.standard.metrics import compare
from validation.standard.run import external, timed, write
from .verify import MANIFEST, binding, read, require, validate_input


def correct(runs, number, source):
    """Use the candidate's measured 52-volume fit as the common NODDI input."""
    out = runs / "fixed" / number
    fit = runs / "eddy_gpu" / number
    meta = read(fit / "metadata.json")
    trial = fit / "1"
    row = read(trial / "timing.json")
    require(meta["iterations"] == 2 and not meta["topup"] and meta["output_fov"] == "fsl_cuda",
            "Wrong EDDY protocol")
    require(binding(source, meta["inputs"]) == meta["inputs"], "Different EDDY inputs")
    for key in ("fnit.nii.gz", "fnit.eddy_rotated_bvecs"):
        require(digest(trial / key) == row["outputs"][key], "Different EDDY output")
    out.mkdir(exist_ok=False, parents=True)
    for name in ("mask.nii", "bval"):
        (out / name).symlink_to(source / name)
    nib.save(nib.load(trial / "fnit.nii.gz"), out / "corrected.nii")
    shutil.copyfile(trial / "fnit.eddy_rotated_bvecs", out / "corrected.bvec")
    write(out / "binding.json", dict(source=digest(source / "provenance.json"),
          metadata=digest(fit / "metadata.json"), timing=digest(trial / "timing.json"),
          files=binding(out, [p.name for p in out.iterdir()])))


def record(side, out, identity, command, run, pairs):
    with (out / (side + ".start")).open("x") as marker:
        marker.write(str(time.time()))
    receipt = dict(**identity, started=time.time(), affinity=sorted(os.sched_getaffinity(0)),
                   script=digest(__file__))
    if side == "reference":
        receipt["reference_s"] = external(command, out, receipt, identity["function"], 3600)
        receipt["outputs"] = {metric: digest(cpu) for metric, _, cpu, *_ in pairs}
    else:
        device = "cuda:0"
        torch.cuda.set_device(device)
        props = torch.cuda.get_device_properties(device)
        require("H200" in props.name, "This comparison requires an H200")
        torch.cuda.set_per_process_memory_fraction(min(1., 20e9 / props.total_memory), device)
        torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True
        torch.cuda.reset_peak_memory_stats(device)
        elapsed, _ = timed(run, device)
        receipt.update(fnit_s=elapsed, device=device, gpu=props.name, threads=torch.get_num_threads(),
                       gpu_uuid=str(props.uuid), allocated=torch.cuda.max_memory_allocated(device),
                       reserved=torch.cuda.max_memory_reserved(device))
        receipt["outputs"] = {metric: digest(gpu) for metric, gpu, *_ in pairs}
    receipt["ended"] = time.time()
    write(out / (side + ".json"), receipt)


def pair(out, identity, command, pairs):
    with (out / "score.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if (out / "record.json").exists():
            return
        candidate, native = out / "candidate.json", out / "reference.json"
        if not candidate.is_file() or not native.is_file():
            return
        f, g = read(candidate), read(native)
        require(all(f[k] == v == g[k] for k, v in identity.items()), "Run identity mismatch")
        require(g["command"] == list(map(str, command))
                and g["executable"] == digest(shutil.which(str(command[0]))), "Wrong command")
        data = dict(**identity, fnit_s=f["fnit_s"], reference_s=g["reference_s"], device=f["device"],
                    gpu=f["gpu"], threads=f["threads"], allocated=f["allocated"], reserved=f["reserved"],
                    metrics={}, status="paired", stage="complete", repeat=1,
                    ratio=g["reference_s"] / f["fnit_s"], candidate_receipt=digest(candidate),
                    reference_receipt=digest(native))
        for key, a, b, kind, *mask in pairs:
            require(not a.samefile(b) and digest(a) == f["outputs"][key] and digest(b) == g["outputs"][key],
                    "Outputs were changed or share the same file")
            scores = compare(a, b, kind, *mask)
            scores.update(kind=kind, candidate_sha256=f["outputs"][key], reference_sha256=g["outputs"][key],
                          candidate_file=str(a.relative_to(out)), reference_file=str(b.relative_to(out)))
            data["metrics"][key] = scores
        write(out / "record.json", data)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--case", type=int, required=True, choices=range(1, 11))
    parser.add_argument("--task", required=True, choices=("topup", "noddi", "correct"))
    parser.add_argument("--side", choices=("reference", "candidate", "score"), default="score")
    args = parser.parse_args()
    args.manifest = read(MANIFEST)
    args.previous = None
    number = str(args.case)
    subject = args.manifest["subjects"][args.case - 1]
    source = args.runs / "input" / subject
    meta = validate_input(args, args.case, source)
    require(binding(source, meta["sha256"]) == meta["sha256"]
            and nib.load(source / "dwi.nii").shape == (120, 120, 68, 52), "Changed acquisition")
    if args.task == "correct":
        return correct(args.runs, number, source)
    name = "FNIT_" + args.task
    data, names = source, ("acqparams.txt", "b0_pair.nii")
    if args.task == "noddi":
        data = args.runs / "fixed" / number
        fixed = read(data / "binding.json")
        fit = args.runs / "eddy_gpu" / number
        require(fixed["source"] == digest(source / "provenance.json")
                and fixed["metadata"] == digest(fit / "metadata.json")
                and fixed["timing"] == digest(fit / "1/timing.json")
                and binding(data, fixed["files"]) == fixed["files"], "Changed upstream EDDY fit")
        names = ("mask.nii", "corrected.nii", "bval", "corrected.bvec")
    out = args.runs / args.task / number
    out.mkdir(parents=True, exist_ok=True)
    command, run, pairs = advanced_dwi.build(name, {"extras": data}, out, "cuda:0")
    identity = dict(case=number, subject=subject, function=name, inputs=binding(data, names),
                    adapter=digest(advanced_dwi.__file__), host=socket.gethostname())
    if args.side != "score":
        record(args.side, out, identity, command, run, pairs)
    pair(out, identity, command, pairs)


if __name__ == "__main__":
    main()
