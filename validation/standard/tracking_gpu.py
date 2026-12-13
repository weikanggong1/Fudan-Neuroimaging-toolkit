"""Validation-only GPU references. FSL 2603.0 FDT and 2602.0 PTX2."""

import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import time

import nibabel as nib
import numpy as np

from .gpu_reference import observe
from .short_gpu import observe_short

BINARIES = {
    "xfibres_gpu": "bb255b3fccf82f2ad46ba15011dcfedf06b400a3d145bb4952e5f3fadd0c1944",
    "probtrackx2_gpu": "4c39b7faa10d9370bbe4842fe5a50b3eb4c084a7bd02c7beb807a584feb2ba65",
}


def run_cuda(argv, folder, record, timeout, slot=None):
    """Caller holds the card lock. Time the native command including input/output."""
    argv = list(map(str, argv))
    binary = shutil.which(argv[0])
    if not binary or argv[0] not in BINARIES:
        raise FileNotFoundError(f"Expected an FSL CUDA binary, got {argv[0]}")
    sha = hashlib.sha256(Path(binary).read_bytes()).hexdigest()
    if sha != BINARIES[argv[0]]:
        raise ValueError("Unexpected FSL GPU build")
    if slot is None:
        import torch

        props = torch.cuda.get_device_properties(record["device"])
        slot = dict(
            gpu_name=props.name, gpu_uuid="GPU-" + str(props.uuid).removeprefix("GPU-")
        )
    device = dict(slot)
    env = dict(
        os.environ, FSLOUTPUTTYPE="NIFTI", CUDA_VISIBLE_DEVICES=device["gpu_uuid"]
    )
    record.update(
        command=argv,
        reference=argv[0],
        executable=sha,
        reference_device="cuda",
        reference_gpu=device,
        FSLOUTPUTTYPE="NIFTI",
    )
    with (folder / "reference.log").open("w") as log:
        if argv[0] == "probtrackx2_gpu":
            code = observe_short(argv, folder, env, log, device, timeout=timeout)
            if code:
                raise subprocess.CalledProcessError(code, argv)
            return device["seconds"]
        return _bedpostx(argv, folder, env, log, device, timeout)


def _bedpostx(argv, folder, env, log, device, timeout):
    # One input partition, one GPU. The two CPU utilities are part of FSL's
    # bedpostx_gpu interface. They neither fit a model nor use a cluster queue.
    root = Path(argv[argv.index("-k") + 1]).parent
    output = Path(next(a[5:] for a in argv if a.startswith("--ld=")))
    opts = [a for a in argv if a.startswith("--") and not a.startswith("--ld=")]
    if "--forcedir" not in opts or not root.is_absolute() or not output.is_absolute():
        raise ValueError("Use absolute paths and --forcedir")
    n = int(np.count_nonzero(nib.load(root / "nodif_brain_mask.nii.gz").dataobj))
    if n < 1:
        raise ValueError("Empty fitting mask")
    start = time.perf_counter()
    output.mkdir()
    (output / "diff_parts").mkdir()
    (output / "logs/monitor").mkdir(parents=True)
    for key in ("bvals", "bvecs"):
        shutil.copyfile(root / key, output / key)
    # Use a unique subject prefix without writing to the source directory.
    subject = folder / "subject"
    subject.symlink_to(root, target_is_directory=True)
    (folder / "subject.bedpostX").symlink_to(output, target_is_directory=True)
    mask = output / "nodif_brain_mask"
    bvals, bvecs = output / "bvals", output / "bvecs"
    common = ["-b", bvals, "-r", bvecs]
    split = [
        "split_parts_gpu",
        root / "data",
        root / "nodif_brain_mask",
        bvals,
        bvecs,
        "NULL",
        "0",
        "1",
        output,
    ]
    gpu = [
        argv[0],
        f"--data={output}/data_0",
        f"--mask={mask}",
        *common,
        f"--logdir={output}/diff_parts/data_part_0000",
        *opts,
        subject,
        "0",
        "1",
        str(n),
    ]
    merge = [
        "merge_parts_gpu",
        f"--data={root}/data",
        f"--mask={mask}",
        *common,
        f"--logdir={output}/diff_parts",
        *opts,
        str(n),
        "1",
        subject,
    ]
    device["commands"] = [list(map(str, cmd)) for cmd in (split, gpu, merge)]

    def run(cmd):
        subprocess.run(
            cmd,
            cwd=folder,
            env=env,
            stdout=log,
            stderr=subprocess.STDOUT,
            timeout=timeout,
            check=True,
        )

    run(["fslmaths", root / "nodif_brain_mask", mask])
    run(split)
    device["prepare_s"] = time.perf_counter() - start
    code = observe(gpu, folder, env, log, device, timeout=timeout)
    if code:
        raise subprocess.CalledProcessError(code, gpu)
    after = time.perf_counter()
    run(merge)
    fibres = int(next(a.split("=")[1] for a in opts if a.startswith("--nf=")))
    for i in range(1, fibres + 1):
        run(
            [
                "fslmaths",
                output / f"merged_f{i}samples",
                "-Tmean",
                output / f"mean_f{i}samples",
            ]
        )
        run(
            [
                "make_dyadic_vectors",
                output / f"merged_th{i}samples",
                output / f"merged_ph{i}samples",
                mask,
                output / f"dyads{i}",
            ]
        )
    device["merge_s"] = time.perf_counter() - after
    return time.perf_counter() - start


def verify_gpu(row):
    expected = {"FNIT_bedpostx": "xfibres_gpu", "FNIT_probtrackx2": "probtrackx2_gpu"}[
        row["function"]
    ]
    gpu = row.get("reference_gpu", {})
    if not (
        row.get("reference") == expected
        and row.get("executable") == BINARIES[expected]
        and row.get("reference_device") == "cuda"
        and gpu.get("returncode") == 0
        and gpu.get("gpu_samples", 0) > 0
        and gpu.get("sampled_process_gpu_memory_peak_mib", 0) > 0
        and gpu.get("gpu_uuid") == "GPU-" + row["gpu_uuid"].removeprefix("GPU-")
        and 0 < gpu["seconds"] <= row["reference_s"]
    ):
        raise ValueError("Missing or inconsistent official CUDA tracking receipt")
