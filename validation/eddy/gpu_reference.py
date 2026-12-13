"""Timed, attested FSL EDDY-CUDA subprocess for independent validation only."""
from __future__ import annotations

import os
from pathlib import Path
import shutil
import subprocess
import threading
import time

from validation.standard.anatomy import digest

# FSL public/linux-64/fsl-eddy-cuda-2602.0-h1a432fe_2.conda, info/paths.json.
CUDA_SHA256 = "7776ee201ef3a9827b5ccb5c8b70159b26faef9605d179791390075735d6b29b"
CUDA_PACKAGE = "fsl-eddy-cuda-2602.0-h1a432fe_2.conda"
CUDA_PACKAGE_SHA256 = "578ab128353f240284a726323b41197a6908e6f3ffbf1fb055f58455e81e20d3"


def _query(gpu, fields):
    report = subprocess.check_output(
        ["nvidia-smi", "-i", gpu, "--query-" + fields, "--format=csv,noheader,nounits"],
        text=True, timeout=10,
    )
    return [[item.strip() for item in line.split(",")] for line in report.splitlines()]


def check_device(record):
    """Require evidence of the direct binary using device memory on the selected GPU."""
    gpu = record.get("gpu") or {}
    if not (record.get("reference") == "eddy_cuda"
            and record.get("executable") == CUDA_SHA256
            and record.get("FSLOUTPUTTYPE") == "NIFTI"
            and record.get("command", [])[:2] == ["eddy_cuda", "diffusion"]
            and str(gpu.get("uuid", "")).startswith("GPU-")
            and gpu.get("name") and gpu.get("samples", 0) > 0
            and gpu.get("peak_mib", 0) > 0):
        raise ValueError("Missing or mismatched EDDY-CUDA binary/device receipt")


def run_cuda(argv, folder, record, timeout):
    """Run on one already reserved device. Never use FSL's auto-selecting wrapper."""
    argv = list(map(str, argv))
    if argv[:2] != ["eddy_cuda", "diffusion"]:
        raise ValueError("Expected the direct eddy_cuda diffusion command")
    binary = shutil.which("eddy_cuda")
    if not binary or digest(binary) != CUDA_SHA256:
        raise ValueError("Put the verified " + CUDA_PACKAGE + " bin directory on PATH")
    gpu = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    if not gpu.isdecimal():
        raise ValueError("Set CUDA_VISIBLE_DEVICES to one reserved physical GPU index")
    (uuid, name), = _query(gpu, "gpu=uuid,name")
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=uuid, FSLOUTPUTTYPE="NIFTI")
    evidence = dict(uuid=uuid, name=name, index=int(gpu), samples=0, peak_mib=0)
    record.update(command=argv, executable=CUDA_SHA256, reference="eddy_cuda",
                  FSLOUTPUTTYPE="NIFTI", gpu=evidence)
    stop = threading.Event()

    def monitor(pid):
        # Do not log other users' GPU processes. Ignore unrelated allocations.
        while not stop.wait(0.4):
            try:
                rows = _query(gpu, "compute-apps=pid,used_gpu_memory")
            except (OSError, subprocess.SubprocessError):
                continue
            for owner, used in rows:
                if owner == str(pid) and used.isdecimal() and int(used) > 0:
                    evidence["samples"] += 1
                    evidence["peak_mib"] = max(evidence["peak_mib"], int(used))

    with (Path(folder) / "reference.log").open("x") as stream:
        start = time.perf_counter()
        with subprocess.Popen(argv, executable=str(Path(binary).resolve()), cwd=folder,
                              env=env, stdout=stream, stderr=subprocess.STDOUT) as proc:
            watcher = threading.Thread(target=monitor, args=(proc.pid,), daemon=True)
            watcher.start()
            try:
                result = proc.wait(timeout=timeout)
                elapsed = time.perf_counter() - start
                if result:
                    raise subprocess.CalledProcessError(result, argv)
            finally:
                if proc.poll() is None:
                    proc.kill()
                    proc.wait()
                stop.set()
                watcher.join()
    check_device(record)
    return elapsed
