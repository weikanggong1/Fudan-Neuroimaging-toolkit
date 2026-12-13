"""Pinned FSL MMORF GPU reference. Only validation invokes the external command."""

import math
import os
from pathlib import Path
import shutil
import subprocess
import uuid

from .anatomy import digest
from .gpu_reference import observe


BINARY = "mmorf_cuda"
SHA256 = "91a0481ee0b4210d5466bb1f840aa8b1598d80a5f7436fa5d5a5c1f2ae93be06"
VERSION = "MMORF [GPU] version v1.0.1"


def executable():
    """Never invoke the FSL dispatcher, which can select a CPU implementation."""
    command = os.environ.get("FNIT_MMORF_CUDA", BINARY)
    path = shutil.which(command)
    if not path:
        raise FileNotFoundError("Set FNIT_MMORF_CUDA to the official mmorf_cuda binary")
    path = Path(path).resolve(strict=True)
    if path.name != BINARY or digest(path) != SHA256:
        raise ValueError("Expected the pinned FSL MMORF GPU 1.0.1 executable")
    return path


def gpu_id(value):
    """PyTorch returns the physical CUDA device UUID, sometimes without GPU-."""
    return "GPU-" + str(uuid.UUID(str(value).removeprefix("GPU-")))


def command(base, folder, config, threads):
    """Build the same SCG prescription for the three- and five-level schedules."""
    resolutions = tuple(config.warp_resolution_mm)
    n = len(resolutions)
    if (resolutions not in ((32, 32, 16), (32, 32, 16, 8, 4))
            or len(set(config.iterations)) != 1
            or config.scalar_weight != 1 or config.tensor_weight != 1):
        raise ValueError("Unexpected MMORF validation schedule")
    argv = [
        BINARY, "--num_threads", threads, "--img_warp_space", base / "ref/b0.nii",
        "--warp_res_init", 32, "--warp_scaling", 1, 1, *([2] * (n - 2)),
        "--lambda_reg", *config.regularization,
        "--optimiser_lowres", "SCG", "--optimiser_hires", "SCG",
        "--optimiser_max_it_lowres", config.iterations[0],
        "--optimiser_max_it_hires", config.iterations[0], "--hires", 6,
        "--use_implicit_mask", 0, "--estimate_bias", 0, "--bias_res_init", 32,
        "--lambda_bias_reg", *(["1e9"] * n),
        "--warp_out", folder / "native_warp", "--jac_det_out", folder / "native_jacobian",
    ]
    for role, filename in (("scalar", "b0.nii"), ("tensor", "tensor.nii")):
        argv.extend(["--lambda_" + role, *([1] * n)])
        for side in ("mov", "ref"):
            suffix = f"{side}_{role}"
            argv.extend([
                "--img_" + suffix, base / side / filename,
                "--aff_" + suffix, folder / "identity.mat",
                "--mask_" + suffix, "NULL",
                "--use_mask_" + suffix, *([0] * n),
                "--fwhm_" + suffix, *config.smoothing_mm,
            ])
    return list(map(str, argv))


def check_receipt(record, candidate_uuid, seconds, *, observation=None):
    """Reject CPU, unpinned, mismatched-device and incomplete measurements."""
    invocation = record.get("command", [])
    evidence = record.get("reference_observation", observation) or {}
    if (record.get("reference") != BINARY or record.get("executable") != SHA256
            or record.get("reference_version") != VERSION
            or record.get("reference_returncode") != 0
            or not record.get("reference_gpu") or not invocation
            or Path(invocation[0]).name != BINARY
            or record.get("reference_gpu_uuid") != gpu_id(candidate_uuid)
            or not math.isfinite(seconds) or seconds <= 0
            or evidence.get("gpu_uuid") != record["reference_gpu_uuid"]
            or evidence.get("pid", 0) <= 0 or evidence.get("gpu_samples", 0) < 1
            or evidence.get("sampled_process_gpu_memory_peak_mib", 0) <= 0):
        raise ValueError("Missing or incompatible MMORF GPU receipt")


def run(argv, folder, record, timeout, device):
    import torch

    if not argv or callable(argv) or argv[0] != BINARY or torch.device(device).type != "cuda":
        raise ValueError("MMORF needs a CUDA candidate and the official GPU executable")
    binary = executable()
    props = torch.cuda.get_device_properties(device)
    identifier = gpu_id(props.uuid)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=identifier, FSLOUTPUTTYPE="NIFTI")
    args = [str(binary), *map(str, argv[1:])]
    log = folder / "reference.log"
    record.update(command=args, reference=BINARY, executable=SHA256, FSLOUTPUTTYPE="NIFTI",
                  reference_gpu=props.name, reference_gpu_uuid=identifier)
    torch.cuda.synchronize(device)
    torch.cuda.empty_cache()
    # The caller owns the card lock. Sample this process, not all resident jobs.
    evidence = {"gpu_uuid": identifier}
    record["reference_observation"] = evidence
    with log.open("x") as stream:
        code = observe(args, folder, env, stream, evidence, timeout=timeout)
    record["reference_returncode"] = code
    if code:
        raise subprocess.CalledProcessError(code, args)
    elapsed = evidence["seconds"]
    with log.open(errors="replace") as stream:
        if not any(line.startswith(VERSION + " ") or line.strip() == VERSION for line in stream):
            raise ValueError("Missing MMORF GPU version banner")
    record.update(reference_version=VERSION, reference_log_sha256=digest(log))
    check_receipt(record, props.uuid, elapsed)
    return elapsed
