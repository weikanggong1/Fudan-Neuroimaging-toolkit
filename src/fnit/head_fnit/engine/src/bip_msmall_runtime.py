"""CUDA budget and isolated FNIT extension loading for MSM."""
import hashlib
import json
import os
from pathlib import Path
import torch
import fnit.msm as msm


def sha(path):
    with Path(path).open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def write(path, record):
    file = Path(path)
    file.parent.mkdir(parents=True, exist_ok=True)
    partial = file.with_suffix(file.suffix + ".partial")
    partial.write_text(json.dumps(record, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    partial.replace(file)


def configure():
    # The scientific workflow only uses FNIT's own C++ primitives.
    directory = os.environ.get("FNIT_MSM_EXTENSION")
    if directory:
        extension = Path(directory).resolve() / "_fusion_native.so"
        marker = extension.with_suffix(".sha256")
        if not marker.is_file() or marker.read_text().split()[0] != sha(extension):
            raise ValueError(f"Unverified native FNIT extension in {directory}")
        msm.__path__.append(str(extension.parent))
    from fnit.msm import _fusion_native
    if not callable(getattr(_fusion_native, "optimize", None)):
        raise ImportError("Build FNIT _fusion_native before registration")
    torch.set_num_threads(3)
    torch.cuda.set_device(0)
    gpu = torch.cuda.get_device_properties(0)
    torch.cuda.set_per_process_memory_fraction(min(.95, 7_000_000_000/gpu.total_memory), 0)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    return dict(device=gpu.name, torch=str(torch.__version__), fusion_sha256=sha(_fusion_native.__file__),
                fnit_msmall_sha256=sha(Path(msm.__file__).parent/"msmall.py"),
                native_fusion="FNIT host C++", gpu_limit_bytes=7_000_000_000,
                parallel_hemispheres=False, cpu_threads=3, tf32=True)


def solve(kind, entries, directory, config):
    options = dict(device="cuda:0", parallel=False, cpu_threads=3, config=config)
    if kind == "msmsulc":
        return msm.run_msmsulc(entries, directory, **options, qc_policy="report")
    if kind == "msmall":
        return msm.run_msmall(entries, directory, **options)
    raise ValueError(kind)
