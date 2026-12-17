"""Two-stage native CUDA FIRST registration, for already brain-extracted T1w."""
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from fnit.flirt import TorchFLIRT
from ._resources import FILES


MANIFEST = Path(__file__).with_name("_resources.py")


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(2**20), b""):
            h.update(chunk)
    return h.hexdigest()


def check_resource(root, name):
    path = root/name
    if [path.stat().st_size, digest(path)] != FILES[name]:
        raise ValueError(f"Resource size/SHA256 mismatch for {name}")
    return path


def configure():
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    torch.cuda.set_device(0)
    torch.cuda.set_per_process_memory_fraction(
        min(1., 4_750_000_000 / torch.cuda.get_device_properties(0).total_memory), 0)
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.cuda.reset_peak_memory_stats()


def registration(image, out, resources, reuse=False):
    started = perf_counter()
    out.mkdir(exist_ok=True, parents=True)
    template = check_resource(resources, "standard/MNI152_T1_1mm_brain.nii.gz")
    subcortical = check_resource(resources, "standard/MNI152_T1_1mm_subbr_mask.nii.gz")
    key = {"input_sha256":digest(image), "code_sha256":digest(Path(__file__)),
           "manifest_sha256":digest(MANIFEST), "fnit_flirt_sha256":digest(
               Path(__import__("fnit.flirt.core",fromlist=[""]).__file__))}
    record = out/"first_registration.json"
    if reuse and record.exists():
        saved = json.loads(record.read_text())
        if saved.get("source")==key:
            return np.asarray(saved["T1_to_std"]), saved
    kwargs = dict(device="cuda:0", execution="cuda_fast", memory_budget_gb=3.8,
                  candidate_batch_size=32, dof=12, cost="corratio")
    first = TorchFLIRT(**kwargs)(str(image), str(template))
    torch.cuda.synchronize()
    t1 = perf_counter()
    second = TorchFLIRT(**kwargs, angular_search=False)(
        first.moved, str(template), refweight=str(subcortical))
    torch.cuda.synchronize()
    t2 = perf_counter()
    affine = second.matrix @ first.matrix
    if not np.isfinite(affine).all() or np.linalg.det(affine[:3, :3]) <= 0:
        raise ValueError("Invalid FIRST registration")
    np.savetxt(out/"T1_brain_to_std_sub.mat", affine, fmt="%.12g")
    qc = dict(source=key, T1_to_std=affine.tolist(), stage1=first.matrix.tolist(),
              stage2=second.matrix.tolist(), initial_seconds=t1-started,
              subcortical_seconds=t2-t1, seconds=t2-started,
              peak_bytes=torch.cuda.max_memory_allocated())
    record.write_text(json.dumps(qc, indent=2, allow_nan=False)+"\n")
    return affine, qc
