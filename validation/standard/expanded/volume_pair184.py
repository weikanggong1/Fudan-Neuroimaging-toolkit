"""Verify a native 184-frame run against the frozen matching FNIT subject."""

import argparse
import json
import math
from pathlib import Path

import nibabel as nib
import numpy as np
from .volume_native184 import sha, write


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def same_grid(a, b):
    require(
        a.shape[:3] == b.shape[:3]
        and np.allclose(a.affine, b.affine, rtol=0, atol=1e-4),
        "Different physical grids",
    )


def metric(a, b, mask):
    same_grid(a, b)
    same_grid(a, mask)
    require(
        a.shape == b.shape and a.ndim == 4 and a.shape[3] == 184, "Frame count mismatch"
    )
    roi = mask.get_fdata(dtype=np.float32)
    require(np.isfinite(roi).all() and np.any(roi > 0), "Missing reference support")
    x = a.get_fdata(dtype=np.float32)
    y = b.get_fdata(dtype=np.float32)
    require(np.isfinite(x).all() and np.isfinite(y).all(), "Nonfinite values")
    idx = roi > 0
    x = x[idx].astype(np.float64)
    y = y[idx].astype(np.float64)
    mae = np.abs(x - y).mean()
    x -= x.mean(axis=1, keepdims=True)
    y -= y.mean(axis=1, keepdims=True)
    norm = np.linalg.norm(x, axis=1) * np.linalg.norm(y, axis=1)
    valid = norm > 0
    require(valid.any(), "No valid voxel time courses")
    corr = np.einsum("ij,ij->i", x, y)[valid] / norm[valid]
    return dict(
        roi=int(len(x)),
        valid=int(valid.sum()),
        constant=int((~valid).sum()),
        mean_r=float(corr.mean()),
        median_r=float(np.median(corr)),
        mae=float(mae),
    )


def score(reference, candidate, subject):
    root = reference / subject
    native = json.loads((root / "reference.json").read_text())
    folder = candidate / subject
    record = json.loads((folder / "candidate.json").read_text())
    require(native["subject"] == record["subject"] == subject, "Wrong subject")
    env = json.loads((candidate / "environment.json").read_text())
    require(
        env["gpu"] == "NVIDIA H200" and subject in env["subjects"],
        "Candidate device or cohort mismatch",
    )
    resources = {**native["inputs"], **native["scripts"]}
    require(
        len(env["assets"]) == 3
        and all(resources.get(k) == v for k, v in env["assets"].items()),
        "Template, mask or weight mismatch",
    )
    require(
        set(native["steps"])
        == {
            "bold_reference_mcflirt",
            "epi_strip",
            "t1_strip",
            "fast",
            "feat",
            "registration",
            "denoise",
            "clean_mni",
            "preproc_mni",
        },
        "Incomplete independent workflow",
    )
    require(
        math.isfinite(native["reference_s"])
        and native["reference_s"] > 0
        and math.isfinite(record["fnit_s"])
        and record["fnit_s"] > 0,
        "Invalid measurement",
    )
    require(
        set(native["outputs"])
        == {
            "aroma/filtered_func_data_aroma.nii.gz",
            "clean_mni.nii.gz",
            "preproc_mni.nii.gz",
            "reg/brain_MNI152_2mm.nii.gz",
        },
        "Incomplete native output checks",
    )
    require(
        native["frames"] == record["frames"] == 184
        and native["tr"] == 2.5
        and native["dim"] == 10,
        "Protocol mismatch",
    )
    require(
        len(record["inputs"]) == 3
        and all(native["inputs"][k] == v for k, v in record["inputs"].items()),
        "Input mismatch",
    )
    require(
        record["device"].startswith("cuda") and 0 < record["allocated"] <= 20e9,
        "FNIT device mismatch",
    )
    require(
        set(native["gpu"]) == {"epi_strip", "t1_strip"}, "Missing original GPU steps"
    )
    for e in native["gpu"].values():
        require(
            e["gpu_name"] == "NVIDIA H200"
            and e["gpu_samples"] > 0
            and e["sampled_process_gpu_memory_peak_mib"] > 0
            and e["returncode"] == 0,
            "Missing native device evidence",
        )
    require(
        all(
            v["exit"] == 0 and math.isfinite(v["seconds"]) and v["seconds"] > 0
            for v in native["steps"].values()
        ),
        "Stage error",
    )
    for k, h in native["outputs"].items():
        require(sha(root / k) == h, "Changed native output")

    def find(key, suffix):
        (x,) = folder.rglob(suffix)
        require(sha(x) == record["outputs"][key], "Changed FNIT output")
        return nib.load(x)

    mask = nib.load(root / "reg/brain_MNI152_2mm.nii.gz")
    candidate_mask = find("mask_mni", "*space-MNI*desc-brain_mask.nii.gz")
    same_grid(mask, candidate_mask)
    a = mask.get_fdata() > 0
    b = candidate_mask.get_fdata() > 0
    stats = {"mask_dice": float(2 * np.logical_and(a, b).sum() / (a.sum() + b.sum()))}
    for key, path, pattern, roi in [
        (
            "clean_native",
            "aroma/filtered_func_data_aroma.nii.gz",
            "*space-boldref_desc-clean_bold.nii.gz",
            nib.load(root / "masks/epi_mask.nii.gz"),
        ),
        ("clean_mni", "clean_mni.nii.gz", "*space-MNI*desc-clean_bold.nii.gz", mask),
        (
            "preproc_mni",
            "preproc_mni.nii.gz",
            "*space-MNI*desc-preproc_bold.nii.gz",
            mask,
        ),
    ]:
        stats[key] = metric(nib.load(root / path), find(key, pattern), roi)
    paired = root / "paired.json"
    require(not paired.exists(), "A score already exists")
    write(
        paired,
        dict(
            subject=subject,
            fnit_s=record["fnit_s"],
            reference_s=native["reference_s"],
            queue_s=native["queue_s"],
            scope=native["scope"],
            metrics=stats,
            reference_receipt=sha(root / "reference.json"),
            candidate_receipt=sha(folder / "candidate.json"),
            scorer=sha(__file__),
        ),
    )
    print(subject, stats, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--candidate", type=Path, required=True)
    p.add_argument("--reference", type=Path, required=True)
    p.add_argument(
        "--subject", required=True, choices=[f"sub-{i:02d}" for i in range(1, 11)]
    )
    score(**vars(p.parse_args()))
