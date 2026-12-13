"""Recheck ApplyWarp against the frozen FSL outputs in a standard run."""
import argparse
import hashlib
import json
import statistics
import time
from pathlib import Path

import nibabel as nib
import torch

from fnit import FNIT_applywarp
from fnit.applywarp import core
from validation.standard.metrics import compare


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def run_subject(index, args):
    key = f"sub-{index:02d}"
    root = args.data / f"batch{1 + (index - 1) % 5}"
    if not root.exists():
        root = args.data
    pair = root / key / "FNIT_applywarp" / "1"
    inputs = args.data / "inputs" / key
    receipt = json.loads((pair / "record.json").read_text())
    expected = receipt["metrics"]["warped"]["reference_sha256"]
    target = pair / "native.nii"
    if (receipt["subject"] != key or receipt["status"] != "paired"
            or receipt["function"] != "FNIT_applywarp" or sha256(target) != expected):
        raise ValueError(f"{key}: reference mismatch")
    output = args.out / f"{key}.nii"
    gpu = args.device == "cuda"
    measurements = []
    hashes = set()
    for _ in range(1 + args.repeat):
        if gpu:
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        result = FNIT_applywarp(
            input=inputs / "t1.nii", reference=inputs / "mean.nii",
            warp=pair / "b0_to_bold.nii", premat=pair / "t1_to_b0.mat",
            warp_convention="relative", interpolation="trilinear",
            output_dtype="float32", device=args.device,
        )
        if gpu:
            torch.cuda.synchronize()
        sampled = time.perf_counter()
        result.save(output)
        end = time.perf_counter()
        measurements.append(dict(api_s=sampled-start, save_s=end-sampled, total_s=end-start))
        hashes.add(sha256(output))
    if len(hashes) != 1:
        raise RuntimeError(f"{key}: non-deterministic output")
    row = dict(
        subject=key, reference_sha256=expected, candidate_sha256=hashes.pop(),
        reference_s=receipt["reference_s"], first=measurements[0], repeats=measurements[1:],
        median_s=statistics.median(m["total_s"] for m in measurements[1:]),
        peak_bytes=torch.cuda.max_memory_allocated() if gpu else 0,
        valid_sha256=hashlib.sha256(result.valid_mask.tobytes()).hexdigest(),
        header_sha256=hashlib.sha256(nib.load(output).header.binaryblock).hexdigest(),
        full=compare(output, target, "image"),
        brain=compare(output, target, "image", inputs / "bold_mask.nii"),
    )
    print(key, row["median_s"], row["full"]["mae"], row["brain"]["mae"], flush=True)
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--subjects", type=int, nargs="+", default=list(range(1, 11)))
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--repeat", type=int, default=3)
    args = parser.parse_args()
    if args.repeat < 1 or min(args.subjects) < 1 or len(set(args.subjects)) != len(args.subjects):
        parser.error("use positive repeat and distinct positive subject indices")
    args.out.mkdir(parents=True, exist_ok=False)
    report = dict(
        device=torch.cuda.get_device_name() if args.device == "cuda" else "cpu",
        torch_version=torch.__version__, threads=torch.get_num_threads(),
        core_sha256=sha256(core.__file__), repeat=args.repeat,
        subjects=[run_subject(index, args) for index in args.subjects],
    )
    (args.out / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
