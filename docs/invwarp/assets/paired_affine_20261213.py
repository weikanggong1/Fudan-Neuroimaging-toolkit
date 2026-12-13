"""Interleave two InvWarp implementations on real standard-run affine fields.

Use a trusted checkout of 760d6eea for --baseline and the candidate on
PYTHONPATH. Shared helpers are imported from the candidate in both cases.
No external programs run here. The stored FSL output is used only for scoring.
"""

import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
from statistics import median
import time


BASE_SHA = "b3f48e5a7fd4156b9f8cd9d0094b5299ed95c77b59b5636faeda0f522df34adc"


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def report(rows, source_hashes, torch_version):
    cases = []
    for row in rows:
        if row["mode"] != "affine":
            continue
        case = {key: row[key] for key in (
            "case", "reference_sha256", "warp_sha256", "native_sha256", "native_s")}
        for name in ("old", "new"):
            run = row[name]
            case[name] = {key: run[key] for key in ("output_sha256", "qc")}
            case[name].update(api_s=run["api"], total_s=run["total"],
                              seconds=median(run["total"][1:]),
                              mean_mm=run["mean"], p99_mm=run["p99"])
        case["old_over_new"] = case["old"]["seconds"] / case["new"]["seconds"]
        cases.append(case)
    return {
        "dataset": "OpenNeuro ds000114 v1.0.2, ses-test, BOLD to b0 header geometry",
        "protocol": (
            "Within one Python process, alternate the two implementations in each "
            "case. Use one initial call and three further calls per implementation. "
            "Seconds include CUDA synchronization, input reading, and QC. Total "
            "seconds include uncompressed NIfTI saving. Compare subject medians "
            "excluding the initial call. FSL files and times come from the standard "
            "run, not from the separate paired FSL remeasurement."
        ),
        "baseline": "760d6eea8b92750520e550832e6e720bbfbde445",
        "baseline_invwarp_sha256": BASE_SHA,
        "candidate_sources_sha256": source_hashes,
        "torch": torch_version,
        "summary": {
            "n": len(cases),
            "old_s": median(case["old"]["seconds"] for case in cases),
            "new_s": median(case["new"]["seconds"] for case in cases),
            "old_over_new": median(case["old_over_new"] for case in cases),
        },
        "cases": cases,
    }


def run():
    import nibabel as nib
    import numpy as np
    import torch
    from fnit.applywarp import core as applywarp
    from fnit.convertwarp import core as convertwarp
    from fnit.invwarp import core as invwarp

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="standard run or batch root")
    parser.add_argument("--baseline", type=Path, required=True, help="trusted old checkout root")
    parser.add_argument("--out", type=Path, required=True, help="new output directory")
    parser.add_argument("--subjects", nargs="+", type=int, choices=range(1, 11),
                        default=list(range(1, 11)), help="one-based subject numbers")
    args = parser.parse_args()
    if len(set(args.subjects)) != len(args.subjects):
        parser.error("duplicate subject number")
    original = args.baseline / "src/fnit/invwarp/core.py"
    if sha(original) != BASE_SHA:
        parser.error("the baseline InvWarp core does not match 760d6eea")
    spec = importlib.util.spec_from_file_location("fnit.invwarp.frozen", original)
    old = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(old)
    sources = {name: sha(module.__file__) for name, module in (
        ("invwarp", invwarp), ("convertwarp", convertwarp), ("applywarp", applywarp))}
    props = torch.cuda.get_device_properties(0)
    torch.cuda.set_per_process_memory_fraction(min(1.0, 20e9 / props.total_memory))
    args.out.mkdir(parents=True, exist_ok=False)
    rows = []
    for number in args.subjects:
        subject = f"sub-{number:02d}"
        root = args.data if (args.data / subject).is_dir() else (
            args.data / f"batch{(number - 1) % 5 + 1}")
        folder = root / subject / "FNIT_invwarp/1"
        reference = args.data / "inputs" / subject / "b0.nii"
        warp, native = folder / "b0_to_bold.nii", folder / "native.nii"
        receipt = json.loads((folder / "record.json").read_text())
        if (receipt["subject"] != subject or receipt["function"] != "FNIT_invwarp"
                or receipt["metrics"]["displacement_mm"]["reference_sha256"] != sha(native)):
            raise ValueError(f"reference mismatch for {subject}")
        expected = nib.load(native)
        truth = expected.get_fdata()
        row = dict(case=number, mode="affine", reference_sha256=sha(reference),
                   warp_sha256=sha(warp), native_sha256=sha(native), native_s=receipt["reference_s"])
        for repeat in range(4):
            order = [("old", old.TorchInvWarp), ("new", invwarp.TorchInvWarp)]
            if (number + repeat) % 2:
                order.reverse()
            for label, implementation in order:
                path = args.out / f"{subject}-{label}.nii"
                torch.cuda.synchronize()
                start = time.perf_counter()
                result = implementation("cuda:0")(reference, warp, warp_convention="relative")
                torch.cuda.synchronize()
                split = time.perf_counter()
                result.save(path)
                torch.cuda.synchronize()
                end = time.perf_counter()
                record = row.setdefault(label, {"api": [], "total": []})
                record["api"].append(split - start)
                record["total"].append(end - start)
                if repeat == 3:
                    image = nib.load(path)
                    data = image.get_fdata()
                    if (data.shape != truth.shape or not np.isfinite(data).all()
                            or not np.allclose(image.affine, expected.affine, rtol=0, atol=1e-3)):
                        raise ValueError(f"invalid output for {subject}, {label}")
                    distance = np.linalg.norm(data - truth, axis=3)
                    record.update(output_sha256=sha(path), mean=float(distance.mean()),
                                  p99=float(np.percentile(distance, 99)), qc=result.qc)
        rows.append(row)
    result = report(rows, sources, torch.__version__)
    result.update(gpu=props.name, threads=torch.get_num_threads())
    (args.out / "report.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(result["summary"])


if __name__ == "__main__":
    run()
