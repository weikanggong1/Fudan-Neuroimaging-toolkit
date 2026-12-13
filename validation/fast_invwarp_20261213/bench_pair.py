"""One FNIT checkout, one fresh output directory, independent FSL receipts.

Run in separate processes for the old and new source trees. Use --defer-score
on the GPU and then --score-only in a CPU process, or omit both for one run.
No reference software is loaded into either process.
"""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import platform
from statistics import median
from time import perf_counter

import nibabel as nib
import numpy as np

from validation.standard.metrics import compare
from validation.standard.warp_checks import inverse, summarize as warp_summary

API = {"fast": "FNIT_fslfast", "inv": "FNIT_invwarp"}
FAST = {"seg": "hard_segmentation", "pveseg": "pve_segmentation",
        "pve_0": "pve_csf", "pve_1": "pve_gm", "pve_2": "pve_wm",
        "mixeltype": "mixel_type", "restore": "restored", "bias": "bias_field"}


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def store(path, record):
    partial = path.with_suffix(".partial")
    partial.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")
    partial.replace(path)


def source_digest(package):
    root = Path(package.__file__).resolve().parent
    h = hashlib.sha256()
    for p in sorted(root.rglob("*.py")):
        h.update(str(p.relative_to(root)).encode() + b"\0" + sha(p).encode())
    return h.hexdigest()


def bind(args, number):
    subject = f"sub-{number:02d}"
    name = API[args.task]
    base = args.data / f"batch{(number-1)%5+1}" / subject / name / "1"
    ref = args.reference / subject / name
    dest = args.out / subject
    if args.task == "fast":
        paths = {"brain": base / "brain.nii"}
        files = {key: f"_{key}.nii" for key in FAST}
    else:
        paths = {"warp": base / "b0_to_bold.nii", "reference": args.data / "inputs" / subject / "b0.nii"}
        files = {"displacement_mm": ".nii"}
    rec = json.loads((ref / "receipt.json").read_text())
    original = json.loads((base / "record.json").read_text())
    inputs = {p.name: sha(p) for p in paths.values()}
    outputs = {"native" + suffix: sha(ref / ("native" + suffix)) for suffix in files.values()}
    if (rec["returncode"] != 0 or rec["inputs"] != inputs or rec["outputs"] != outputs
            or not math.isfinite(rec["seconds"]) or rec["seconds"] <= 0
            or original["subject"] != subject or original["function"] != name
            or original["status"] != "paired" or rec["executable"] != original["executable"]
            or Path(rec["argv"][0]).name != ("fast" if args.task == "fast" else "invwarp")):
        raise ValueError(f"Invalid input, software or output binding for case {number}")
    ref_info = dict(inputs=inputs, outputs=outputs, executable=rec["executable"],
                    seconds=rec["seconds"], matches_previous=rec["identical"],
                    receipt_sha256=sha(ref / "receipt.json"))
    return dest, ref, paths, files, ref_info


def measure(args, number, torch, fnit):
    dest, _, paths, files, ref_info = bind(args, number)
    dest.mkdir()
    fn = getattr(fnit, API[args.task])
    images = {k: dest / ("fnit" + suffix) for k, suffix in files.items()}
    cuda = args.device.startswith("cuda")

    def sync():
        if cuda:
            torch.cuda.synchronize(args.device)

    records = []
    for trial in range(args.repeat + 1):
        if cuda:
            torch.cuda.reset_peak_memory_stats(args.device)
        sync()
        start = perf_counter()
        if args.task == "fast":
            result = fn(device=args.device)(paths["brain"])
        else:
            result = fn(**paths, device=args.device, warp_convention="relative",
                        output_convention="relative", iterations=30, tolerance_mm=0.01)
        sync()
        split = perf_counter()
        if args.task == "fast":
            for key, attr in FAST.items():
                nib.save(getattr(result, attr), images[key])
        else:
            result.save(images["displacement_mm"])
        sync()
        end = perf_counter()
        timing = dict(api_s=split-start, save_s=end-split, total_s=end-start)
        if cuda:
            timing.update(allocated=torch.cuda.max_memory_allocated(args.device),
                          reserved=torch.cuda.max_memory_reserved(args.device))
        if args.task == "inv" and hasattr(result, "qc"):
            meta = result.qc
            if isinstance(meta, dict):
                timing["solver"] = {k: meta[k] for k in (
                    "solver", "iterations_used", "converged", "median_residual_mm_in_field") if k in meta}
        del result
        if trial in (0, args.repeat):
            hashes = {k: sha(p) for k, p in images.items()}
            if trial == 0:
                initial = hashes
            elif hashes != initial:
                raise ValueError(f"First/last output checksum mismatch for case {number}")
        records.append(timing)
    warm = {k: median(t[k] for t in records[1:]) for k in ("api_s", "save_s", "total_s")}
    return dict(case=number, reference=ref_info, candidate_sha256=initial,
                first_last_equal=True, first=records[0], repeats=records[1:], warm=warm,
                reference_s=ref_info["seconds"], fnit_s=warm["total_s"],
                ratio=ref_info["seconds"]/warm["total_s"])


def score(args, row):
    number = row["case"]
    dest, ref, paths, files, info = bind(args, number)
    if info != row["reference"]:
        raise ValueError(f"Changed reference for case {number}")
    metrics, masked = {}, {}
    for key, suffix in files.items():
        a, b = dest / ("fnit" + suffix), ref / ("native" + suffix)
        if a.samefile(b) or sha(a) != row["candidate_sha256"][key]:
            raise ValueError(f"Candidate changed for case {number}, output {key}")
        if args.task == "fast":
            kind = "labels" if key in ("seg", "pveseg", "mixeltype") else "image"
            metrics[key] = compare(a, b, kind)
            masked[key] = compare(a, b, kind, paths["brain"])
            if key == "mixeltype":
                # In FAST, code 0 denotes pure CSF *and* background. Keep
                # standard nonzero Dice and a separate foreground six-code view.
                region = np.asarray(nib.load(paths["brain"]).dataobj) > 0
                u, v = (np.asarray(nib.load(p).dataobj)[region] for p in (a, b))
                if min(u.min(), v.min()) < 0 or max(u.max(), v.max()) > 5:
                    raise ValueError("Invalid mixel code")
                per_label = {}
                for code in range(6):
                    left, right = u == code, v == code
                    n = int(left.sum() + right.sum())
                    if n:
                        per_label[str(code)] = 2 * int((left & right).sum()) / n
                masked[key]["dice_including_csf"] = sum(per_label.values()) / len(per_label)
                masked[key]["per_label_including_csf"] = per_label
        else:
            metrics[key] = compare(a, b, "field")
            # The existing checker verifies that the supplied forward vectors
            # truly encode the affine implied by the BOLD and b0 headers.
            pair = dict(candidate_file=str(a), reference_file=str(b),
                        candidate_sha256=row["candidate_sha256"][key],
                        reference_sha256=info["outputs"][b.name])
            row["inverse"] = inverse(paths["warp"].parent, {"metrics": {key: pair}})
    row["metrics"] = metrics
    if masked:
        row["masked"] = masked
    return row


def summary(rows):
    result = dict(n=len(rows))
    if not rows:
        return result
    for key in ("fnit_s", "reference_s", "ratio"):
        result[key] = median(r[key] for r in rows)
    for group in ("first", "warm"):
        result[group] = {k: median(r[group][k] for r in rows) for k in ("api_s", "save_s", "total_s")}
    result["first_ratio"] = median(r["reference_s"]/r["first"]["total_s"] for r in rows)
    if "allocated" in rows[0]["first"]:
        for key in ("allocated", "reserved"):
            result["max_" + key] = max(t[key] for r in rows for t in [r["first"], *r["repeats"]])
    for group in ("metrics", "masked"):
        if group in rows[0]:
            result[group] = {key: {k: median(r[group][key][k] for r in rows)
                                    for k in ("r", "dice", "mae", "rmse", "p99_abs", "max_abs",
                                              "mean_mm", "p99_mm", "dice_including_csf")
                                    if all(k in r[group][key] for r in rows)} for key in rows[0][group]}
    if "inverse" in rows[0]:
        result.update(warp_summary(rows))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=API, required=True)
    for flag in ("data", "reference", "out"):
        parser.add_argument("--" + flag, type=Path, required=True)
    parser.add_argument("--subjects", type=int, nargs="+", choices=range(1, 11))
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--device", default="cuda:0")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--score-only", action="store_true")
    modes.add_argument("--defer-score", action="store_true")
    args = parser.parse_args()
    if args.repeat < 1 or (args.subjects and len(args.subjects) != len(set(args.subjects))):
        parser.error("Expected positive repeats and distinct subject numbers")
    args.data, args.reference, args.out = (p.resolve() for p in (args.data, args.reference, args.out))
    timings = args.out / "timings.json"
    results = args.out / "results.json"
    if not args.score_only:
        import fnit
        import torch
        args.out.mkdir(parents=True, exist_ok=False)
        cases = args.subjects or list(range(1, 11))
        device = torch.device(args.device)
        environment = dict(device=str(device), threads=torch.get_num_threads(), python=platform.python_version(),
                           torch=str(torch.__version__), nibabel=nib.__version__, numpy=np.__version__,
                           compile_disable=os.getenv("TORCH_COMPILE_DISABLE"))
        if device.type == "cuda":
            torch.cuda.set_device(device)
            torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True
            props = torch.cuda.get_device_properties(device)
            torch.cuda.set_per_process_memory_fraction(min(1., 20e9 / props.total_memory), device)
            environment.update(gpu=props.name, tf32=True, allocator_limit_bytes=20_000_000_000)
        doc = dict(task=args.task, cases=cases, repeat=args.repeat, environment=environment,
                   fnit_version=fnit.__version__, source_sha256=source_digest(fnit),
                   script_sha256=sha(__file__), rows=[], complete=False)
        for number in cases:
            row = measure(args, number, torch, fnit)
            doc["rows"].append(row)
            doc["summary"] = summary(doc["rows"])
            doc["complete"] = len(doc["rows"]) == len(cases)
            store(timings, doc)
            print(number, "first", row["first"]["total_s"], "warm", row["warm"],
                  "reference", row["reference_s"], "ratio", row["ratio"], flush=True)
        print("Timing summary", doc["summary"], flush=True)
        if args.defer_score:
            return
    doc = json.loads(timings.read_text())
    if (not doc["complete"] or doc["task"] != args.task or doc["script_sha256"] != sha(__file__)
            or doc["cases"] != [r["case"] for r in doc["rows"]]
            or (args.subjects and args.subjects != doc["cases"])):
        raise ValueError("Mismatched or incomplete timing receipt")
    if results.exists():
        raise FileExistsError(results)
    rows = doc.pop("rows")
    doc.update(rows=[], complete=False)
    for row in rows:
        row = score(args, row)
        doc["rows"].append(row)
        doc["summary"] = summary(doc["rows"])
        doc["complete"] = len(doc["rows"]) == len(rows)
        store(results, doc)
        print(row["case"], {k: v.get("dice", v.get("mean_mm", v.get("mae")))
                            for k, v in row["metrics"].items()}, flush=True)
    print(json.dumps(doc["summary"], allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
