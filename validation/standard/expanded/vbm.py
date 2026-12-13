"""GPU VBM execution and post-hoc scoring against independent raw-T1 reference."""

import argparse
import json
import math
import socket
import time
from pathlib import Path
from statistics import median

import torch
from fnit import FNIT_fslvbm
from fnit.fast_vbm.pipeline import OUTPUT_FILENAMES
from validation.standard.anatomy import digest
from validation.standard.metrics import compare
from validation.standard.prepare_data import SUBJECTS, verify_subject
from validation.standard.run import provenance, write


def gpu(a):
    a.out.mkdir(parents=True, exist_ok=False)
    dev = torch.device(a.device)
    props = torch.cuda.get_device_properties(dev)
    torch.cuda.set_per_process_memory_fraction(min(1.0, 20e9 / props.total_memory), dev)
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True
    data = dict(
        **provenance(),
        gpu=props.name,
        device=str(dev),
        threads=torch.get_num_threads(),
        host=socket.gethostname(),
        script=digest(__file__),
        template=digest(a.template),
        mask=digest(a.refmask),
        weights=digest(a.weights),
    )
    write(a.out / "environment.json", data)
    for sub in a.subject:
        verify_subject(a.data, sub)
        raw = a.data / sub / "ses-test" / "anat" / f"{sub}_ses-test_T1w.nii.gz"
        ident = {p.name: digest(p) for p in (raw, a.template, a.refmask)}
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(dev)
        torch.cuda.synchronize(dev)
        start = time.perf_counter()
        model = FNIT_fslvbm(
            device=str(dev),
            threads=4,
            synthstrip_weights=a.weights,
            registration_backend="fnirt",
        )
        result = model(raw, a.template, reference_mask=a.refmask)
        torch.cuda.synchronize(dev)
        middle = time.perf_counter()
        paths = result.save(a.out / sub)
        torch.cuda.synchronize(dev)
        end = time.perf_counter()
        rec = dict(
            subject=sub,
            seconds=end - start,
            inputs=ident,
            api_s=middle - start,
            save_s=end - middle,
            allocated=torch.cuda.max_memory_allocated(dev),
            reserved=torch.cuda.max_memory_reserved(dev),
            outputs={Path(p).name: digest(p) for p in paths.values()},
        )
        if len(paths) != 13 or not 0 < rec["allocated"] <= 20_000_000_000:
            raise ValueError("Wrong VBM output count or memory budget")
        write(a.out / sub / "candidate.json", rec)
        del result, model
        print(sub, rec["seconds"], rec["allocated"], flush=True)


def verify_mixed_reference(record, environment):
    """Separate the SynthStrip GPU process from the four CPU FSL commands."""
    evidence = record["strip_gpu"]
    command = record["commands"][0]
    times = record["stages"]
    if (
        record["reference"] != "FreeSurfer SynthStrip CUDA + FSL CPU"
        or Path(command[0]).name != "mri_synthstrip"
        or "-g" not in command
        or record["executables"]["mri_synthstrip"]
        != "bbc2ff8f8779862039401b05d5cd6039fb4f3583e0032a793ac9adb3f4521590"
        or record["weights"] != environment["weights"]
        or evidence["gpu_name"] != environment["gpu"]
        or not evidence["gpu_uuid"].startswith("GPU-")
        or evidence["returncode"] != 0
        or evidence["gpu_samples"] < 1
        or evidence["sampled_process_gpu_memory_peak_mib"] <= 0
        or evidence["gpu_queue_seconds"] < 0
        or evidence["seconds"] != times["strip"]
        or set(times) != {"strip", "fast", "flirt", "fnirt", "modulate"}
        or not all(math.isfinite(v) and v > 0 for v in times.values())
        or not math.isclose(record["seconds"], sum(times.values()), rel_tol=1e-12)
        or [Path(cmd[0]).name for cmd in record["commands"][1:]]
        != ["fast", "flirt", "fnirt", "fslmaths"]
    ):
        raise ValueError("Invalid mixed GPU/CPU reference")


def score(a):
    a.out.mkdir(parents=True, exist_ok=False)
    rows = []
    for sub in a.subject:
        dest = a.out / (sub + ".json")
        left = a.candidate / sub
        right = a.reference / sub
        if not (right / "reference.json").exists() or not (left / "candidate.json").exists():
            print(sub, "pending")
            continue
        u = json.loads((left / "candidate.json").read_text())
        v = json.loads((right / "reference.json").read_text())
        environment = json.loads((a.candidate / "environment.json").read_text())
        verify_mixed_reference(v, environment)
        if (
            environment["mask"] != digest(a.refmask)
            or environment["template"] not in u["inputs"].values()
            or len(u["inputs"]) != 3
            or len(v["inputs"]) != 4
            or not math.isfinite(u["seconds"]) or u["seconds"] <= 0
            or not math.isclose(u["api_s"] + u["save_s"], u["seconds"], rel_tol=1e-10)
            or not 0 < u["allocated"] <= 20_000_000_000
            or len(u["outputs"]) != 13
            or len(v["outputs"]) != 14
            or digest(right / "coef.nii.gz") != v["outputs"]["coef.nii.gz"]
            or u["subject"] != sub
            or v["subject"] != sub
            or u["inputs"].get(a.refmask.name) != digest(a.refmask)
            or any(v["inputs"].get(k) != h for k, h in u["inputs"].items())
        ):
            raise ValueError("Mismatched input")
        metrics = {}
        for key, name in OUTPUT_FILENAMES.items():
            x, y = left / name, right / name
            if x.samefile(y) or digest(x) != u["outputs"][name] or digest(y) != v["outputs"][name]:
                raise ValueError("Incorrect outputs")
            kind = (
                "labels"
                if key in ("hard_segmentation", "pve_segmentation", "mixel_type", "brain_mask")
                else "image"
            )
            metrics[key] = compare(x, y, kind)
            if key in ("jacobian", "modulated_gm", "warped_gm"):
                metrics[key + "_brain"] = compare(x, y, "image", a.refmask)
        r = dict(
            subject=sub,
            fnit_s=u["seconds"],
            reference_s=v["seconds"],
            ratio=v["seconds"] / u["seconds"],
            allocated=u["allocated"],
            reference=v["reference"],
            reference_stages=v["stages"],
            reference_queue_s=v["strip_gpu"]["gpu_queue_seconds"],
            reference_gpu=v["strip_gpu"]["gpu_name"],
            reference_gpu_samples=v["strip_gpu"]["gpu_samples"],
            reference_peak_mib=v["strip_gpu"]["sampled_process_gpu_memory_peak_mib"],
            candidate_receipt=digest(left / "candidate.json"),
            reference_receipt=digest(right / "reference.json"),
            candidate_source=environment["source_sha256"],
            candidate_driver=environment["script"],
            native_driver=v["script"],
            reference_binaries=v["executables"],
            weights=environment["weights"],
            input_sha256=u["inputs"],
            fnit_sha256=u["outputs"],
            reference_sha256=v["outputs"],
            metrics=metrics,
        )
        write(dest, r)
        rows.append(r)
        print(
            sub, r["fnit_s"], r["reference_s"], metrics["modulated_gm_brain"].get("r"), flush=True
        )
    if rows:
        summary = {k: median(r[k] for r in rows) for k in ["fnit_s", "reference_s", "ratio"]}
        summary["n"] = len(rows)
        summary["reference"] = rows[0]["reference"]
        summary["reference_stages"] = {
            k: median(r["reference_stages"][k] for r in rows)
            for k in rows[0]["reference_stages"]
        }
        summary["metrics"] = {
            k: {
                m: median(r["metrics"][k][m] for r in rows)
                for m in ("r", "dice", "mae", "rmse")
                if all(m in r["metrics"][k] for r in rows)
            }
            for k in rows[0]["metrics"]
        }
        write(a.out / "report.json", dict(summary=summary, rows=rows, script=digest(__file__)))
    return int(len(rows) != len(a.subject))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["gpu", "score"])
    p.add_argument("--subject", nargs="+", choices=SUBJECTS, default=SUBJECTS)
    p.add_argument("--device", default="cuda:0")
    for key in ["data", "out", "template", "refmask", "weights", "reference", "candidate"]:
        p.add_argument("--" + key, type=Path, required=key in ("out", "refmask"))
    args = p.parse_args()
    needed = ("data", "template", "weights") if args.mode == "gpu" else ("candidate", "reference")
    for name in needed:
        if getattr(args, name) is None:
            p.error(f"{args.mode} requires --{name}")
    if args.mode == "gpu" and not args.device.startswith("cuda"):
        p.error("GPU execution requires a CUDA device")
    if len(set(args.subject)) != len(args.subject):
        p.error("duplicate case")
    raise SystemExit(gpu(args) if args.mode == "gpu" else score(args))
