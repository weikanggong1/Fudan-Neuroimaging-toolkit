"""Alternate two InvWarp versions on one host. FSL runs only in --prepare mode."""

import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
from statistics import median
import subprocess
import time


BASE = "958882ed8d3bf486c9f8b5cc5d6945848e1197e6de7cff0983b0d8e2564926f8"


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def paths(args, i, task):
    subject = f"sub-{i:02d}"
    root = args.data if (args.data / subject).is_dir() else (
        args.data / f"batch{(i - 1) % 5 + 1}")
    folder = root / subject
    if task == "affine":
        original = folder / "FNIT_invwarp/1"
        return args.data / "inputs" / subject / "b0.nii", original / "b0_to_bold.nii", original
    original = folder / "FNIT_fnirt/1"
    return original / "first.nii", original / "native_coeff.nii", args.reference / subject


def prepare(args):
    program = shutil.which("invwarp")
    if not program:
        raise RuntimeError("FSL invwarp is required only to prepare references")
    for i in args.subjects:
        ref, warp, folder = paths(args, i, "spline")
        folder.mkdir(parents=True, exist_ok=False)
        output = folder / "native.nii"
        command = [program, f"--ref={ref}", f"--warp={warp}", f"--out={output}"]
        env = dict(os.environ, FSLOUTPUTTYPE="NIFTI")
        start = time.perf_counter()
        subprocess.run(command, env=env, check=True)
        seconds = time.perf_counter() - start
        record = dict(output=sha(output), time=seconds, reference=sha(ref),
                      forward=sha(warp), executable=sha(program), rc=0)
        (folder / "timing.json").write_text(json.dumps(record, indent=2))


def benchmark(args):
    import nibabel as nib
    import numpy as np
    import torch
    from fnit.invwarp import core
    from fnit.convertwarp.core import _PullField
    from fnit.applywarp.core import _fsl_voxel_matrix, _spatial_grid

    old = args.baseline / "src/fnit/invwarp/core.py"
    if sha(old) != BASE:
        raise ValueError("unexpected baseline InvWarp source")
    spec = importlib.util.spec_from_file_location("fnit.invwarp.frozen", old)
    previous = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(previous)
    args.out.mkdir(parents=True, exist_ok=False)
    device = torch.device(args.device)
    cuda = device.type == "cuda"
    if cuda:
        props = torch.cuda.get_device_properties(0)
        torch.cuda.set_per_process_memory_fraction(min(1., 20e9 / props.total_memory))
    folder = Path(core.__file__).parent
    report = dict(baseline="d1b40d2f", baseline_sha256=BASE, script_sha256=sha(__file__),
                  sources={p.name: sha(p) for p in sorted(folder.glob("*.py"))},
                  dataset="OpenNeuro ds000114 v1.0.2, ses-test",
                  device=props.name if cuda else "CPU", threads=torch.get_num_threads(),
                  torch=torch.__version__, repeats=3, summary={}, rows=[])

    def sync():
        if cuda:
            torch.cuda.synchronize()

    for task in args.tasks:
        cases = []
        for i in args.subjects:
            ref, warp, native = paths(args, i, task)
            oracle = native / "native.nii"
            series = {"case": i, "task": task, "reference_sha256": sha(ref),
                      "warp_sha256": sha(warp), "fsl_sha256": sha(oracle)}
            if task == "spline":
                receipt = json.loads((native / "timing.json").read_text())
                if (receipt["reference"], receipt["forward"], receipt["output"], receipt["rc"]) != (
                        sha(ref), sha(warp), sha(oracle), 0):
                    raise ValueError("reference checksum or status mismatch")
                series.update(fsl_s=receipt["time"], executable_sha256=receipt["executable"])
            else:
                receipt = json.loads((native / "record.json").read_text())
                if (receipt["subject"] != f"sub-{i:02d}" or
                        receipt["metrics"]["displacement_mm"]["reference_sha256"] != sha(oracle)):
                    raise ValueError("affine reference mismatch")
                series.update(fsl_s=receipt["reference_s"])
            paths_out = {}
            for repeat in range(4):
                jobs = [("old", previous.TorchInvWarp), ("new", core.TorchInvWarp)]
                if (i + repeat) % 2:
                    jobs.reverse()
                for name, cls in jobs:
                    path = paths_out[name] = args.out / f"{task}-{i}-{name}.nii"
                    if cuda:
                        torch.cuda.reset_peak_memory_stats()
                    sync()
                    start = time.perf_counter()
                    result = cls(device)(ref, warp, warp_convention="relative")
                    sync()
                    split = time.perf_counter()
                    result.save(path)
                    sync()
                    stop = time.perf_counter()
                    row = series.setdefault(name, dict(api_s=[], save_s=[], total_s=[]))
                    row["api_s"].append(split - start)
                    row["save_s"].append(stop - split)
                    row["total_s"].append(stop - start)
                    if repeat == 0:
                        row["sha256"] = sha(path)
                    if repeat == 3:
                        if row["sha256"] != sha(path):
                            raise ValueError("the initial and last outputs differ")
                        row.update(seconds=median(row["total_s"][1:]), qc=result.qc,
                                   valid_fraction=result.valid_fraction,
                                   peak_bytes=torch.cuda.max_memory_allocated() if cuda else 0)
                    del result
            original = nib.load(oracle)
            truth = original.get_fdata()
            if task == "spline":
                ref_image = nib.load(ref)
                cpu = torch.device("cpu")
                field = _PullField(warp, cpu, "relative")
                grid = _spatial_grid(ref_image.shape, _fsl_voxel_matrix(ref_image), cpu)
                grid = grid.reshape(3, *ref_image.shape)
            for name, path in paths_out.items():
                image = nib.load(path)
                data = image.get_fdata()
                if (data.shape != truth.shape or not np.isfinite(data).all()
                        or not np.allclose(image.affine, original.affine, rtol=0, atol=1e-3)):
                    raise ValueError("invalid result shape, geometry or values")
                delta = np.linalg.norm(data - truth, axis=-1)
                pos = np.unravel_index(delta.argmax(), delta.shape)
                row = series[name]
                row.update(mean_mm=float(delta.mean()), p99_mm=float(np.percentile(delta, 99)),
                           max_mm=float(delta.max()), max_index=list(map(int, pos)),
                           above_001mm=int((delta >= 0.01).sum()), above_1mm=int((delta >= 1).sum()))
                if task == "spline":
                    # Independent CPU round trip on the saved FP32 output.
                    mapped, _ = field.sample(grid + torch.as_tensor(data).movedim(-1, 0))
                    residual = torch.linalg.vector_norm(mapped - grid, dim=0).numpy()
                    row.update(trilinear_max_mm=float(residual.max()),
                               trilinear_mean_mm=float(residual.mean()),
                               trilinear_above_001mm=int((residual >= 0.01).sum()))
                    # Keep local QA volumes off the public report.
                    maps = np.stack([delta, residual], -1).astype(np.float32)
                    nib.save(nib.Nifti1Image(maps, image.affine), args.out / f"{path.stem}-qc.nii")
            if task == "affine" and series["old"]["sha256"] != series["new"]["sha256"]:
                raise ValueError("affine regression")
            series["old_over_new"] = series["old"]["seconds"] / series["new"]["seconds"]
            cases.append(series)
            report["rows"].append(series)
            print(task, i, series["new"]["seconds"], series["new"]["mean_mm"], flush=True)
        summary = report["summary"][task] = dict(
            n=len(cases), old_over_new=median(c["old_over_new"] for c in cases))
        for name in ("old", "new"):
            stats = {k: median(c[name][k] for c in cases)
                     for k in ("seconds", "mean_mm", "p99_mm")}
            for k in ("api_s", "save_s"):
                stats[k] = median(median(c[name][k][1:]) for c in cases)
            stats.update(first_s=median(c[name]["total_s"][0] for c in cases),
                         max_mm=max(c[name]["max_mm"] for c in cases),
                         peak_bytes=max(c[name]["peak_bytes"] for c in cases),
                         converged=sum(c[name]["qc"]["converged"] for c in cases))
            summary[name] = stats
        print(json.dumps(summary), flush=True)
    (args.out / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--reference", required=True, type=Path)
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--device", default="cuda:0", choices=("cuda:0", "cpu"))
    parser.add_argument("--tasks", nargs="+", choices=("affine", "spline"), default=["spline", "affine"])
    parser.add_argument("--subjects", nargs="+", type=int, choices=range(1, 11), default=list(range(1, 11)))
    parser.add_argument("--prepare", action="store_true")
    options = parser.parse_args()
    if len(set(options.subjects)) != len(options.subjects) or len(set(options.tasks)) != len(options.tasks):
        parser.error("duplicate cases or tasks")
    if options.prepare:
        prepare(options)
    elif not (options.baseline and options.out):
        parser.error("supply --baseline and --out for a benchmark")
    else:
        benchmark(options)
