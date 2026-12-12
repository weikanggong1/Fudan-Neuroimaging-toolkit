"""对同一份真实 brain.mgz 独立运行 FNIT CPU 与 GPU 去噪，比较完整 MGZ。"""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import statistics
import time

import nibabel as nib
import numpy as np
import torch
import triton

from fnit.recon_all import ants_denoise_core, ants_denoise_python, ants_denoise_triton


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def payload(path):
    raw = Path(path).read_bytes()
    return gzip.decompress(raw) if Path(path).suffix == ".mgz" else raw


def compare(left, right):
    ref, pred = nib.load(str(left)), nib.load(str(right))
    if ref.shape != pred.shape:
        raise ValueError("shape mismatch")
    r, p = np.asarray(ref.dataobj), np.asarray(pred.dataobj)
    diff = p.astype(np.int16) - r.astype(np.int16)
    bad = np.nonzero(diff)
    return {
        "shape": [int(axis) for axis in ref.shape],
        "same_dtype": bool(ref.get_data_dtype() == pred.get_data_dtype()),
        "same_affine": bool(np.array_equal(ref.affine, pred.affine)),
        "same_uncompressed_mgh": payload(left) == payload(right),
        "voxels": int(r.size),
        "different_voxels": int(bad[0].size),
        "fraction_equal": 1 - float(bad[0].size) / r.size,
        "mae": float(np.mean(np.abs(diff))),
        "max_abs": int(np.max(np.abs(diff))),
        "first_differences_xyz_ref_new": [
            [int(x), int(y), int(z), int(r[x,y,z]), int(p[x,y,z])]
            for x, y, z in zip(*(v[:20] for v in bad))
        ],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="真实 3D uint8 brain.mgz")
    parser.add_argument("--output-dir", type=Path, required=True, help="新建目录")
    parser.add_argument("--repeat", type=int, default=2, help="两后端各执行几次，包括首次")
    parser.add_argument("--device", default="cuda:0", help="显式 cuda:N")
    parser.add_argument("--reference", type=Path, help="可选，同一输入对应的独立原软件去噪输出")
    args = parser.parse_args()
    if args.repeat < 1 or not args.input.is_file():
        parser.error("a real input and at least one run are required")
    if args.reference is not None and not args.reference.is_file():
        parser.error("missing reference")
    dev = torch.device(args.device)
    if dev.type != "cuda" or dev.index is None:
        parser.error("provide explicit cuda:N")
    out = args.output_dir
    out.mkdir(exist_ok=False, parents=True)
    report = {
        "input_sha256": sha(args.input),
        "source_sha256": {m.__name__: sha(m.__file__) for m in
                          (ants_denoise_core, ants_denoise_python, ants_denoise_triton)},
        "torch": str(torch.__version__), "triton": triton.__version__,
        "cuda": torch.version.cuda, "device": str(dev),
        "gpu": torch.cuda.get_device_name(dev), "repeat": args.repeat,
        "clock": "API incl. read, GPU transfers, first JIT if needed, uint8 rounding, write, sync. Excludes imports, CUDA context init and comparison.",
        "reference_sha256": sha(args.reference) if args.reference else None,
        "timings": {k: [] for k in ("numba", "triton")},
        "comparisons": [], "status": "running",
    }
    def save():
        (out / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    save()
    passed = True
    for i in range(args.repeat):
        files = {}
        # 交替先后次序；单个被试、同一份原始输入、各自独立输出。
        for engine in (("triton", "numba") if i % 2 == 0 else ("numba", "triton")):
            destination = out / f"{engine}-{i+1}.mgz"
            if engine == "triton":
                torch.cuda.synchronize(dev)
                torch.cuda.reset_peak_memory_stats(dev)
            tick = time.perf_counter()
            detail = ants_denoise_python.denoise_volume(
                args.input, destination, backend=engine, device=str(dev))
            if engine == "triton":
                torch.cuda.synchronize(dev)
            elapsed = time.perf_counter() - tick
            row = dict(detail, wall_seconds=elapsed, sha256=sha(destination))
            if engine == "triton":
                row["peak_allocated_bytes"] = torch.cuda.max_memory_allocated(dev)
                row["peak_reserved_bytes"] = torch.cuda.max_memory_reserved(dev)
            files[engine] = destination
            report["timings"][engine].append(row)
            print(engine, i + 1, json.dumps(row), flush=True)
            save()
        pair = {"cpu_vs_gpu": compare(files["numba"], files["triton"])}
        if i:
            pair["gpu_vs_first"] = compare(out / "triton-1.mgz", files["triton"])
        if args.reference:
            for engine in files:
                pair["external_vs_" + engine] = compare(args.reference, files[engine])
        report["comparisons"].append(pair)
        passed = passed and pair["cpu_vs_gpu"]["same_uncompressed_mgh"]
        if i:
            passed = passed and pair["gpu_vs_first"]["same_uncompressed_mgh"]
        print(json.dumps(pair), flush=True)
        save()
    for engine, runs in report["timings"].items():
        report[engine + "_first_seconds"] = runs[0]["wall_seconds"]
        report[engine + "_warm_median_seconds"] = (statistics.median(
            v["wall_seconds"] for v in runs[1:]) if len(runs) > 1 else None)
    report["status"] = "passed" if passed else "different_mgh"
    report["scope"] = "FNIT Numba vs GPU denoising only, optional external comparison reported separately"
    save()
    return 0 if passed else 2


if __name__ == "__main__":
    raise SystemExit(main())
