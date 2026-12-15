"""Benchmark FNIT binary fusion on real, saved MSMSulc face costs.

The optional old extension lives outside the FNIT package. This script is
only a reference harness. The processing API never imports a reference.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import statistics
from time import perf_counter_ns

import numpy as np


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_graphs(folder):
    records = []
    for file in sorted(folder.glob("*.faces")):
        n, sequence = map(int, file.stem.split("_"))
        faces, costs, expected = (file.with_suffix(suffix).read_bytes()
                                  for suffix in (".faces", ".cost", ".answer"))
        if (n < 1 or sequence < 1 or not faces or len(faces) % 12 or
                len(costs) != 64 * (len(faces) // 12) or len(expected) != n or
                not set(expected) <= {0, 1}):
            raise ValueError(f"Invalid record {file.name}")
        records.append(((faces, costs, n), expected))
    if not records:
        raise ValueError("No stored fusion calls in the input directory")
    return records


def benchmark(records, reference, candidate, repetitions):
    if repetitions < 2 or repetitions % 2:
        raise ValueError("Use an even number of rounds >= 2")
    for args, expected in records:
        if reference(*args) != expected:
            raise ValueError("Old extension does not reproduce the recorded labels")
        if candidate(*args) != expected:
            raise ValueError("Candidate and stored binary labels differ")
    times = [[], []]
    for iteration in range(repetitions):
        for index in ((0, 1) if iteration % 2 == 0 else (1, 0)):
            solve = (reference, candidate)[index]
            start = perf_counter_ns()
            for args, _ in records:
                solve(*args)
            times[index].append((perf_counter_ns() - start) / 1e6)
    return {
        "scope": "one CPU thread, in-memory HOCR reduction and binary optimization",
        "graphs": len(records),
        "vertices": sum(len(answer) for _, answer in records),
        "triangles": sum(len(args[0]) // 12 for args, _ in records),
        "differences": 0,
        "old_ms": times[0], "fnit_ms": times[1],
        "old_median_ms": statistics.median(times[0]),
        "fnit_median_ms": statistics.median(times[1]),
        "median_speedup": statistics.median(a / b for a, b in zip(*times)),
    }


def compare_spheres(candidate, reference):
    """Compare both hemispheres in original vertex order, including face winding."""
    import nibabel as nib

    def read(path):
        image = nib.load(path)
        xyz, = image.get_arrays_from_intent("NIFTI_INTENT_POINTSET")
        faces, = image.get_arrays_from_intent("NIFTI_INTENT_TRIANGLE")
        points = xyz.data
        if (points.ndim != 2 or points.shape[1] != 3 or len(points) == 0 or
                not np.isfinite(points).all() or faces.data.ndim != 2 or
                faces.data.shape[1] != 3 or not len(faces.data)):
            raise ValueError(f"Invalid mesh {path.name}")
        return points, faces.data

    result = {}
    for hemi in "LR":
        points, faces = read(candidate / f"{hemi}.sphere.MSMSulc.native.surf.gii")
        truth, triangles = read(reference / f"{hemi}.sphere.reg.surf.gii")
        if (points.shape != truth.shape or not np.array_equal(faces, triangles)
                or faces.min() < 0 or faces.max() >= len(points)):
            raise ValueError(f"Wrong mesh correspondence in {hemi}")
        error = np.linalg.norm(points.astype(np.float64) - truth, axis=1)
        result[hemi] = {"vertices": len(points), "triangles": len(faces),
                        "unequal": int(np.count_nonzero(error)),
                        "maximum_mm": float(error.max()), "mean_mm": float(error.mean())}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--graphs", required=True, type=Path)
    parser.add_argument("--baseline-extension", required=True, type=Path)
    parser.add_argument("--rounds", type=int, default=8)
    parser.add_argument("--spheres", type=Path)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if bool(args.spheres) != bool(args.reference):
        parser.error("Supply both sphere directories or neither")
    from fnit.msm import _fusion_native

    # File supplied explicitly by the benchmark operator from their trusted build.
    spec = importlib.util.spec_from_file_location("_fastpd_native", args.baseline_extension)
    if spec is None or spec.loader is None:
        parser.error("Cannot load the baseline extension")
    old = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(old)
    result = benchmark(load_graphs(args.graphs), old.optimize, _fusion_native.optimize, args.rounds)
    result["candidate_sha256"] = sha(Path(_fusion_native.__file__))
    result["baseline_sha256"] = sha(args.baseline_extension)
    if args.spheres:
        result["hemispheres"] = compare_spheres(args.spheres, args.reference)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")
    if any(row["unequal"] for row in result.get("hemispheres", {}).values()):
        raise SystemExit("Nonzero sphere differences, see the output report")


if __name__ == "__main__":
    main()
