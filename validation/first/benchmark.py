"""Run or audit native FIRST against pre-existing, identically sourced segmentations."""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
import statistics

import nibabel as nib
import numpy as np
import torch

from fnit.first import run_first
from fnit.first.model import LABELS
from fnit.first.registration import digest


SEGMENTATION = "T1_first_all_fast_firstseg.nii.gz"


def _require(condition, reason):
    if not condition:
        raise ValueError(reason)


def _resolve(value, directory):
    _require(isinstance(value, str) and value.strip(), "Missing input path")
    path = Path(value.strip()).expanduser()
    return (path if path.is_absolute() else directory / path).resolve()


def _table(path, records):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def _check_grid(reference, other):
    _require(reference.ndim == 3 and other.shape == reference.shape,
             "Expected paired 3D images with the same shape")
    _require(np.allclose(reference.affine, other.affine, atol=5e-4, rtol=0),
             "Voxel-to-world transforms differ, refusing implicit registration")


def _labels(image):
    data = torch.as_tensor(np.ascontiguousarray(image.dataobj, dtype=np.float32), device="cuda:0")
    _require(torch.isfinite(data).all() and torch.equal(data, data.round()),
             "Expected finite integer labels")
    actual = set(torch.unique(data).tolist())
    _require(actual == {0, *LABELS.values()}, "Incomplete or unexpected anatomical label set")
    return data


def _plot(path, t1, native, reference):
    # Optional local-only panel. Reports never embed file names from the input list.
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    image = torch.as_tensor(np.ascontiguousarray(t1.dataobj, dtype=np.float32), device="cuda:0")
    centers = torch.nonzero(reference > 0).float().mean(0).round().long().tolist()
    crop = tuple(slice(max(0, c - 60), c + 61) for c in centers[:2])
    vmax = float(torch.quantile(image[image > 0], .998))
    figure, axes = plt.subplots(1, 4, figsize=(13, 3.8), facecolor="#101821")
    for axis, label in zip(axes, (53, 54, 12, 10)):
        z = round(float(torch.nonzero(reference == label)[:, 2].float().mean()))
        sl = (*crop, z)
        axis.imshow(image[sl].T.cpu().numpy(), cmap="gray", origin="lower", vmin=0, vmax=vmax)
        for source, color, style in ((reference, "#ffbe46", "solid"),
                                     (native, "#34f2ff", "dashed")):
            plane = source[sl].T.cpu().numpy()
            for value in LABELS.values():
                bit = plane == value
                if bit.any():
                    axis.contour(bit, [.5], colors=[color], linewidths=.7, linestyles=style)
        axis.set_title(f"z = {z}", color="white")
        axis.axis("off")
    figure.legend(handles=[Line2D([0], [0], color="#ffbe46", label="Reference"),
                           Line2D([0], [0], color="#34f2ff", linestyle="--", label="FNIT")],
                  loc="lower center", ncol=2, frameon=False, labelcolor="white")
    figure.tight_layout(rect=(0, .07, 1, 1))
    figure.savefig(path, dpi=150)
    plt.close(figure)


def compare(case, native, input_path, reference, reference_seconds, figure=None):
    """Compare one matched pair without registration or resampling."""
    qc = json.loads((native / "first_qc.json").read_text())
    volumes = json.loads((native / "volumes.json").read_text())
    _require(digest(input_path) == qc["source"]["input_sha256"], "FNIT input hash mismatch")
    _require(not (native / SEGMENTATION).samefile(reference), "Native and reference files coincide")
    source = nib.load(input_path)
    fitted = nib.load(native / SEGMENTATION)
    expected = nib.load(reference)
    _check_grid(source, fitted)
    _check_grid(source, expected)
    a, b = _labels(fitted), _labels(expected)
    basis = torch.as_tensor(source.affine[:3, :3], device="cuda:0", dtype=torch.float64)
    voxel_mm3 = float(np.prod(source.header.get_zooms()[:3], dtype=np.float64))
    details = []
    for structure, label in sorted(LABELS.items(), key=lambda item: item[1]):
        x, y = a == label, b == label
        nx, ny, intersection = int(x.sum()), int(y.sum()), int((x & y).sum())
        row = volumes[str(label)]
        _require(row["structure"] == structure and row["voxels"] == nx and
                 math.isclose(row["volume_mm3"], nx * voxel_mm3, rel_tol=1e-6),
                 "Reported volume does not match the segmentation")
        dx = torch.nonzero(x).double().mean(0) - torch.nonzero(y).double().mean(0)
        details.append(dict(case=case, structure=structure, label=label,
                            native_mm3=nx * voxel_mm3, reference_mm3=ny * voxel_mm3,
                            difference_mm3=(nx - ny) * voxel_mm3,
                            absolute_percent_error=100. * abs(nx - ny) / ny,
                            dice=2. * intersection / (nx + ny),
                            centroid_distance_mm=float(torch.linalg.vector_norm(basis @ dx))))
    summary = dict(case=case,
                   macro_dice=statistics.mean(v["dice"] for v in details),
                   micro_dice=float(2 * ((a == b) & (b > 0)).sum() / ((a > 0).sum() + (b > 0).sum())),
                   mean_absolute_percent_error=statistics.mean(v["absolute_percent_error"] for v in details),
                   mean_centroid_distance_mm=statistics.mean(v["centroid_distance_mm"] for v in details),
                   registration_s=qc["registration"]["seconds"],
                   fitting_s=sum(v["fit_seconds"] for v in qc["structures"].values()),
                   boundary_s=sum(v["boundary_seconds"] for v in qc["structures"].values()),
                   native_s=qc["elapsed_seconds"], reference_s=reference_seconds,
                   peak_gb=qc["peak_bytes"] / 1e9, reuse_requested=qc["registration_reuse_requested"])
    if figure is not None:
        _plot(figure, source, a, b)
    return summary, details


def main(manifest, out, resources=None, compare_only=False, plot=False):
    """Input CSV paths may be absolute or relative to the manifest directory."""
    manifest, out = Path(manifest).resolve(), Path(out).resolve()
    _require(torch.cuda.is_available(), "A CUDA device is required")
    _require(compare_only or resources is not None, "Supply --resources for a new fit")
    with manifest.open(encoding="utf-8-sig", newline="") as stream:
        data = list(csv.DictReader(stream))
    _require(data, "Empty benchmark manifest")
    out.mkdir(parents=True, exist_ok=True)
    sessions, structures = [], []
    seen = set()
    for index, row in enumerate(data, 1):
        source = _resolve(row.get("input"), manifest.parent)
        ref_source = _resolve(row.get("reference_input"), manifest.parent)
        reference = _resolve(row.get("reference"), manifest.parent)
        seconds = (row.get("reference_seconds") or "").strip()
        if seconds:
            seconds = float(seconds)
            _require(math.isfinite(seconds) and seconds > 0, "Invalid reference_seconds")
        source_hash = digest(source)
        _require(source_hash == digest(ref_source), f"Pair {index} has different T1 inputs")
        _require(source_hash not in seen, f"Repeated input in pair {index}")
        seen.add(source_hash)
        _check_grid(nib.load(source), nib.load(reference))
        if compare_only:
            native = _resolve(row.get("native"), manifest.parent)
        else:
            native = out / f"fit_{index:03d}"
            _require(native != reference.parent and not (native / SEGMENTATION).exists(),
                     "Use an unused output directory for a fresh fit")
            run_first(source, native, resources=resources)
        figure = out / f"panel_{index:03d}.png" if plot else None
        summary, details = compare(index, native, source, reference, seconds, figure)
        sessions.append(summary)
        structures.extend(details)
    _table(out / "per_case.csv", sessions)
    _table(out / "per_structure.csv", structures)
    by_structure = []
    for structure, label in sorted(LABELS.items(), key=lambda item: item[1]):
        subset = [v for v in structures if v["label"] == label]
        by_structure.append(dict(label=label, structure=structure, n=len(subset),
            mean_dice=statistics.mean(v["dice"] for v in subset),
            min_dice=min(v["dice"] for v in subset),
            mean_error_percent=statistics.mean(v["absolute_percent_error"] for v in subset),
            mean_bias_mm3=statistics.mean(v["difference_mm3"] for v in subset)))
    _table(out / "by_structure.csv", by_structure)
    aggregate = []
    for metric in sessions[0]:
        if metric in ("case", "reuse_requested"):
            continue
        valid = [s[metric] for s in sessions if s[metric] != "" and
                 not (s["reuse_requested"] and metric in ("registration_s", "native_s"))]
        if valid:
            aggregate.append(dict(metric=metric, n=len(valid), mean=statistics.mean(valid),
                                  median=statistics.median(valid), minimum=min(valid), maximum=max(valid)))
    _table(out / "summary.csv", aggregate)
    print(f"Verified {len(sessions)} paired T1 inputs and {len(structures)} structure pairs.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, type=Path, help="Comparison CSV")
    parser.add_argument("--out", required=True, type=Path, help="Independent results folder")
    parser.add_argument("--resources", type=Path, help="Oxford data root for new fits")
    parser.add_argument("--compare-only", action="store_true", help="Use native directories from the CSV")
    parser.add_argument("--plot", action="store_true", help="Write local axial overlays")
    main(**vars(parser.parse_args()))
