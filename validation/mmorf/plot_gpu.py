"""Render one verified pair from the GPU benchmark. No raw DWI leaves the run."""

import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np

from validation.standard.anatomy import digest


def render(row, inputs, reference, candidate, output):
    case = row["case"]
    mask = nib.load(inputs / case / "ref/mask.nii")
    roi = np.asarray(mask.dataobj) > 0
    if int(row["foreground_n"]) != int(roi.sum()):
        raise ValueError("Mask size differs from the audited table")
    # A deterministic central axial slice in canonical RAS order.
    transform = nib.orientations.io_orientation(mask.affine)
    orient = nib.orientations.apply_orientation
    canonical = orient(roi, transform)
    plane = canonical.shape[2] // 2
    points = np.argwhere(canonical[:, :, plane])
    lo = np.maximum(0, points.min(axis=0) - 6)
    hi = points.max(axis=0) + 7

    def axial(array):
        data = orient(array, transform)
        return np.rot90(data[lo[0]:hi[0], lo[1]:hi[1], plane])

    def image(path, key):
        if digest(path) != row[key]:
            raise ValueError("Image digest differs from the audited table")
        source = nib.load(path)
        if source.shape[:3] != roi.shape or not np.allclose(source.affine, mask.affine, atol=1e-3, rtol=0):
            raise ValueError("Image and mask must use the same grid")
        return np.asarray(source.dataobj, dtype=np.float64)

    fig = plt.figure(figsize=(11.8, 8.4), facecolor="white")
    ink, muted = "#183149", "#416080"
    fig.text(.048, .935, "MMORF  /  Same-GPU comparison", fontsize=19, color=ink, weight="bold")
    fig.text(.048, .892, f'{row["study"]}   ·   Case {case}   ·   {row["device"]}   ·   '
             f'Axial slice {plane} (RAS, zero-based)   ·   {roi.sum():,} foreground voxels in 3D',
             fontsize=11, color=muted)
    for x, label in zip((.205, .452, .798), ("FSL MMORF 1.0.1", "FNIT", "Absolute error")):
        fig.text(x, .836, label, ha="center", fontsize=13, color=ink, weight="bold")

    for i, role in enumerate(("warp", "jacobian")):
        original = image(reference / case / f"native_{role}.nii", "reference_" + role)
        fnit = image(candidate / case / "fnit" / f"mmorf_{role}.nii.gz", "fnit_" + role)
        if role == "warp":
            error = np.linalg.norm(original - fnit, axis=-1)
            left, right = (np.linalg.norm(x, axis=-1) for x in (original, fnit))
            low, high = 0, np.percentile(left[roi], 99)
            cmap, title, unit, key = "viridis", "Displacement (mm)", " mm", "foreground_mm"
        else:
            error = np.abs(original - fnit)
            left, right = original, fnit
            bound = np.percentile(np.abs(left[roi] - 1), 99)
            low, high = 1 - bound, 1 + bound
            cmap, title, unit, key = "RdBu_r", "Jacobian determinant", "", "jac_mae"
        if not np.isclose(float(row[key]), error[roi].mean(), rtol=1e-6, atol=1e-9):
            raise ValueError("3D error differs from the audited table")
        y = .494 - i * .365
        fig.text(.04, y + .155, title, rotation=90, ha="center", va="center",
                 fontsize=12, color=ink, weight="bold")
        for j, (x, values) in enumerate(zip((.09, .337, .683), (left, right, error))):
            ax = fig.add_axes([x, y, .23, .31])
            ax.set_axis_off()
            is_error = j == 2
            vmax = np.percentile(error[roi], 99) if is_error else high
            art = ax.imshow(axial(values), cmap="inferno" if is_error else cmap,
                            vmin=0 if is_error else low, vmax=vmax, interpolation="nearest")
            ax.contour(axial(roi), levels=[.5], linewidths=.25, colors="white", alpha=.5)
            if j != 0:
                scale = fig.add_axes([x + .227, y + .012, .012, .285])
                bar = fig.colorbar(art, cax=scale, ticks=np.linspace(art.norm.vmin, vmax, 4))
                bar.ax.tick_params(labelsize=9, length=2, colors=muted)
                bar.outline.set_visible(False)
        fig.text(.799, y - .028, f"3D mean   {error[roi].mean():.6f}{unit}",
                 ha="center", fontsize=10, color=muted)
    fig.text(.048, .045,
             "White contours mark the scoring mask. Displacement error is the norm of the vector difference. "
             "Scales clip at the foreground 99th percentile.",
             fontsize=9.5, color=muted)
    fig.savefig(output, dpi=155)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("table", "inputs", "reference", "candidate", "out"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--case", required=True)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    with args.table.open() as stream:
        row, = (item for item in csv.DictReader(stream) if item["case"] == args.case)
    render(row, args.inputs, args.reference, args.candidate, args.out)


if __name__ == "__main__":
    main()
