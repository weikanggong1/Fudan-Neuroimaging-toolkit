"""Compare full EDDY outputs on the reduced 22-volume ds003138 acquisition."""
import argparse
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
from matplotlib import colors, pyplot as plt
import nibabel as nib
import numpy as np


INK = "#143349"
MUTED = "#496376"
TEAL = "#00675e"


def read(paths):
    images = [nib.load(path) for path in paths]
    ref = images[0]
    if ref.shape != (48, 120, 24, 22) or nib.aff2axcodes(ref.affine) != ("L", "A", "S"):
        raise ValueError("Expected the reduced ds003138 grid in native LAS orientation")
    for i, image in enumerate(images):
        shape = ref.shape[:3] if i == 3 else ref.shape
        if image.shape != shape or not np.allclose(image.affine, ref.affine, rtol=0, atol=1e-4):
            raise ValueError(f"Unexpected image geometry: {paths[i]}")
    arrays = [image.get_fdata(dtype=np.float64) for image in images]
    if not all(np.isfinite(array).all() for array in arrays):
        raise ValueError("Nonfinite output")
    raw_mask = arrays[-1]
    if not np.isin(raw_mask, (0, 1)).all():
        raise ValueError("Expected a binary foreground mask")
    return arrays[:3], raw_mask.astype(bool), ref.header.get_zooms()[:3]


def render(images, mask, voxel, out):
    # Keep the original voxel indexing. The right edge of the coronal view is x=47.
    y = mask.shape[1] // 2
    x = mask.shape[0] - 1
    edge = np.zeros_like(mask)
    edge[[0, -1], :, :] = True
    edge[:, :, [0, -1]] = True
    regions = [mask, edge & mask, ~edge & mask]
    if not all(region.any() for region in regions) or not mask[x].any():
        raise ValueError("Missing foreground in a comparison region")

    signal = [image.mean(-1) for image in images]
    errors = [np.abs(image - images[0]).mean(-1) for image in images[1:]]
    # All error maps use one fixed linear scale, including any outlying edge values.
    signal_limit = max(1, np.ceil(np.percentile(signal[0][mask], 99.5) / 10) * 10)
    error_limit = max(1, np.ceil(max(err[mask].max() for err in errors) / 5) * 5)
    signal_norm = colors.Normalize(0, signal_limit)
    error_norm = colors.Normalize(0, error_limit)
    fig = plt.figure(figsize=(12.0, 8.9), facecolor="white")

    def label(left, bottom, text, size=10, color=INK, bold=False, align="left"):
        fig.text(left, bottom, text, va="center", ha=align, fontsize=size,
                 color=color, weight="bold" if bold else "normal")

    def rule(height):
        fig.add_artist(plt.Line2D([.046, .96], [height, height],
                                  transform=fig.transFigure, lw=.7, color="#cbd8e1"))

    def plane(values, region, box, cmap, norm, sx):
        ax = fig.add_axes(box)
        palette = plt.get_cmap(cmap).copy()
        palette.set_bad("#182531")
        image = ax.imshow(np.ma.masked_where(~region, values).T, origin="lower",
                          aspect=voxel[2] / sx, interpolation="nearest", norm=norm,
                          cmap=palette)
        ax.axis("off")
        return image

    def scale(image, bottom, height, norm):
        bar = fig.colorbar(image, cax=fig.add_axes([.925, bottom, .010, height]),
                           ticks=np.linspace(0, norm.vmax, 3))
        bar.outline.set_visible(False)
        bar.ax.tick_params(colors=MUTED, labelsize=9, length=2)

    label(.046, .951, "EDDY   /   Final field of view", 22, bold=True)
    frames = images[0].shape[-1]
    label(.046, .906, f"OpenNeuro ds003138    •    1 participant    •    {frames} volumes    •    "
          f"48 × 120 × 24 voxels    •    {mask.sum():,} foreground voxels", 11, MUTED)
    rule(.878)
    label(.046, .849, "A    Mean corrected signal", 13, bold=True)
    label(.96, .849, f"Central coronal slice, y = {y}   /   shared scale, clipped at {signal_limit:.0f}",
          9.5, MUTED, align="right")
    labels = ["FSL eddy_cuda", "FNIT   /   fsl_cuda (default)", "FNIT   /   fsl_cpu"]
    for i, (mean, name) in enumerate(zip(signal, labels)):
        left = .046 + .290*i
        label(left + .139, .802, name, 10.7, bold=True, align="center")
        image = plane(mean[:, y, :], mask[:, y, :], [left, .598, .278, .188],
                      "gray", signal_norm, voxel[0])
    scale(image, .598, .188, signal_norm)
    label(.046, .570, "The outer column at the right of each image belongs to the plane shown below.",
          9.5, MUTED)
    rule(.543)
    label(.046, .513, "B    Mean absolute error relative to FSL", 13, bold=True)
    label(.96, .513, f"Outer sagittal plane, x = {x}   /   same linear scale",
          9.5, MUTED, align="right")
    for i, error in enumerate(errors):
        left = .046 + .437*i
        label(left + .21, .470, labels[i+1], 10.7, bold=True, align="center")
        image = plane(error[x], mask[x], [left, .335, .421, .114], "magma", error_norm, voxel[1])
    scale(image, .335, .114, error_norm)
    label(.046, .309, "Absolute differences are computed per volume before averaging. "
          "Blue-grey marks voxels outside the foreground mask.", 9.5, MUTED)
    rule(.280)
    label(.046, .249, "C    All volumes and slices", 13, bold=True)
    for left, name in zip([.046, .442, .670, .925],
                          ["Region", "Signal values", "Default MAE", "fsl_cpu MAE"]):
        label(left, .203, name, 10.5, MUTED, True, "left" if left < .1 else "right")
    for i, (region, name) in enumerate(zip(regions, ["All foreground", "Crop boundary", "Interior"])):
        row_y = .163 - .040*i
        rule(row_y + .020)
        label(.046, row_y, name, 10.6)
        label(.442, row_y, f"{region.sum()*frames:,}", 10.6, align="right")
        label(.670, row_y, f"{errors[0][region].mean():.6f}", 10.6, align="right")
        label(.925, row_y, f"{errors[1][region].mean():.6f}", 10.6, TEAL, True, "right")
    rule(.063)
    label(.046, .035, "Boundary = first and last x and z planes, counted once at intersections. "
          "Voxel indices start at 0. The two FNIT labels specify mask conventions.", 9.2, MUTED)
    fig.savefig(sys.stdout.buffer if out == "-" else out, dpi=180, format="png")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True, help="FSL eddy_cuda corrected DWI")
    parser.add_argument("--default", type=Path, required=True, help="FNIT fsl_cuda corrected DWI")
    parser.add_argument("--inclusive", type=Path, required=True, help="FNIT fsl_cpu corrected DWI")
    parser.add_argument("--mask", type=Path, required=True, help="Brain mask on the same grid")
    parser.add_argument("--out", required=True, help="PNG path or - for standard output")
    args = parser.parse_args()
    render(*read([args.reference, args.default, args.inclusive, args.mask]), args.out)


if __name__ == "__main__":
    main()
