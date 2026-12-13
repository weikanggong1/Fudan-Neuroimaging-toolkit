"""Render the same midbrain slice and colour scales from three FAST runs."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("old", "new", "reference", "out"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--case", type=int, choices=range(1, 11), default=6)
    args = parser.parse_args()
    subject = f"sub-{args.case:02d}"
    prefixes = [args.reference / subject / "FNIT_fslfast/native",
                args.old / subject / "fnit", args.new / subject / "fnit"]

    def volumes(name):
        images = [nib.as_closest_canonical(nib.load(f"{prefix}_{name}.nii"))
                  for prefix in prefixes]
        if any(not np.allclose(v.affine, images[0].affine, rtol=0, atol=1e-3) for v in images):
            raise ValueError("Grid changed")
        return [np.asanyarray(v.dataobj) for v in images], images[0].header.get_zooms()

    intensities, spacing = volumes("restore")
    fields, _ = volumes("bias")
    mask = intensities[0] > 0
    x, y, z = np.where(mask)
    cut = (slice(max(0, x.min()-2), x.max()+3), slice(max(0, y.min()-2), y.max()+3),
           int((z.max()+z.min()) // 2))
    fg = mask[cut].T
    ratio = spacing[1] / spacing[0]
    fig, axes = plt.subplots(2, 3, figsize=(11, 8.7))
    fig.subplots_adjust(top=.866, bottom=.09, left=.015, right=.948, wspace=.055, hspace=.21)
    fig.text(.046, .95, "FAST   /   Bias field and corrected T1", fontsize=18,
             weight="bold", color="#19344c")
    fig.text(.046, .91, f"OpenNeuro ds000114    •    Case {args.case:02d}    •    "
             f"Axial slice {cut[2]} (RAS)    •    Matched error scales", fontsize=11, color="#3b5569")
    for row, (arrays, title, limits, cap) in enumerate([
        (fields, "Bias field", (.84, 1.18), .00002),
        (intensities, "Corrected T1", (0, np.percentile(intensities[0][mask], 99.8)), .015),
    ]):
        reference = arrays[0][cut].T
        for col, label in enumerate(["FSL   /   "+title, "Before   /   |error|", "After   /   |error|"]):
            view = arrays[col][cut].T
            ax = axes[row, col]
            ax.set_facecolor("#e9eef1")
            if col:
                values = np.ma.masked_where(~fg, abs(view-reference))
                shown = ax.imshow(values, cmap="inferno", vmin=0, vmax=cap,
                                  origin="lower", aspect=ratio, interpolation="nearest")
            else:
                ax.imshow(np.ma.masked_where(~fg, reference), cmap="gray",
                          vmin=limits[0], vmax=limits[1], aspect=ratio,
                          origin="lower", interpolation="nearest")
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_visible(False)
            ax.set_title(label, weight="bold", fontsize=11, color="#19344c")
        bar = fig.colorbar(shown, ax=axes[row, 2], fraction=.045, pad=.025, shrink=.81,
                           ticks=[0, cap/2, cap])
        bar.ax.tick_params(labelsize=9)
        bar.formatter.set_useOffset(False)
    fig.text(.046, .03, "Absolute error relative to FSL    •    Black = 0    •    "
             "Values above the colour limit are clipped for display only.",
             fontsize=10, color="#3b5569")
    fig.savefig(args.out, dpi=150)


if __name__ == "__main__":
    main()
