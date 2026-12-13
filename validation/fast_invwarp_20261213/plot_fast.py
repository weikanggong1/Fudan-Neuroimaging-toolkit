"""Plot GM fractions and mixel disagreements from the scored FAST outputs."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("old", "new", "reference", "output"):
        parser.add_argument("--" + flag, type=Path, required=True)
    parser.add_argument("--case", default=6, type=int, choices=range(1, 11))
    args = parser.parse_args()
    case = f"sub-{args.case:02d}"
    bases = (args.reference / case / "FNIT_fslfast" / "native",
             args.old / case / "fnit", args.new / case / "fnit")

    def images(key):
        return [nib.as_closest_canonical(nib.load(f"{stem}_{key}.nii")) for stem in bases]

    gm = images("pve_1")
    labels = images("mixeltype")
    fractions = np.stack([np.asarray(im.dataobj) for im in gm])
    codes = np.stack([np.asarray(im.dataobj) for im in labels])
    extent = np.argwhere(fractions[0] > 0)
    lo = np.maximum(0, extent.min(0) - 3)
    hi = extent.max(0) + 4
    z = int(round((lo[2] + hi[2] - 1) / 2))
    spacing = gm[0].header.get_zooms()
    ratio = spacing[1] / spacing[0]
    region = (slice(lo[0], hi[0]), slice(lo[1], hi[1]), z)
    mismatch = codes[1:] != codes[:1]
    color = "#f05b36"
    fig = plt.figure(figsize=(11.4, 7.65), facecolor="white")
    grid = fig.add_gridspec(2, 3, top=0.85, bottom=0.076, left=0.038, right=0.96,
                            hspace=0.27, wspace=0.16)
    fig.text(0.04, 0.94, "FAST    /    Grey matter and mixed tissue labels",
             fontsize=19, weight="bold", color="#14314c")
    fig.text(0.04, 0.898, f"OpenNeuro ds000114    •    Case {args.case:02d}    •    "
             f"Axial slice {z} (RAS, zero based)    •    GM fraction 0 to 1",
             fontsize=11, color="#455b71")
    titles = ["FSL FAST", "FNIT before", "FNIT after"]
    for i in range(3):
        ax = fig.add_subplot(grid[0, i])
        ax.imshow(fractions[i][region].T, origin="lower", cmap="gray", vmin=0, vmax=1,
                  aspect=ratio, interpolation="nearest")
        ax.set_title(titles[i], color="#14314c", weight="bold", fontsize=12)
        ax.set_axis_off()
    for i in range(2):
        ax = fig.add_subplot(grid[1, i])
        diff = mismatch[i][region].T
        ax.imshow(fractions[0][region].T, origin="lower", cmap="gray", vmin=0, vmax=1.55,
                  aspect=ratio, interpolation="nearest")
        ax.imshow(np.ma.masked_where(~diff, diff), cmap=ListedColormap([color]),
                  origin="lower", aspect=ratio, interpolation="nearest")
        ax.set_title(f"{titles[i+1]}   /   {diff.sum():,} voxels", color="#14314c",
                     weight="bold", fontsize=11)
        ax.set_axis_off()
    ax = fig.add_subplot(grid[1, 2])
    ax.set_title("Mixel Dice   /   all 10 cases", color="#14314c", fontsize=11, weight="bold")
    stats = []
    for directory in (args.old, args.new):
        doc = json.loads((directory / "results.json").read_text())
        if not doc["complete"] or doc["cases"] != list(range(1, 11)):
            raise ValueError("Expected complete cases 1 to 10")
        stats.append([row["masked"]["mixeltype"]["dice_including_csf"] for row in doc["rows"]])
    for a, b in zip(*stats):
        ax.plot([0, 1], [a, b], lw=1.1, color="#97abb9", zorder=1)
    for i, c in enumerate(("#b84522", "#00756f")):
        ax.scatter(np.repeat(i, 10), stats[i], color=c, s=20, zorder=2)
    ax.set_xticks([0, 1], ["Before", "After"])
    ax.set_xlim(-0.2, 1.2)
    ax.set_ylim(min(*stats[0], *stats[1]) - 0.015, 1.007)
    ax.grid(axis="y", color="#e6ebef")
    ax.spines[["left", "top", "right"]].set_visible(False)
    ax.tick_params(length=0, colors="#455b71")
    fig.legend(handles=[Patch(facecolor=color, label="Mixel label differs from FSL on this slice")],
               loc="lower left", bbox_to_anchor=(0.04, 0.006), frameon=False, fontsize=10)
    fig.text(0.95, 0.032, "Dice includes pure CSF within the brain", ha="right",
             fontsize=10, color="#455b71")
    fig.savefig(args.output, dpi=170)
    print("Whole volume label differences", mismatch.sum(axis=(1, 2, 3)).tolist())


if __name__ == "__main__":
    main()
