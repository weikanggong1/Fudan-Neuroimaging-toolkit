"""Plot the central axial plane from the first real crop and paired f2 scores."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np

from reference import digest, SEEDS


def plane(path, expected):
    if digest(path) != expected:
        raise ValueError(f"Output changed: {path}")
    img = nib.as_closest_canonical(nib.load(path))
    if img.shape != (8, 8, 8):
        raise ValueError("Unexpected crop")
    return img.get_fdata()[:, :, 4].T


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True, help="Candidate run root")
    p.add_argument("--reference", type=Path, required=True)
    p.add_argument("--reports", type=Path, required=True)
    p.add_argument("--image", type=Path, required=True)
    args = p.parse_args()
    fig = plt.figure(figsize=(11.8, 6), facecolor="white")
    fig.text(.045, .925, "BEDPOSTX   /   Secondary fibre fraction", fontsize=19,
             color="#17364A", weight="bold")
    fig.text(.045, .862, "OpenNeuro ds000114    •    Case 01, central 8 × 8 slice    •    Shared colour scale",
             fontsize=11, color="#425E70")
    grid = fig.add_gridspec(2, 5, left=.111, right=.97, bottom=.205, top=.755, hspace=.18,
                            wspace=.13, width_ratios=[1, 1, 1, .43, 2.3])
    ax = fig.add_subplot(grid[:, 4])
    for i, mode in enumerate(("short", "long")):
        entries = json.loads((args.reports/(mode+".json")).read_text())["cases"]
        entry = next(row for row in entries if row["case"] == 1)
        arrays = [plane(args.reference/mode/"01"/str(seed)/"mean_f2samples.nii",
                        entry["reference"][j]["maps"]["f2"]) for j, seed in enumerate(SEEDS)]
        key = "mean_f2samples.nii.gz"
        arrays.append(plane(args.out/mode/"01/candidate"/key, entry["output_sha256"][key]))
        for col, array in enumerate(arrays):
            sub = fig.add_subplot(grid[i, col])
            image = sub.imshow(array, origin="lower", interpolation="nearest", cmap="viridis",
                               vmin=0, vmax=.25)
            sub.set_xticks([])
            sub.set_yticks([])
            if i == 0:
                sub.set_title(["FSL seed 1", "FSL seed 2", "FNIT"][col], color="#17364A", pad=8)
            if col == 0:
                sub.set_ylabel(["200 + 200", "1,000 + 1,250"][i], labelpad=9, fontsize=10,
                               color="#17364A")
        for j, field in enumerate(("fnit", "fsl_repeat")):
            y = np.array([row["scores"]["f2"][field]["mae"] for row in entries])
            x = np.array([row["case"] for row in entries])
            label = ["FNIT vs FSL", "FSL vs FSL"][j] + "  /  " + mode
            ax.plot(x, y, marker=["o", "s"][j], lw=1.45, ms=4, linestyle=["-", "--"][j],
                    color=["#A34C1C", "#097E7D"][i], label=label)
    cb = fig.colorbar(image, cax=fig.add_axes([.124, .126, .384, .025]),
                      orientation="horizontal", extend="max")
    cb.set_ticks(np.arange(0, .26, .05))
    cb.set_label("Posterior mean f2")
    ax.set_title("All 512 voxels per case", color="#17364A", pad=8)
    ax.set_ylabel("Mean absolute difference in f2")
    ax.set_xlabel("Case")
    ax.set_xticks(np.arange(1, 11))
    ax.set_ylim(bottom=0)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#DCDFE6", lw=.75)
    ax.legend(frameon=False, fontsize=8, ncol=2, loc="upper center", bbox_to_anchor=(.5, -.16))
    fig.savefig(args.image, dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    main()
