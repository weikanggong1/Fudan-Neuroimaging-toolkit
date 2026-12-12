"""Plot three central axial sections from a verified standard subject."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
from .anatomy import digest


def render(scans, output):
    fig, axes = plt.subplots(3, 3, figsize=(9.3, 9.0), facecolor="white")
    fig.subplots_adjust(left=.12, right=.90, top=.866, bottom=.08, hspace=.22, wspace=.045)
    fig.text(.065, .955, "FNIT  /  Paired image checks", fontsize=20, weight="bold", color="#15344a")
    fig.text(.065, .915, "OpenNeuro ds000114   •   ses-test   •   central axial slices in RAS orientation",
             fontsize=11, color="#426277")
    for col, heading in enumerate(("Original software", "FNIT", "Absolute difference")):
        axes[0, col].set_title(heading, pad=9, color="#15344a", fontsize=12)
    for index, (title, path, key, frame) in enumerate(scans):
        record = json.loads(path.read_text())
        item = record["metrics"][key]
        slices = []
        for role in ("reference", "candidate"):
            filename = path.parent / item[role+"_file"]
            if digest(filename) != item[role+"_sha256"]:
                raise ValueError(f"File changed: {filename}")
            im = nib.as_closest_canonical(nib.load(filename))
            z = im.shape[2] // 2
            values = np.asarray(im.dataobj, np.float64)
            plane = values[:, :, z] if frame is None else values[:, :, z, frame]
            slices.append(plane.T)
        original, candidate = slices
        difference = abs(original-candidate)
        aspect = im.header.get_zooms()[1] / im.header.get_zooms()[0]
        bound = max(float(difference.max()), 1e-12)
        vmax = max(np.percentile(original, 99.9), 1e-9)
        for j, plane in enumerate([original, candidate, difference]):
            ax = axes[index, j]
            shown = ax.imshow(plane, origin="lower", cmap="magma" if j==2 else "gray",
                              vmin=0, vmax=bound if j==2 else vmax, interpolation="nearest",
                              aspect=aspect)
            ax.axis("off")
            if j==2:
                bar = fig.colorbar(shown, ax=ax, ticks=[0, bound/2, bound], fraction=.035, pad=.03)
                bar.ax.set_yticklabels(["0", f"{bound/2:.2g}", f"{bound:.2g}"], fontsize=9)
                bar.outline.set_visible(False)
        y = (axes[index, 0].get_position().y0+axes[index, 0].get_position().y1)/2
        fig.text(.068, y, title, ha="center", va="center", fontsize=10, color="#1a435b", weight="bold")
    fig.text(.065, .027, "Each row shares one intensity scale across methods. Color bars show the full slice range.",
             color="#426277", fontsize=10)
    fig.savefig(output, dpi=165)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--subject", default="sub-01")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    folder = args.root / args.subject
    render([("T1w\nGM PVE", folder/"FNIT_fslfast/1/record.json", "pve_1", None),
            ("DWI\nFA", folder/"FNIT_dtifit/1/record.json", "FA", None),
            ("BOLD\nframe 1", folder/"FNIT_mcflirt/1/record.json", "warped", 0)], args.out)
