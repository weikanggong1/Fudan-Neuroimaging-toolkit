"""Render only group average error maps in mask space. No individual T1 is shown."""
from __future__ import annotations

import argparse
import csv
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
from compare import read


def plot(mask_path, manifest, output):
    mask_image = nib.load(mask_path)
    if mask_image.ndim != 3 or not np.allclose(mask_image.affine[:3, :3], np.diag([-1., 1., 1.])):
        raise ValueError("Use a LAS-axis 1 mm MNI mask")
    mask = np.asarray(mask_image.dataobj) > 0.5
    slices = np.rint(np.array([4, 24, 44]) - mask_image.affine[2, 3]).astype(int)
    if min(slices) < 0 or max(slices) >= mask.shape[2]:
        raise ValueError("Requested axial levels are not present")
    support = mask[:, :, slices]
    accumulated = np.zeros((4,) + support.shape, dtype=np.float64)
    with manifest.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream, delimiter="\t"))
    if not rows:
        raise ValueError("The input manifest needs at least one paired record")
    for row in rows:
        for k, key in enumerate(("warp", "jacobian")):
            def sample(name):
                array = read(manifest.parent / row[name + "_" + key], mask_image, key == "warp")
                return array[:, :, slices]
            reference = sample("reference")
            for j, method in enumerate(("linear", "spline")):
                delta = sample(method) - reference
                accumulated[2*k+j] += np.linalg.norm(delta, axis=-1) if not k else np.abs(delta)
    accumulated /= len(rows)
    accumulated[:, ~support] = np.nan
    fig, axes = plt.subplots(3, 4, figsize=(10, 8), layout="constrained")
    for col, title in enumerate(("Linear  |Δx|  mm", "Spline  |Δx|  mm",
                                 "Linear  |ΔJ|", "Spline  |ΔJ|")):
        pair = 2 * (col // 2)
        high = np.nanpercentile(accumulated[pair:pair+2], 99.5)
        for level, z in enumerate((4, 24, 44)):
            ax = axes[level, col]
            view = ax.imshow(accumulated[col, :, :, level].T, origin="lower",
                             cmap="inferno" if col < 2 else "viridis",
                             interpolation="none", vmin=0, vmax=high)
            if level == 0:
                ax.set_title(title, fontweight="bold")
            if col == 0:
                ax.set_ylabel(f"z = +{z} mm")
            ax.set(xticks=[], yticks=[])
            for border in ax.spines.values():
                border.set_visible(False)
        if col % 2:
            fig.colorbar(view, ax=axes[:,col-1:col+1], location="bottom",
                         fraction=.055, aspect=30)
    fig.suptitle(f"Mean absolute error against FSL spline | {len(rows)} paired T1 scans", fontsize=14)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--mask", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    arguments = parser.parse_args()
    plot(arguments.mask, arguments.manifest, arguments.out)
