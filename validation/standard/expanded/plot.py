"""Plot matched central slices. No original raw images or identifiers are written."""

import argparse
from pathlib import Path

import matplotlib
import nibabel as nib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def data(path, index=None):
    image = nib.load(path)
    return np.asarray(
        image.dataobj if index is None else image.dataobj[..., index], dtype=np.float64
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runs", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    s = "sub-01"
    rows = []
    for key, title, unit in [
        ("mc184", "Motion correction", "BOLD intensity"),
        ("paths", "Tract density", "log(1 + count)"),
        ("vbm", "Modulated GM", "GM intensity"),
    ]:
        if key == "mc184":
            x, y = [data(a.runs / key / s / (side + ".nii"), 91) for side in ("fnit", "native")]
        elif key == "paths":
            x, y = [
                np.log1p(data(a.runs / key / s / side / name))
                for side, name in [("fnit", "fdt_paths.nii.gz"), ("native", "fdt_paths.nii")]
            ]
        else:
            x, y = [
                data(a.runs / ("vbm-" + side) / s / "T1_GM_to_template_GM_mod.nii.gz")
                for side in ("gpu", "native")
            ]
        z = x.shape[2] // 2
        rows.append((title, unit, x[:, :, z].T, y[:, :, z].T))
    fig, axes = plt.subplots(3, 3, figsize=(10, 9))
    fig.patch.set_facecolor("#f4f7fa")
    for j, title in enumerate(["FNIT · H200", "Original · CPU", "Absolute difference"]):
        axes[0, j].set_title(title, color="#143954", weight="bold", fontsize=12, pad=12)
    for i, (title, unit, x, y) in enumerate(rows):
        cap = max(float(np.max(y)), 1e-8)
        for j, arr in enumerate([x, y, abs(x - y)]):
            ax = axes[i, j]
            ax.set_xticks([])
            ax.set_yticks([])
            for edge in ax.spines.values():
                edge.set_visible(False)
            m = ax.imshow(
                arr,
                origin="lower",
                interpolation="nearest",
                cmap="inferno" if j == 2 else "gray",
                vmin=0,
                vmax=max(float(arr.max()), 1e-8) if j == 2 else cap,
            )
            if j == 0:
                ax.set_ylabel(title + "\n" + unit, color="#143954", fontsize=10)
            if j == 2:
                fig.colorbar(m, ax=ax, shrink=0.78, pad=0.04, format="%.2g")
    fig.tight_layout(pad=1.2)
    fig.savefig(a.out, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
