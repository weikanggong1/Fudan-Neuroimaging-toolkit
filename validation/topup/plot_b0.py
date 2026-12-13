"""Plot masked time-mean absolute differences from the same AP data on a fixed slice."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np


def read(path, mask, reference_affine):
    image = nib.load(path / "eddy/data.nii.gz")
    if image.shape != (*mask.shape, 117) or not np.allclose(
        image.affine, reference_affine, atol=1e-4, rtol=0
    ):
        raise ValueError("Expected 117 frames on the reference grid")
    data = image.get_fdata(dtype=np.float32)
    if not np.isfinite(data).all():
        raise ValueError("Non-finite image")
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--row", nargs=4, action="append", required=True,
                        metavar=("LABEL", "REFERENCE", "BEFORE", "AFTER"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    fig, axes = plt.subplots(len(args.row), 3, figsize=(10, 3 * len(args.row) + 1.35),
                             squeeze=False, facecolor="#111b2a")
    fig.subplots_adjust(left=0.085, right=0.88, top=0.83, bottom=0.085, wspace=0.045, hspace=0.09)
    fig.text(0.054, 0.945, "EDDY   /   Effect of the b0 reference frame", color="white",
             fontsize=17, weight="bold", va="center")
    fig.text(0.054, 0.90, "117 volumes    |    Identical fixed brain mask and intensity scale for each comparison",
             fontsize=10, color="#c0cfdf")
    for ax, label in zip(axes[0], ["FSL reference mean", "Before   /   mean |error|", "After   /   mean |error|"]):
        ax.set_title(label, fontsize=11, color="white", pad=10)
    for row, (name, ref, before, after) in zip(axes, args.row):
        image = nib.load(Path(ref) / "eddy/nodif_brain_mask.nii.gz")
        mask = image.get_fdata() > 0
        z = int(np.median(np.where(mask)[2]))
        reference = read(Path(ref), mask, image.affine)[:, :, z, :]
        keep = mask[:, :, z]
        for i, ax in enumerate(row):
            ax.set_xticks([])
            ax.set_yticks([])
            ax.set_facecolor("#080f1a")
            for spine in ax.spines.values():
                spine.set_visible(False)
            if i == 0:
                signal = reference.mean(-1)
                ax.set_ylabel(name + "  |  z=" + str(z), color="white", fontsize=11, labelpad=9)
                ax.imshow(np.where(keep, signal, np.nan).T, origin="lower", cmap="gray",
                          interpolation="nearest", vmin=0, vmax=np.percentile(signal[keep], 99.5))
            else:
                candidate = read(Path((before, after)[i-1]), mask, image.affine)[:, :, z, :]
                error = np.abs(candidate-reference).mean(-1)
                heat = ax.imshow(np.where(keep, error, np.nan).T, origin="lower", cmap="inferno",
                                 interpolation="nearest", vmin=0, vmax=8)
    bar = fig.colorbar(heat, cax=fig.add_axes([0.904, 0.157, 0.016, 0.60]), extend="max")
    bar.ax.tick_params(colors="white", labelsize=9)
    bar.set_label("Signal units", color="white")
    bar.outline.set_visible(False)
    fig.savefig(args.out, dpi=170, facecolor=fig.get_facecolor())
    plt.close(fig)


if __name__ == "__main__":
    main()
