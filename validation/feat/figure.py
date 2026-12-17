"""Plot a selected local validation case. No input image is redistributed."""
from pathlib import Path
import argparse
import nibabel as nb
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path, help="One case under the validation results")
    parser.add_argument("png", type=Path)
    parser.add_argument("--variant", default="native")
    args = parser.parse_args()

    def load(path):
        return nb.load(args.folder / path).get_fdata(dtype=np.float32)

    columns = [
        ("Window mean", load("reference/reference.nii.gz"), load(args.variant + "/reference.nii.gz")),
        ("Strict mask", load("reference/strict.nii.gz"), load(args.variant + "/strict.nii.gz")),
        ("Rigid alignment", load("rigid/fsl.nii.gz"), load("rigid/fnit.nii.gz")),
    ]
    fig, axs = plt.subplots(3, 3, figsize=(8.5, 8.5), layout="constrained")
    for col, (title, ref, x) in enumerate(columns):
        k = int(np.argmax((ref > 0).sum((0, 1)))) if col == 1 else ref.shape[2] // 2
        limit = np.percentile(ref, 99.5)
        for row, part in enumerate([ref, x, abs(x-ref)]):
            ax = axs[row, col]
            sl = part[:, :, k].T
            vmax = limit if row < 2 else max(float(np.max(sl)), 1e-8)
            im = ax.imshow(sl, origin="lower", cmap="gray" if row < 2 else "inferno", vmin=0, vmax=vmax)
            ax.set_xticks([])
            ax.set_yticks([])
            if row == 0:
                ax.set_title(title)
            if col == 0:
                ax.set_ylabel(["FSL", "FNIT", "Absolute error"][row])
            if row == 2:
                fig.colorbar(im, ax=ax, shrink=.7)
    fig.savefig(args.png, dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    main()

