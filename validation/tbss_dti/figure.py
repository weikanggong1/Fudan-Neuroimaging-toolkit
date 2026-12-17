"""Plot aggregate absolute errors only, without displaying individual images."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    cases = sorted(path.parent.name for path in (args.root / "native").glob("*/receipt.json"))
    if len(cases) != 10 or not (args.root / "accuracy/medians.csv").exists():
        raise ValueError("Complete paired scoring for ten participants first")
    levels = [-8, 10, 28]
    figure, axes = plt.subplots(3, 3, figsize=(8.1, 8.9), facecolor="white")
    figure.subplots_adjust(left=.12, right=.82, bottom=.045, top=.865, wspace=.04, hspace=.045)
    labels = ["FA", "MD", "MO"]
    for r, name in enumerate(labels):
        error = None
        for identifier in cases:
            current = nib.load(args.root / "native" / identifier / (name + "_2.nii.gz"))
            compare = nib.load(args.root / "reference" / identifier / (name + "_2.nii.gz"))
            if not np.allclose(current.affine, compare.affine) or current.shape != compare.shape:
                raise ValueError("Inconsistent MNI grids")
            values = np.abs(np.asarray(current.dataobj, float) - np.asarray(compare.dataobj, float))
            if not np.isfinite(values).all():
                raise ValueError("Non-finite map error")
            error = values if error is None else error + values
        error *= (1000 if name == "MD" else 1) / len(cases)
        cap = [.035, .11, .16][r]
        for c, zz in enumerate(levels):
            ax = axes[r, c]
            index = int(round((zz - current.affine[2, 3]) / current.affine[2, 2]))
            layer = error[5:-5, 8:-9, index].T
            frame = ax.imshow(layer, origin="lower", cmap="magma", vmin=0, vmax=cap, interpolation="nearest")
            ax.set(xticks=[], yticks=[])
            if r == 0:
                ax.set_title(f"z = {zz} mm", fontsize=11, color="#163041", pad=10)
            if c == 0:
                ax.set_ylabel(name if name != "MD" else "MD  (10⁻³ mm²/s)",
                              color="#163041", fontsize=11, labelpad=11, fontweight="bold")
            for spine in ax.spines.values():
                spine.set_visible(False)
        bounds = axes[r, 2].get_position()
        colorax = figure.add_axes([.85, bounds.y0 + .015, .016, bounds.height - .03])
        scale = figure.colorbar(frame, cax=colorax, ticks=np.linspace(0, cap, 3))
        scale.ax.tick_params(labelsize=9, colors="#163041")
        scale.outline.set_visible(False)
    figure.text(.12, .962, "DTI registration  |  Mean absolute difference",
                color="#163041", fontsize=16, fontweight="bold", va="top")
    figure.text(.12, .925, "FNIT and FSL   ·   Same six scalar inputs   ·   MNI 2 mm   ·   10 participants",
                color="#465f6d", fontsize=10, va="top")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(args.out, dpi=155, metadata={"Software": "FNIT"})
    plt.close(figure)


if __name__ == "__main__":
    main()
