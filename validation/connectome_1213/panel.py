"""Plot a matched public T1w parcellation, three operators and absolute errors."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import nibabel as nib
import numpy as np

from validation.connectome_1213.anatomy import NAMES, paths


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cpu", type=Path, required=True)
    parser.add_argument("--gpu", type=Path, required=True)
    parser.add_argument("--subject", default="sub-06")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    fig, axes = plt.subplots(3, 3, figsize=(10.4, 9.2), constrained_layout=True)
    tissue = ListedColormap(["#090f1b", "#5395c2", "#e4ae65", "#e7eaf0", "#497e69", "#be4c45"])
    atlas = ListedColormap(["#090f1b", *[plt.cm.tab20((i*7) % 20) for i in range(84)]])
    settings = [("5 tissue channels", tissue, 5), ("GM / WM interface", "gray", 1),
                ("84-node atlas", atlas, 84)]
    for row, (name, (label, cmap, limit)) in enumerate(zip(NAMES, settings)):
        images = []
        for col, root in enumerate((args.cpu, args.gpu)):
            image = nib.as_closest_canonical(nib.load(paths(root / args.subject)[name]))
            data = np.asarray(image.dataobj)[:, :, image.shape[2]//2].astype(float)
            images.append(data)
            view = data @ np.arange(1, 6) if name == "five" else data
            axes[row, col].imshow(view.T, cmap=cmap, vmin=0, vmax=limit,
                                  origin="lower", interpolation="nearest")
        diff = np.abs(images[0]-images[1])
        if name == "five":
            diff = diff.max(axis=2)
        peak = float(diff.max())
        axes[row, 2].imshow(diff.T, cmap="inferno", vmin=0, vmax=peak or 1,
                            origin="lower", interpolation="nearest")
        axes[row, 2].set_xlabel(f"Maximum absolute error on slice = {peak:.3g}")
        axes[row, 0].set_ylabel(label, fontsize=12)
        for axis in axes[row]:
            axis.set_xticks([])
            axis.set_yticks([])
    for col, title in enumerate(("MRtrix3 CPU", "FNIT H200", "Absolute error")):
        axes[0, col].set_title(title, fontsize=13)
    fig.suptitle(f"OpenNeuro ds000114    /    {args.subject}    /    same FreeSurfer input",
                 fontsize=15)
    fig.savefig(args.out, dpi=145)
    plt.close(fig)


if __name__ == "__main__":
    main()
