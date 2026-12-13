"""Render the existing two-arm results, without fitting or resampling."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np

from fnit._transforms import load_lta
from validation.standard.metrics import compare


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("wmh", "rigid", "hybrid", "dictionary", "out"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--subject", default="sub-06")
    args = parser.parse_args()

    def outputs(dataset, name):
        return dataset / args.subject / ("FNIT_" + name) / "1"

    w = outputs(args.wmh, "WMHSynthSeg")
    wmh = [np.asarray(nib.load(w / (label + ".nii.gz")).dataobj)
           for label in ("native", "fnit")]
    diff = wmh[0] != wmh[1]
    z = int(np.argmax(diff.sum(axis=(0, 1))))
    fig, axes = plt.subplots(2, 3, figsize=(12, 7.5), constrained_layout=True)
    for axis, data, title in zip(axes[0], wmh, ("FreeSurfer CPU", "FNIT H200")):
        axis.imshow(data[:, :, z].T, origin="lower", cmap="viridis", vmin=0, vmax=85,
                    interpolation="nearest")
        axis.set_title(title)
        axis.axis("off")
    axes[0, 2].imshow(wmh[0][:, :, z].T, origin="lower", cmap="Greys", vmin=0, vmax=85)
    x, y = np.nonzero(diff[:, :, z])
    axes[0, 2].scatter(x, y, facecolors="none", edgecolors="#b62120", s=60)
    axes[0, 2].set_title(f"WMH + anatomy, z={z} / {len(x)} changed")
    axes[0, 2].axis("off")

    # Same 125 physical locations as validation.standard.robust.compare_lta.
    r = outputs(args.rigid, "mri_robust_register")
    ref = load_lta(r / "native.lta")
    cols = [np.linspace(0, size - 1, 5) for size in ref.source.shape]
    vox = np.stack(np.meshgrid(*cols, indexing="ij"), axis=-1).reshape(-1, 3)
    mm = nib.affines.apply_affine(ref.source.affine, vox)
    for arm, color, name in [(args.rigid, "#007870", "CUDA QR"),
                             (args.hybrid, "#b35626", "Ordered CPU IRLS")]:
        path = outputs(arm, "mri_robust_register")
        result = load_lta(path / "fnit.lta")
        error = np.linalg.norm(nib.affines.apply_affine(result.matrix, mm)
                               - nib.affines.apply_affine(ref.matrix, mm), axis=1)
        axes[1, 0].plot(np.sort(error), color=color, label=name)
    axes[1, 0].set(title="Rigid transform vs. FreeSurfer", xlabel="Sorted point",
                   ylabel="Euclidean distance (mm)")
    axes[1, 0].legend(frameon=False)
    d = outputs(args.dictionary, "dictionary_learning")
    metric = compare(d / "fnit.npy", d / "native.npy", "atoms")
    atoms = np.load(d / "fnit.npy", allow_pickle=False)
    matched = np.load(d / "native.npy", allow_pickle=False)[metric["permutation"]]
    matched *= np.sign(metric["signed_r"])[:, None]
    axes[1, 1].plot(matched[0], color="#b35626", lw=2, label="sklearn CPU")
    axes[1, 1].plot(atoms[0], color="#007870", ls="--", label="FNIT H200")
    axes[1, 1].set(title="Dictionary / matched atom 1", xlabel="Frame", ylabel="Normalized value")
    axes[1, 1].legend(frameon=False)
    axes[1, 2].plot(np.max(abs(atoms - matched), axis=0), color="#007870")
    axes[1, 2].set(title="All 8 matched atoms", xlabel="Frame", ylabel="Maximum absolute error")
    fig.suptitle("OpenNeuro ds000114  /  " + args.subject + "  /  ses-test", fontsize=16)
    fig.savefig(args.out, dpi=145)
    plt.close(fig)


if __name__ == "__main__":
    main()
