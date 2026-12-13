"""Plot public BOLD slices and measured errors from compare.py local QA volumes."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--data", type=Path, required=True)
parser.add_argument("--results", type=Path, required=True)
parser.add_argument("--out", type=Path, required=True)
args = parser.parse_args()
fig, axes = plt.subplots(2, 4, figsize=(11.7, 6.4))
fig.subplots_adjust(left=.073, right=.908, top=.9, bottom=.102, wspace=.025, hspace=.035)
for row, number in enumerate((8, 1)):
    subject = f"sub-{number:02d}"
    folder = args.data if (args.data / subject).is_dir() else args.data / f"batch{(number-1)%5+1}"
    ref = nib.load(folder / subject / "FNIT_fnirt/1/first.nii").get_fdata()
    old, new = [nib.load(args.results / f"spline-{number}-{label}-qc.nii").get_fdata()
                for label in ("old", "new")]
    z = 16
    for axis, array, title in zip(axes[row], (ref, old[..., 0], new[..., 0], new[..., 1]),
                                  ("BOLD reference", "Previous vs FSL", "Updated vs FSL", "Updated round trip")):
        is_ref = array is ref
        im = axis.imshow(array[:, :, z].T, origin="lower", cmap="gray" if is_ref else "magma",
                         interpolation="nearest", vmin=0, vmax=np.percentile(ref, 99.7) if is_ref else .3)
        axis.set_xticks([])
        axis.set_yticks([])
        for edge in axis.spines.values():
            edge.set_visible(False)
        if not row:
            axis.set_title(title, fontsize=12, pad=10)
    axes[row, 0].set_ylabel(f"Case {number:02d}", fontsize=12, labelpad=13)
bar = fig.colorbar(im, cax=fig.add_axes((.926, .102, .014, .798)), extend="max")
bar.set_label("Vector distance (mm)", fontsize=11)
fig.text(.073, .035, "Axial slice 16   /   Same scale for all error maps. Brighter voxels exceed the displayed range of 0.30 mm.",
         color="#38485a", fontsize=10)
fig.savefig(args.out, dpi=165, bbox_inches="tight", pad_inches=.14)
