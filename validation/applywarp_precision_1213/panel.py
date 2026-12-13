"""Render corresponding slices using identical display limits for each pair."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np

from benchmark import sha256


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--baseline", required=True, type=Path)
    parser.add_argument("--current", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    root = args.data / "batch1" if (args.data / "batch1").exists() else args.data
    target = root / "sub-01" / "FNIT_applywarp" / "1" / "native.nii"
    paths = [target]
    for folder in (args.baseline, args.current):
        report = json.loads((folder / "report.json").read_text())
        row = next(row for row in report["subjects"] if row["subject"] == "sub-01")
        candidate = folder / "sub-01.nii"
        if sha256(target) != row["reference_sha256"] or sha256(candidate) != row["candidate_sha256"]:
            raise ValueError("Image hash does not match paired measurement")
        paths.append(candidate)
    images = [nib.load(path).get_fdata() for path in paths]
    index = images[0].shape[2] // 2
    reference, old, new = [img[:, :, index].T for img in images]
    maps = [reference, new, np.abs(old-reference), np.abs(new-reference)]
    maxima = [np.max(maps[:2]), np.max(maps[2:])]
    titles = ["FSL", "FNIT", "Before |error|", "After |error|"]
    fig, axes = plt.subplots(1, 4, figsize=(12, 3.35), layout="constrained")
    for i, (axis, values, title) in enumerate(zip(axes, maps, titles)):
        artist = axis.imshow(values, origin="lower", cmap="gray" if i < 2 else "magma",
                             vmin=0, vmax=maxima[i // 2], interpolation="nearest")
        axis.set_title(title, fontsize=13)
        axis.set_axis_off()
        if i % 2:
            fig.colorbar(artist, ax=axes[i-1:i+1], location="bottom", shrink=.75,
                         label="T1w intensity" if i == 1 else "Absolute intensity difference")
    fig.suptitle(f"ApplyWarp  /  ds000114  /  sub-01  /  axial slice {index}", fontsize=14)
    fig.savefig(args.out, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
