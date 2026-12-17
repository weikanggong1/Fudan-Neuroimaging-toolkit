"""Summarise per-subject FA to FMRIB58 registration fidelity on matched grids."""
import argparse
import csv
from pathlib import Path

import nibabel as nib
import numpy as np

MEASURES = ("FA", "MD", "MO", "L1", "L2", "L3")


def read(path, affine=None):
    image = nib.load(path)
    if (image.shape != (91, 109, 91) or
            not np.allclose(image.header.get_zooms(), 2.0, atol=1e-5) or
            (affine is not None and not np.allclose(image.affine, affine, atol=1e-5))):
        raise ValueError(f"Incompatible MNI grid: {path}")
    data = image.get_fdata()
    if not np.isfinite(data).all():
        raise ValueError(f"Nonfinite data: {path}")
    return data, image.affine


def compare(reference, candidate):
    for index in range(1, 11):
        subject = f"sub-{index:02d}"
        fa, affine = read(reference / subject / "FA_MNI.nii.gz")
        keep = fa > 0
        if not keep.any():
            raise ValueError("Empty reference foreground")
        for key in MEASURES:
            name = f"{key}_MNI.nii.gz"
            y = read(reference / subject / name, affine)[0][keep]
            for profile in ("bip", "fmrib58"):
                x = read(candidate / subject / profile / name, affine)[0][keep]
                if x.std() == 0 or y.std() == 0:
                    raise ValueError("Undefined correlation")
                yield index, profile, key, x.size, np.corrcoef(x, y)[0, 1], np.abs(x-y).mean()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("reference", "candidate", "csv"):
        parser.add_argument("--" + key, type=Path, required=True)
    args = parser.parse_args()
    rows = list(compare(args.reference, args.candidate))
    with args.csv.open("x", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["index", "profile", "metric", "n", "r", "mae"])
        writer.writerows(rows)

