"""Score two EDDY output directories on the independent 117-frame FSL reference."""

import argparse
import hashlib
import json
from pathlib import Path

import nibabel as nib
import numpy as np


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def score(reference, baseline, candidate):
    if len({folder.resolve(strict=True) for folder in (reference, baseline, candidate)}) != 3:
        raise ValueError("Expected three independent output directories")
    mask_file = reference / "nodif_brain_mask.nii.gz"
    mask_image = nib.load(mask_file)
    mask = np.asarray(mask_image.dataobj) > 0
    if mask.ndim != 3 or not mask.any():
        raise ValueError("Empty or invalid reference mask")

    def read(folder):
        image = nib.load(folder / "data.nii.gz")
        if image.shape != (*mask.shape, 117) or not np.allclose(
            image.affine, mask_image.affine, rtol=0, atol=1e-4
        ):
            raise ValueError("Unexpected grid or frame count")
        values = np.asarray(image.dataobj, dtype=np.float32)
        flags = np.loadtxt(folder / "data.eddy_outlier_map", skiprows=1)
        if (flags.shape != (117, mask.shape[2]) or not np.isin(flags, (0, 1)).all()
                or not np.isfinite(values).all()):
            raise ValueError("Invalid outlier table or nonfinite image")
        return values.T[:, mask.T], flags.astype(bool)

    ref, expected = read(reference)
    report = dict(reference_sha256=digest(reference / "data.nii.gz"),
                  reference_mask_sha256=digest(mask_file), voxels=int(mask.sum()))
    for name, folder in (("baseline", baseline), ("final", candidate)):
        values, flags = read(folder)
        diff = np.abs(values - ref)
        report[name] = dict(
            r=float(np.corrcoef(ref.ravel(), values.ravel())[0, 1]),
            mae=float(diff.mean(dtype=np.float64)),
            max_error=float(diff.max()),
            abs_over_1000=int((np.abs(values) > 1000).sum()),
            tp=int((expected & flags).sum()),
            fp=int((~expected & flags).sum()),
            fn=int((expected & ~flags).sum()),
            output_sha=digest(folder / "data.nii.gz"),
            final_outlier_sha256=digest(folder / "data.eddy_outlier_map"),
        )
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("reference", "baseline", "candidate"):
        parser.add_argument("--" + key, type=Path, required=True)
    print(json.dumps(score(**vars(parser.parse_args())), allow_nan=False, indent=2))
