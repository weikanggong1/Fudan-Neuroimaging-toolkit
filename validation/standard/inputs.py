"""Prepare identical inputs outside the timed region. All images come from one visit."""
import json
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy import ndimage

from .anatomy import digest


def foreground(data):
    # Otsu on clipped intensities, then the largest 3-D component.
    high = np.percentile(data, 99.5)
    if not (high > 0 and np.isfinite(data).all()):
        raise ValueError("invalid image intensities")
    hist, edges = np.histogram(np.clip(data, 0, high), range=(0, high), bins=256)
    weight = hist.cumsum()[:-1].astype(float) / data.size
    mass = np.cumsum(hist * np.arange(256)) / data.size
    score = (mass[-1] * weight - mass[:-1])**2 / np.maximum(weight * (1-weight), 1e-16)
    regions, n = ndimage.label(data > edges[score.argmax()+1])
    if not n:
        raise ValueError("empty intensity mask")
    largest = np.bincount(regions.ravel())[1:].argmax()+1
    return ndimage.binary_fill_holes(regions == largest)


def save(data, source, dest):
    image = nib.Nifti1Image(data, source.affine, source.header.copy())
    image.set_data_dtype(data.dtype)
    nib.save(image, dest)
    return str(dest)


def prepare(root, work, subject):
    def raw(s):
        return root / s / "ses-test"

    def t1(s):
        return raw(s) / "anat" / f"{s}_ses-test_T1w.nii.gz"

    stem = f"{subject}_ses-test"
    dwi = raw(subject) / "dwi" / f"{stem}_dwi"
    bold = raw(subject) / "func" / f"{stem}_task-fingerfootlips_bold.nii.gz"
    files = dict(raw_t1=t1(subject), raw_bold=bold, raw_dwi=dwi.with_suffix(".nii.gz"),
                 bvec=dwi.with_suffix(".bvec"), bval=dwi.with_suffix(".bval"),
                 fixed=t1("sub-02" if subject == "sub-01" else "sub-01"))
    source = {k: str(p) for k, p in files.items() if k != "fixed" or p.exists()}
    hashes = {k: digest(p) for k, p in source.items()}
    folder = work / subject
    folder.mkdir(parents=True, exist_ok=True)
    receipt = folder / "inputs.json"
    if receipt.exists():
        previous = json.loads(receipt.read_text())
        if previous["sha256"] != hashes or previous["recipe"] != digest(__file__):
            raise ValueError(f"Input or recipe changed. Use a new output folder for {subject}")
        if any(previous["files"].get(k) != p for k, p in source.items()):
            raise ValueError("Use a fresh cache for a different dataset root")
        check = previous["derived"]
        if all(digest(previous["files"][k]) == value for k, value in check.items()):
            return previous["files"]
        raise ValueError("Cached input checksum mismatch")
    values = dict(source)
    for key in ("t1", "bold", "dwi"):
        image = nib.load(source["raw_" + key])
        x = image.get_fdata(dtype=np.float32)
        if not np.isfinite(x).all() or abs(np.linalg.det(image.affine[:3, :3])) < 1e-8:
            raise ValueError(f"non-finite data or singular affine in {key}")
        values[key] = save(x, image, folder / f"{key}.nii")
        if key == "bold":
            if x.ndim != 4 or x.shape[-1] < 10:
                raise ValueError("BOLD requires at least 10 frames")
            mean = x.mean(-1)
            values["bold_mean"] = save(mean, image, folder / "mean.nii")
            values["bold_short"] = save(x[..., :10], image, folder / "motion.nii")
            mask = (foreground(mean) & (x.std(axis=-1) > 0)).astype(np.uint8)
            values["bold_mask"] = save(mask, image, folder / "bold_mask.nii")
        if key == "dwi":
            b = np.loadtxt(source["bval"]).ravel()
            g = np.loadtxt(source["bvec"])
            if (x.ndim != 4 or x.shape[3] != len(b) or g.shape != (3, len(b))
                    or not np.isfinite(g).all() or not np.isfinite(b).all()
                    or not np.any(b < 50) or np.sum(b >= 50) < 6):
                raise ValueError("DWI gradients do not match the image")
            mean = x[..., b < 50].mean(-1)
            values["b0"] = save(mean, image, folder / "b0.nii")
            values["b0_mask"] = save(foreground(np.minimum(mean, np.percentile(mean, 90))).astype(np.uint8), image, folder / "mask.nii")
        del x, image
    derived = {k: digest(p) for k, p in values.items() if k not in source}
    receipt.write_text(json.dumps(dict(sha256=hashes, recipe=digest(__file__),
                                       derived=derived, files=values), indent=2))
    return values
