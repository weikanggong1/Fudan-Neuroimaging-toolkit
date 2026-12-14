"""Diagnose saved fMRIPrep and FNIT registration choices without resampling images.

Run in the independent reference environment, which includes NiTransforms.
All distances are measured in RAS mm at the same six fiducial points.
"""

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

import nibabel as nib
import nitransforms as nt
import numpy as np

POINTS = np.array(
    [[70, 0, 0], [-70, 0, 0], [0, 70, 0], [0, -110, 0], [0, 0, 75], [0, 0, -45]], float
)


def itk_pull(path):
    """Read the affine transforms saved in the ITK LPS convention."""
    lines = path.read_text().splitlines()
    change = np.diag([-1, -1, 1, 1])
    result = []
    for i, line in enumerate(lines):
        if line.startswith("Parameters:"):
            values = np.fromstring(line.split(":")[1], sep=" ")
            center = np.fromstring(lines[i + 1].split(":")[1], sep=" ")
            if len(values) != 12 or len(center) != 3:
                raise ValueError("Expected a 3D affine")
            m = np.eye(4)
            m[:3, :3] = values[:9].reshape(3, 3)
            m[:3, 3] = values[9:] + center - m[:3, :3] @ center
            result.append(change @ m @ change)
    return np.array(result)


def scaled_mm_to_ras(image):
    """Map FLIRT scaled millimeters to world coordinates on one image grid."""
    axes = np.diag([*image.header.get_zooms()[:3], 1.0])
    if np.linalg.det(image.affine) > 0:
        axes[0, 3] = axes[0, 0] * (image.shape[0] - 1)
        axes[0, 0] *= -1
    return image.affine @ np.linalg.inv(axes)


def displacement(a, b):
    """Return the maximum Euclidean distance over the six points for each transform."""
    delta = a - b
    return np.linalg.norm(
        delta[..., :3, :3] @ POINTS.T + delta[..., :3, 3:], axis=-2
    ).max(-1)


def one(root, pattern):
    (file,) = root.glob(pattern)
    return file


def load(path):
    return json.loads(path.read_bytes())


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def compare(sub, seq, tag, runs, bids):
    cand = runs / "fmri" / seq / sub
    record = load(cand / "candidate.json")
    ref = runs / "fprep" / tag
    func = ref / "out" / sub / "ses-test/func"
    pair = load(runs / "fmri/score1" / seq / tag / "paired.json")
    if (
        pair["subject"] != sub
        or not pair["reference_acceptance"]["accepted"]
        or sha(cand / "candidate.json") != pair["sha256"]["candidate_receipt"]
        or sha(ref / "receipt.json") != pair["sha256"]["reference_receipt"]
    ):
        raise ValueError("Unverified run")
    for key in ("motion_pull", "bbr_matrix"):
        if sha(cand / record["paths"][key]) != record["outputs"][key]:
            raise ValueError("Transform checksum mismatch")
    t1 = nib.load(one(cand, "derivatives/*/*/anat/*brain_T1w.nii.gz"))
    epi = nib.load(one(bids / sub, "ses-test/func/*fingerfootlips_bold.nii.gz"))
    fwd = np.loadtxt(cand / record["paths"]["bbr_matrix"])
    fnit = np.linalg.inv(
        scaled_mm_to_ras(t1) @ fwd @ np.linalg.inv(scaled_mm_to_ras(epi))
    )
    (official,) = itk_pull(one(func, "*from-boldref_to-T1w*.txt"))
    a = np.load(cand / record["paths"]["motion_pull"], allow_pickle=False)
    b = itk_pull(one(func, "*from-orig_to-boldref*.txt"))
    if a.shape != b.shape or a.shape != (184, 4, 4):
        raise ValueError("Expected 184 pull transforms")
    work = one(ref / "work", "*/sub*/bold*/bold_fit_wf/bold_reg_wf/bbreg_wf")
    coreg = nt.linear.load(one(work, "mri_coreg/*.lta")).matrix
    bbr = nt.linear.load(one(work, "bbregister/*.lta")).matrix
    method = load(one(func, "*from-boldref_to-T1w*.json"))["GeneratedBy"][0]["Name"]
    distance = float(displacement(coreg, bbr))
    if method != ("mri_coreg" if distance > 15 else "bbregister"):
        raise ValueError("Recorded choice disagrees with the displacement rule")
    row = dict(
        subject=sub,
        official_method=method,
        official_candidate_difference_mm=distance,
        fnit_vs_official_coreg_mm=float(displacement(fnit, official)),
        hmc_difference_median_mm=float(np.median(displacement(a, b))),
        combined_difference_median_mm=float(
            np.median(displacement(a @ fnit, b @ official))
        ),
    )
    if not all(np.isfinite(v) for k, v in row.items() if k.endswith("_mm")):
        raise ValueError("Non-finite transform")
    return row


def main():
    args = argparse.ArgumentParser(description=__doc__)
    for name in ("runs", "bids", "manifest"):
        args.add_argument("--" + name, type=Path, required=True)
    opts = args.parse_args()
    mapping = load(opts.manifest)
    if sorted(mapping) != [f"sub-{i:02d}" for i in range(1, 11)]:
        raise ValueError("Expected the ten standard subjects")
    rows = [
        compare(sub, *mapping[sub], opts.runs, opts.bids) for sub in sorted(mapping)
    ]
    writer = csv.DictWriter(sys.stdout, fieldnames=rows[0], lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)


if __name__ == "__main__":
    main()
