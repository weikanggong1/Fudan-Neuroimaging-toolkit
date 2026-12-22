"""Native nuisance regression and source checks for the HEAD software reference."""
from pathlib import Path
import hashlib
import os
import json

import nibabel as nb
import numpy as np


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024**2), b""):
            h.update(chunk)
    return h.hexdigest()


def fit(folder, source):
    """Regress unsmoothed post-AROMA, high-pass native BOLD using projected FAST maps."""
    from fnit.head_regress import regress, save_design
    folder = Path(folder)
    image = nb.load(source)
    if image.ndim != 4:
        raise ValueError("Expected a native 4D BOLD image")

    def load(name):
        obj = nb.load(folder / (name + ".nii.gz"))
        if obj.shape != image.shape[:3] or not np.allclose(obj.affine, image.affine, atol=.002, rtol=0):
            raise ValueError("Wrong native BOLD grid for " + name)
        return obj.get_fdata(dtype=np.float32)

    motion = np.loadtxt(folder / "motion.par", ndmin=2)
    mask = load("func_mask") > 0
    wm, csf = load("wm_pve"), load("csf_pve")
    clean, design, qc = regress(image.get_fdata(dtype=np.float32), mask, wm, csf, motion)
    qc["tissue_source"] = "T1 FAST PVE 2 and 0 mapped to unwarped native BOLD by trilinear interpolation"
    if os.environ.get("BOLD_SDC") == "none":
        qc["tissue_source"] = "T1 FAST PVE 2 and 0 mapped to native BOLD by trilinear interpolation without susceptibility distortion correction"
        qc.update(sdc="none", sdc_applied=False)
    qc["input_stage"] = "Non-aggressive ICA-AROMA and high-pass filtering"
    qc["source_sha256"] = {name: digest(folder / name) for name in
                           ("motion.par", "func_mask.nii.gz", "wm_pve.nii.gz", "csf_pve.nii.gz", "t12func.mat")}
    qc["input_series_sha256"] = digest(source)
    save_design(folder, design, qc)
    output = nb.Nifti1Image(clean, image.affine, image.header.copy())
    output.set_data_dtype(np.float32)
    output.header.set_slope_inter(1., 0.)
    nb.save(output, folder / "clean_native.nii.gz")


def binding(folder):
    """Bind the exact design and derived images to this run's public QC record."""
    folder = Path(folder)
    with (folder / "nuisance.json").open() as stream:
        qc = json.load(stream)
    design = np.loadtxt(folder / "nuisance.tsv", skiprows=1, delimiter="\t", ndmin=2)
    n = nb.load(folder / "clean_native.nii.gz").shape[-1]
    if (qc["model"] != "WM_CSF_12motion" or design.shape != (n, 14)
            or not np.isfinite(design).all() or nb.load(folder / "clean_mni.nii.gz").shape[-1] != n):
        raise ValueError("Missing or inconsistent WM/CSF and 12-parameter motion regression")
    hashes = {k + "_sha256": digest(folder / f) for k, f in
              (("design", "nuisance.tsv"), ("report", "nuisance.json"),
               ("native", "clean_native.nii.gz"), ("mni", "clean_mni.nii.gz"),
               ("motion", "motion.par"))}
    motion = np.loadtxt(folder / "motion.par", ndmin=2)
    if (hashes["motion_sha256"] != qc["source_sha256"]["motion.par"]
            or hashes["design_sha256"] != qc["design_sha256"]
            or motion.shape != (n, 6) or not np.array_equal(motion, design[:, 2:8])
            or not np.array_equal(design[:, 8:], np.diff(motion, axis=0, prepend=motion[:1]))):
        raise ValueError("Motion or design changed after nuisance regression")
    return dict(model=qc["model"], **hashes)


def verify(folder, record):
    """Reject legacy, stale or mixed inputs when generating new results."""
    evidence = record.get("nuisance")
    if not evidence or evidence != binding(folder):
        raise ValueError("Native or MNI BOLD does not match the nuisance regression record")
    return evidence


def surface_binding(folder):
    folder = Path(folder)
    return dict(cifti_sha256=digest(folder / "rest.91k.dtseries.nii"),
                fsLR_sha256={name: digest(folder / "fsLR32k" / name)
                             for hemi in ("L", "R") for name in
                             (hemi + ".rest.func.gii", hemi + ".rest.sm2.func.gii")})


def verify_surface(folder, record, volume):
    if volume.get("sdc") == "none" and (record.get("sdc") != "none" or record.get("sdc_applied") is not False):
        raise ValueError("Surface BOLD lacks the uncorrected volume provenance")
    if (not volume.get("nuisance") or record.get("nuisance") != volume["nuisance"]
            or any(record.get(k) != v for k, v in surface_binding(folder).items())):
        raise ValueError("Surface BOLD does not match the current regressed volume")


if __name__ == "__main__":
    fit(Path.cwd(), "post_aroma_hp.nii.gz")
