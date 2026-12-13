"""Independent reference for the 184-frame ds000114 fingerfootlips volume benchmark."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import nibabel as nib
import numpy as np
from validation.standard.gpu_reference import run_gpu

HERE = Path(__file__).resolve().parents[2] / "fmri"
HASHES = {
    "mask_csf.nii.gz": "fd11a92641beeee9094eb8c3094c8e133ecc181f4fab4ee4f54fab99ca98bf8c",
    "mask_edge.nii.gz": "1a91ca44717c968e98fa8b2208d426e67aa5e558c9cd3bb86371c8bd681f5aed",
    "mask_out.nii.gz": "3d5d987918e877a9fa515b70d8a0f580ff62947bbaf8f2d6a3fcbeb721f743b0",
}


def sha(p):
    with Path(p).open("rb") as fp:
        return hashlib.file_digest(fp, "sha256").hexdigest()


def write(p, d):
    tmp = p.with_suffix(".part")
    tmp.write_text(json.dumps(d, allow_nan=False, indent=2))
    tmp.replace(p)


def save(x, img, path):
    result = nib.Nifti1Image(x, img.affine, img.header.copy())
    result.set_data_dtype(x.dtype)
    nib.save(result, path)


def reference(bold, work, run):
    img = nib.load(bold)
    if img.shape[3] != 184 or not np.isclose(img.header.get_zooms()[3], 2.5):
        raise ValueError("Expected 184 volumes, TR 2.5 s")
    x = np.asarray(img.dataobj[..., :40], dtype=np.float32)
    signal = np.clip(x, 0, np.percentile(x, 99.8)).mean(axis=(0, 1, 2))
    distance = np.abs(signal - np.median(signal))
    mad = np.median(distance)
    typical = np.flatnonzero(0.6745 * distance <= 3.5 * mad)
    if not mad or not typical.size or typical[0] >= 2:
        raise ValueError("This cohort requires the last 20 of the first 40 frames")
    y = x[..., 20:40].copy()
    y = np.clip(y, 0, np.percentile(y, 99.8)).astype(np.float32)
    drift = y.mean(axis=(0, 1, 2))
    if np.any(drift <= 0):
        raise ValueError("Invalid drift")
    y /= drift / drift.max()
    save(y, img, work / "selected.nii.gz")
    run(
        "bold_reference_mcflirt",
        "mcflirt",
        "-in",
        "selected.nii.gz",
        "-out",
        "ref_motion",
        "-refvol",
        "0",
        "-stages",
        "3",
        "-spline_final",
    )
    vals = nib.load(work / "ref_motion.nii.gz").get_fdata(dtype=np.float32)
    if vals.shape != y.shape or not np.isfinite(vals).all():
        raise ValueError("Invalid MCFLIRT")
    save(np.median(np.maximum(vals, 0), axis=3), img, work / "boldref.nii.gz")


def run_case(args):
    sub = args.subject
    root = args.data / sub / "ses-test"
    t1 = root / "anat" / f"{sub}_ses-test_T1w.nii.gz"
    bold = root / "func" / f"{sub}_ses-test_task-fingerfootlips_bold.nii.gz"
    side = bold.with_suffix("").with_suffix(".json")
    if json.loads(side.read_text())["RepetitionTime"] != 2.5:
        raise ValueError("Unexpected TR")
    work = args.out / sub
    work.mkdir(parents=True, exist_ok=False)
    fs = Path(os.environ["FREESURFER_HOME"])
    fsl = Path(os.environ["FSLDIR"])
    strip = fs / "python/scripts/mri_synthstrip"
    weight = fs / "models/synthstrip.1.pt"
    if (
        sha(strip) != "bbc2ff8f8779862039401b05d5cd6039fb4f3583e0032a793ac9adb3f4521590"
        or sha(weight)
        != "37417f802196186441aae3e7f385d94f8a98c64a88acaeaa2723af995c653e33"
        or sha(args.aroma)
        != "fc48971c2edcf2dd6c7030f29cebb525ad7d84b1c9fcb342dd9d84c86b86f036"
    ):
        raise ValueError("Independent model, script or ICA-AROMA mismatch")
    for name, expected in HASHES.items():
        if sha(args.masks / name) != expected:
            raise ValueError(name)
    steps = {}
    gpu = {}
    commands = {}
    rec = dict(
        subject=sub,
        inputs={
            p.name: sha(p) for p in [t1, bold, side, args.template, args.brain_mask]
        },
        scripts={
            p.name: sha(p)
            for p in [
                Path(__file__),
                strip,
                weight,
                args.aroma,
                HERE / "official_registration.py",
                HERE / "official_denoising.py",
                HERE / "run_native_matched.py",
            ]
        },
        executables={
            k: sha(fsl / "bin" / k)
            for k in [
                "mcflirt",
                "fast",
                "flirt",
                "fnirt",
                "applywarp",
                "melodic",
                "fslmaths",
                "fsl_regfilt",
            ]
        },
        steps=steps,
        gpu=gpu,
        commands=commands,
        frames=184,
        tr=2.5,
        dim=10,
        threads=4,
    )

    def run(name, *cmd):
        command = list(map(str, cmd))
        if command[0] in rec["executables"]:
            command[0] = str(fsl / "bin" / command[0])
        commands[name] = command
        write(work / "progress.json", dict(rec, stage=name))
        print(sub, name, "start", time.strftime("%T"), flush=True)
        with (work / (name + ".log")).open("w") as log:
            start = time.perf_counter()
            if command[0] == str(strip):
                evidence = {}
                gpu[name] = evidence
                code = run_gpu(command, work, dict(os.environ), log, evidence)
            else:
                code = subprocess.run(
                    command,
                    cwd=work,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    env=dict(os.environ, CUDA_VISIBLE_DEVICES=""),
                ).returncode
            duration = time.perf_counter() - start
        steps[name] = dict(
            exit=code, seconds=duration - gpu.get(name, {}).get("gpu_queue_seconds", 0)
        )
        write(work / "progress.json", dict(rec, stage=name))
        if code:
            raise RuntimeError(f"{name} exited {code}")

    start = time.perf_counter()
    for subdir in ("anat", "masks", "feat", "reg", "classification"):
        (work / subdir).mkdir()
    reference(bold, work, run)
    ref = work / "boldref.nii.gz"
    for label, src, brain, mask in [
        ("epi", ref, "masks/epi_brain", "masks/epi_mask"),
        ("t1", t1, "anat/T1_brain", "anat/T1_mask"),
    ]:
        run(
            label + "_strip",
            strip,
            "-i",
            src,
            "-o",
            work / (brain + ".nii.gz"),
            "-m",
            work / (mask + ".nii.gz"),
            "--model",
            weight,
            "-g",
            "-t",
            "4",
        )
        check = nib.load(work / (mask + ".nii.gz"))
        if check.shape != nib.load(src).shape or not np.any(check.get_fdata() > 0):
            raise ValueError(label)
    run(
        "fast",
        "fast",
        "-t",
        "1",
        "-n",
        "3",
        "-I",
        "4",
        "-W",
        "15",
        "-O",
        "4",
        "-f",
        "0.02",
        "-l",
        "20",
        "-H",
        "0.1",
        "-R",
        "0.3",
        "-o",
        "anat/T1_fast",
        "-B",
        "-b",
        "anat/T1_brain.nii.gz",
    )
    run(
        "feat",
        sys.executable,
        HERE / "run_native_matched.py",
        "feat",
        "--output-dir",
        work,
        "--fsl-root",
        fsl,
        "--freesurfer-root",
        fs,
        "--sbref",
        ref,
        "--bold",
        bold,
        "--tr",
        "2.5",
        "--threads",
        "4",
    )
    reg = work / "reg"
    run(
        "registration",
        sys.executable,
        HERE / "official_registration.py",
        "--t1-brain",
        work / "anat/T1_brain.nii.gz",
        "--wm-pve",
        work / "anat/T1_fast_pve_2.nii.gz",
        "--csf-pve",
        work / "anat/T1_fast_pve_0.nii.gz",
        "--epi-reference",
        ref,
        "--epi-mask",
        work / "masks/epi_mask.nii.gz",
        "--mni-template",
        args.template,
        "--mni-mask",
        args.brain_mask,
        "--fsl-root",
        fsl,
        "--private-output",
        reg,
        "--report-out",
        reg / "summary.json",
        "--manifest-out",
        reg / "manifest.json",
        "--source-revision",
        args.revision,
        "--threads",
        "4",
    )
    target = nib.load(args.template)
    for name in HASHES:
        image = nib.as_closest_canonical(nib.load(args.masks / name))
        if image.shape != target.shape or not np.allclose(
            image.affine, target.affine, rtol=0, atol=1e-4
        ):
            raise ValueError("AROMA mask geometry")
        nib.save(image, work / "classification" / name)
    run(
        "denoise",
        sys.executable,
        HERE / "official_denoising.py",
        "--aroma-only",
        "--dim",
        "10",
        "--input-bold",
        work / "feat/filtered_func_data.nii.gz",
        "--brain-mask",
        work / "masks/epi_mask.nii.gz",
        "--output-dir",
        work / "aroma",
        "--motion",
        work / "feat/mc/prefiltered_func_data_mcf.par",
        "--wm-mask",
        reg / "wm_epi.nii.gz",
        "--csf-mask",
        reg / "csf_epi.nii.gz",
        "--fsl-dir",
        fsl,
        "--aroma-functions",
        args.aroma,
        "--classification-masks-dir",
        work / "classification",
        "--mni-template",
        args.template,
        "--epi-to-t1",
        reg / "example_func2highres.mat",
        "--t1-to-mni-warp",
        reg / "T1_to_MNI_coeff.nii.gz",
        "--tr",
        "2.5",
        "--source-revision",
        args.revision,
    )
    run(
        "clean_mni",
        "applywarp",
        "--in=aroma/filtered_func_data_aroma.nii.gz",
        f"--ref={args.template}",
        "--warp=reg/T1_to_MNI_coeff.nii.gz",
        "--premat=reg/example_func2highres.mat",
        "--interp=spline",
        "--mask=reg/brain_MNI152_2mm.nii.gz",
        "--out=clean_mni.nii.gz",
    )
    motion = sorted((work / "feat/mc/prefiltered_func_data_mcf.mat").glob("MAT_*"))
    if len(motion) != 184:
        raise ValueError("Incorrect motion count")
    bbr = np.loadtxt(reg / "example_func2highres.mat")
    series = bbr @ np.stack([np.loadtxt(p) for p in motion])
    if not np.isfinite(series).all():
        raise ValueError("Invalid premat")
    np.savetxt(work / "combined.mat", series.reshape(-1, 4), fmt="%.17g")
    run(
        "preproc_mni",
        "applywarp",
        f"--in={bold}",
        f"--ref={args.template}",
        "--warp=reg/T1_to_MNI_coeff.nii.gz",
        "--premat=combined.mat",
        "--interp=spline",
        "--datatype=float",
        "--out=preproc_mni.nii.gz",
    )
    rec["queue_s"] = sum(e["gpu_queue_seconds"] for e in gpu.values())
    rec["reference_s"] = time.perf_counter() - start - rec["queue_s"]
    rec["outputs"] = {
        k: sha(work / k)
        for k in [
            "aroma/filtered_func_data_aroma.nii.gz",
            "clean_mni.nii.gz",
            "preproc_mni.nii.gz",
            "reg/brain_MNI152_2mm.nii.gz",
        ]
    }
    rec["scope"] = (
        "Independent original tools, 184 frames, native clean and MNI clean/preproc. No T1w preproc or fMRIPrep whole-workflow timing."
    )
    write(work / "reference.json", rec)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ["data", "out", "template", "brain-mask", "masks", "aroma"]:
        p.add_argument("--" + name, type=lambda s: Path(s).resolve(), required=True)
    p.add_argument(
        "--subject", choices=[f"sub-{i:02d}" for i in range(1, 11)], required=True
    )
    p.add_argument("--revision", required=True)
    run_case(p.parse_args())
