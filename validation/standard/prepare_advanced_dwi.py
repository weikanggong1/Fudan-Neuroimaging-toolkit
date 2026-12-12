"""Prepare one independent, pinned OpenNeuro ds003138 acquisition."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

import nibabel as nib
import numpy as np

from validation.dmri_pipeline.public10_20261002.download_cohort import obtain
from .anatomy import digest
from .inputs import foreground, save

MANIFEST = Path(__file__).resolve().parents[1] / "dmri_pipeline/public10_20261002/dataset_manifest.json"


def _grid(a, b):
    if a.shape[:3] != b.shape[:3] or not np.allclose(a.affine, b.affine, rtol=0, atol=1e-4):
        raise ValueError("Incompatible diffusion grids")


def _prepare(root, dest, subject):
    series, gradients, strengths, metadata = [], [], [], []
    session = root / subject / "ses-1"
    for shell in (1, 2):
        stem = f"{subject}_ses-1_acq-shell{shell}_dir-AP_run-1_dwi"
        base = session / "dwi" / stem
        metadata.append(json.loads(base.with_suffix(".json").read_text()))
        image = nib.load(base.with_suffix(".nii.gz"))
        if not series:
            reference = image
        _grid(reference, image)
        b = np.loadtxt(base.with_suffix(".bval")).ravel()
        g = np.loadtxt(base.with_suffix(".bvec"))
        if (image.ndim != 4 or b.shape != (image.shape[3],) or g.shape != (3, len(b))
                or not np.array_equal(np.flatnonzero(b < 100), [0])):
            raise ValueError("Unexpected AP shell dimensions or first b0")
        series.append(image.get_fdata(dtype=np.float32))
        strengths.append(b)
        gradients.append(g)
    base = session / "fmap" / f"{subject}_ses-1_acq-shell1_dir-PA_run-1_epi"
    reverse = nib.load(base.with_suffix(".nii.gz"))
    _grid(reference, reverse)
    pa = json.loads(base.with_suffix(".json").read_text())
    rows = metadata + [pa]
    if [row["PhaseEncodingDirection"] for row in rows] != ["j-", "j-", "j"]:
        raise ValueError("Expected AP, AP, PA phase encoding")
    readout = [float(row["TotalReadoutTime"]) for row in rows]
    if (reverse.ndim != 3 or readout[0] != readout[1] or min(readout) <= 0
            or not np.isfinite(readout).all()):
        raise ValueError("Expected single PA b0 and valid matching AP readout times")
    b0 = np.stack([series[0][..., 0], reverse.get_fdata(dtype=np.float32)], axis=-1)
    mask = foreground((series[0][..., 0] + series[1][..., 0]) / 2)
    values = np.concatenate(series, axis=-1)
    if not np.isfinite(values).all() or not np.isfinite(b0).all():
        raise ValueError("Nonfinite diffusion data")
    save(b0, reference, dest / "b0_pair.nii")
    save(values, reference, dest / "dwi.nii")
    save(mask.astype(np.uint8), reference, dest / "mask.nii")
    np.savetxt(dest / "acqparams.txt", [[0, -1, 0, readout[0]], [0, 1, 0, readout[2]]], fmt="%.9g")
    np.savetxt(dest / "bval", np.concatenate(strengths)[None, :], fmt="%.10g")
    np.savetxt(dest / "bvec", np.column_stack(gradients), fmt="%.10g")
    np.savetxt(dest / "index.txt", np.ones((1, values.shape[-1]), dtype=int), fmt="%d")


def _add_correction(dest, run):
    """Bind both AMICO inputs to the verified first paired FNIT EDDY result."""
    base = run / dest.name / "FNIT_eddy" / "1"
    record = json.loads((base / "record.json").read_text())
    expected = json.loads((run / "extra_inputs.json").read_text())
    if (record["status"] != "paired" or record["function"] != "FNIT_eddy"
            or record["subject"] != dest.name or record["repeat"] != 1):
        raise ValueError("Subject or EDDY record mismatch")
    for key in ("dwi.nii", "bval", "bvec", "index.txt", "mask.nii", "acqparams.txt"):
        if digest(dest / key) != expected[key]:
            raise ValueError(f"Wrong EDDY input hash for {key}")
    products = {}
    for key in ("corrected_dwi", "rotated_bvecs"):
        metric = record["metrics"][key]
        product = (base / metric["candidate_file"]).resolve(strict=True)
        if product.parent != base.resolve() or digest(product) != metric["candidate_sha256"]:
            raise ValueError(f"Wrong EDDY output for {key}")
        products[key] = product
    nib.save(nib.load(products["corrected_dwi"]), dest / "corrected.nii")
    shutil.copyfile(products["rotated_bvecs"], dest / "corrected.bvec")


def _correct(dest, device, lock):
    """Prepare the common NODDI input without an external EDDY result."""
    import torch

    from .advanced_dwi import build
    from .run import gpu_slot

    gpu = device if device.startswith("cuda") else None
    with TemporaryDirectory(dir=dest) as directory:
        _, run, pairs = build("FNIT_eddy", {"extras": dest}, Path(directory), device)
        with gpu_slot(gpu, lock):
            if gpu:
                torch.cuda.set_device(gpu)
                props = torch.cuda.get_device_properties(gpu)
                torch.cuda.set_per_process_memory_fraction(min(1., 20e9 / props.total_memory), gpu)
                torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True
            run()
        files = {key: file for key, file, *_ in pairs}
        nib.save(nib.load(files["corrected_dwi"]), dest / "corrected.nii")
        shutil.copyfile(files["rotated_bvecs"], dest / "corrected.bvec")


def _reduced(src, dest):
    """Keep the complete readout axis and two b0s plus ten directions per shell."""
    b = np.loadtxt(src / "bval").ravel()
    g = np.loadtxt(src / "bvec")
    ids = np.r_[0:11, 21:32]
    if (len(b) != 52 or not np.array_equal(np.flatnonzero(b < 100), [0, 21])
            or np.any(np.abs(b[ids][1:11] - 1000) > 50)
            or np.any(np.abs(b[ids][12:] - 2000) > 50)):
        raise ValueError("Unexpected public acquisition")
    series = nib.load(src / "dwi.nii")
    if series.shape != (120, 120, 68, 52):
        raise ValueError("Unexpected spatial grid")
    mask = nib.load(src / "mask.nii").slicer[36:84, :, 22:46]
    crop = series.slicer[36:84, :, 22:46, :]
    values = np.asanyarray(crop.dataobj)[..., ids]
    nib.save(mask, dest / "mask.nii")
    nib.save(nib.Nifti1Image(values, crop.affine, crop.header.copy()), dest / "dwi.nii")
    np.savetxt(dest / "bvec", g[:, ids], fmt="%.10g")
    np.savetxt(dest / "bval", b[None, ids], fmt="%.10g")
    rows = np.loadtxt(src / "index.txt").ravel()
    np.savetxt(dest / "index.txt", rows[None, ids], fmt="%d")
    shutil.copyfile(src / "acqparams.txt", dest / "acqparams.txt")
    return dict(indices=ids.tolist(), crop="36:84,:,22:46")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True, help="Verified original BIDS files")
    parser.add_argument("--out", type=Path, required=True, help="New acquisition folder's parent")
    parser.add_argument("--case", type=int, default=1, choices=range(1, 11))
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--eddy-run", type=Path, help="Completed 52-volume --extras EDDY run root")
    mode.add_argument("--make-correction", action="store_true", help="Run FNIT EDDY for NODDI")
    mode.add_argument("--reduced-eddy", action="store_true", help="Prepare the 22-volume EDDY task")
    parser.add_argument("--device", default="cuda:0", help="Device used with --make-correction")
    parser.add_argument("--gpu-lock", type=Path, help="Advisory lock for --make-correction")
    args = parser.parse_args(argv)
    manifest = json.loads(MANIFEST.read_text())
    if (manifest["dataset"], manifest["version"], manifest["license"]) != ("ds003138", "1.0.1", "CC0"):
        raise ValueError("Unexpected public diffusion manifest")
    subject = manifest["subjects"][args.case - 1]
    rows = [r for r in manifest["files"] if r["path"].startswith(f"{subject}/ses-1/")
            and "/anat/" not in r["path"]]
    if len(rows) != 18:
        raise ValueError("Expected 18 DWI and field-map files")
    with ThreadPoolExecutor(max_workers=4) as pool:
        sources = list(pool.map(lambda row: obtain(row, args.cache), rows))
    dest = args.out / subject
    dest.mkdir(parents=True, exist_ok=False)
    subset = {}
    if args.reduced_eddy:
        with TemporaryDirectory(dir=dest) as directory:
            _prepare(args.cache, Path(directory), subject)
            subset = _reduced(Path(directory), dest)
    else:
        _prepare(args.cache, dest, subject)
    if args.make_correction:
        _correct(dest, args.device, args.gpu_lock)
    elif args.eddy_run:
        _add_correction(dest, args.eddy_run)
    info = dict(dataset=manifest["dataset"], version=manifest["version"], subject=subject,
                visit="ses-1", sources=sources, subset=subset,
                corrected_by="FNIT_eddy" if args.eddy_run or args.make_correction else None,
                sha256={p.name: digest(p) for p in dest.iterdir() if p.is_file()})
    (dest / "provenance.json").write_text(json.dumps(info, indent=2))
    print(dest.resolve())


if __name__ == "__main__":
    main()
