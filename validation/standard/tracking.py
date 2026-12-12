"""Reduced, paired diffusion experiments on one real DWI cube per subject."""

import json
import os
import shutil
import subprocess
import time

import nibabel as nib
import numpy as np

from .anatomy import digest


NAMES = ("FNIT_bedpostx", "FNIT_probtrackx2")
MCMC = dict(nfibres=2, model=1, burnin=200, njumps=200, sample_every=10,
            ard_weight=1.0, seed=8665904)


def _crop(inputs, folder):
    """Use the same central 8³ block in voxel space, preserving voxel axes."""
    folder.mkdir(exist_ok=True)
    image, b0 = (nib.load(inputs[key]) for key in ("dwi", "b0"))
    if image.shape[:3] != b0.shape or not np.allclose(image.affine, b0.affine, atol=1e-4):
        raise ValueError("DWI and b0 must have the same grid")
    centre = np.asarray(b0.shape) // 2
    crop = tuple(slice(int(n)-4, int(n)+4) for n in centre)
    roi = b0.slicer[crop]
    valid = np.asarray(roi.dataobj) > 0
    if valid.shape != (8, 8, 8) or not valid.all():
        raise ValueError("The central cube requires 512 voxels with positive b0")
    nib.save(image.slicer[crop], folder / "data.nii.gz")
    nib.save(nib.Nifti1Image(valid.astype(np.uint8), roi.affine), folder / "nodif_brain_mask.nii.gz")
    seed = np.zeros(roi.shape, dtype=np.uint8)
    seed[3:5, 3:5, 3:5] = 1
    nib.save(nib.Nifti1Image(seed, roi.affine), folder / "seed.nii.gz")
    for key in ("bval", "bvec"):
        shutil.copyfile(inputs[key], folder / (key + "s"))
    (folder / "crop.json").write_text(json.dumps(dict(
        start_ijk=(centre-4).tolist(), stop_ijk_exclusive=(centre+4).tolist(),
        samples_per_fibre=MCMC["njumps"] // MCMC["sample_every"],
    ), indent=2))


def _xfibres(folder, target):
    k = MCMC
    return ["xfibres", "-k", str(folder / "data.nii.gz"),
            "-m", str(folder / "nodif_brain_mask.nii.gz"),
            "-b", str(folder / "bvals"), "-r", str(folder / "bvecs"),
            f"--ld={target}", "--forcedir", "--nospat",
            f"--nf={k['nfibres']}", f"--model={k['model']}", f"--fudge={k['ard_weight']}",
            f"--burnin={k['burnin']}", f"--njumps={k['njumps']}",
            f"--sampleevery={k['sample_every']}", f"--seed={k['seed']}"]


def _shared_samples(folder, out):
    # Only the benchmark builds these inputs. They are never used to score BEDPOSTX.
    generated, shared = out / "preparation", out / "posterior"
    shared.mkdir(exist_ok=True)
    shutil.copyfile(folder / "nodif_brain_mask.nii.gz", shared / "nodif_brain_mask.nii.gz")
    argv = _xfibres(folder, generated)
    binary = shutil.which(argv[0])
    if not binary:
        raise FileNotFoundError("probtrackx2 benchmark also needs xfibres")
    record = dict(argv=argv, executable_sha256=digest(binary), FSLOUTPUTTYPE="NIFTI_GZ")
    with (out / "preparation.log").open("w") as log:
        start = time.perf_counter()
        subprocess.run(argv, env=dict(os.environ, FSLOUTPUTTYPE="NIFTI_GZ"),
                       stdout=log, stderr=subprocess.STDOUT, check=True, timeout=300)
        record["seconds"] = time.perf_counter() - start
    hashes = {}
    for fibre in range(1, MCMC["nfibres"] + 1):
        for key in ("th", "ph", "f"):
            filename = f"{key}{fibre}samples.nii.gz"
            dest = shared / ("merged_" + filename)
            shutil.copyfile(generated / filename, dest)
            hashes[dest.name] = digest(dest)
    record["samples_sha256"] = hashes
    (out / "preparation.json").write_text(json.dumps(record, indent=2))
    return shared


def build(name, inputs, out, device):
    """Both sides use fixed gradients, an identical crop and identical seed masks."""
    import fnit

    if name not in NAMES:
        raise KeyError(name)
    function = getattr(fnit, name)
    folder, candidate, native = out / "roi", out / "fnit", out / "native"
    _crop(inputs, folder)
    if name == "FNIT_bedpostx":
        argv = _xfibres(folder, native)

        def run():
            function(device=device, **MCMC)(folder, output_dir=candidate, overwrite=True)

        pairs = [(key, candidate / f"mean_{key}samples.nii.gz",
                  native / f"mean_{key}samples.nii", "image") for key in ("f1", "f2", "d", "S0")]
    else:
        samples = _shared_samples(folder, out)
        mask, seed = folder / "nodif_brain_mask.nii.gz", folder / "seed.nii.gz"
        argv = ["probtrackx2", "-s", str(samples / "merged"), "-m", str(mask),
                "-x", str(seed), f"--dir={native}", "--forcedir", "--opd", "-P", "512",
                "-S", "80", "--steplength=0.5", "--cthr=0.2", "--fibthresh=0.01", "--rseed=12345"]

        def run():
            model = function(device=device, nsamples=512, nsteps=80, steplength=0.5,
                             cthr=0.2, fibthresh=0.01, seed=12345)
            model.run(samples, candidate, seed=seed, mask=mask, overwrite=True)

        pairs = [("density", candidate / "fdt_paths.nii.gz", native / "fdt_paths.nii", "image")]
    return argv, run, pairs
