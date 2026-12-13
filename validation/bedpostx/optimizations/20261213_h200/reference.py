"""Regenerate two independent FSL xfibres controls on each standard 8³ crop."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
import subprocess
import time

import nibabel as nib
import numpy as np

PROTOCOLS = {"short": (200, 200, 10), "long": (1000, 1250, 25)}
SEEDS = (8665904, 8665905)
MAPS = ("f1", "f2", "d", "S0")


def digest(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def roi_path(root, index):
    return root / f"sub-{index:02d}" / "FNIT_bedpostx" / "1" / "roi"


def identity(roi):
    if (nib.load(roi / "data.nii.gz").shape != (8, 8, 8, 71)
            or np.count_nonzero(nib.load(roi / "nodif_brain_mask.nii.gz").dataobj) != 512):
        raise ValueError("Use the standard 8×8×8 crop with all 71 volumes")
    return {k: digest(roi / k) for k in ("data.nii.gz", "nodif_brain_mask.nii.gz", "bvals", "bvecs")}


def run(root, dest, protocol, index, seed):
    roi = roi_path(root, index)
    hashes = identity(roi)
    target = dest / protocol / f"{index:02d}" / str(seed)
    target.mkdir(parents=True, exist_ok=False)
    burnin, njumps, interval = PROTOCOLS[protocol]
    argv = ["xfibres", "-k", str(roi/"data.nii.gz"), "-m", str(roi/"nodif_brain_mask.nii.gz"),
            "-b", str(roi/"bvals"), "-r", str(roi/"bvecs"), f"--ld={target}",
            "--forcedir", "--nospat", "--nf=2", "--model=1", "--fudge=1.0",
            f"--burnin={burnin}", f"--njumps={njumps}", f"--sampleevery={interval}", f"--seed={seed}"]
    exe = digest(shutil.which("xfibres"))
    with (target/"xfibres.log").open("w") as log:
        start = time.perf_counter()
        subprocess.run(argv, check=True, env=dict(os.environ, FSLOUTPUTTYPE="NIFTI", CUDA_VISIBLE_DEVICES=""),
                       stdout=log, stderr=subprocess.STDOUT, cwd=target, timeout=900)
        seconds = time.perf_counter() - start
    result = dict(case=index, protocol=protocol, argv=argv, seed=seed, reference_s=seconds,
                  inputs=hashes, executable=exe, maps={k: digest(target/f"mean_{k}samples.nii") for k in MAPS})
    (target/"receipt.json").write_text(json.dumps(result, indent=2))
    print(protocol, index, seed, round(seconds, 3), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--standard-run", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--protocol", choices=PROTOCOLS, default="long")
    p.add_argument("--jobs", type=int, default=1)
    p.add_argument("--cases", type=int, nargs="+", default=list(range(1, 11)))
    a = p.parse_args()
    with ThreadPoolExecutor(a.jobs) as pool:
        jobs = [pool.submit(run, a.standard_run.resolve(), a.out.resolve(), a.protocol, i, seed)
                for i in a.cases for seed in SEEDS]
        for job in jobs:
            job.result()
