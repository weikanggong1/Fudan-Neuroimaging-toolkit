"""Independent FSL xfibres reference. Run all masked voxels, without downsampling."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import math
import os
from pathlib import Path
import shutil
import subprocess
import time

import nibabel as nib
import numpy as np

from prepare import digest, identity, write


def blocks(mask, target):
    """Separate independent fits within each axial slice; preserve native coordinates."""
    parts = []
    for z in range(mask.shape[2]):
        positions = np.flatnonzero(mask[:, :, z].T)
        if positions.size:
            for ids in np.array_split(positions, math.ceil(len(positions)/target)):
                y, x = np.divmod(ids, mask.shape[0])
                low = int(y.min())
                high = int(y.max())+1
                selected = np.zeros((mask.shape[0], high-low, 1), np.uint8)
                selected[x, y-low, 0] = 1
                parts.append((len(ids), z, low, high, selected))
    return sorted(parts, key=lambda p: -p[0])


def run(root, out, workers, seed, size):
    meta = identity(root)
    cfg = meta["config"]
    exe = shutil.which("xfibres")
    if not exe:
        raise FileNotFoundError("xfibres is required only for validation")
    out.mkdir(exist_ok=False, parents=True)
    t0 = time.perf_counter()
    img = nib.load(root/"input/data.nii.gz")
    signal = np.asarray(img.dataobj, dtype=np.float32)
    mask = np.asarray(nib.load(root/"input/nodif_brain_mask.nii.gz").dataobj) > 0
    pieces = blocks(mask, size)
    cover = np.zeros(mask.shape, np.uint16)
    for n, z, y0, y1, m in pieces:
        cover[:, y0:y1, z] += m[:, :, 0]
    if not np.array_equal(cover, mask) or int(cover.sum()) != meta["nvoxels"]:
        raise ValueError("Non-exhaustive or overlapping blocks")
    opts = ["--forcedir", "--nospat", "--nf="+str(cfg["nfibres"]), "--model="+str(cfg["model"]),
            "--fudge=1.0", "--burnin="+str(cfg["burnin"]), "--njumps="+str(cfg["njumps"]),
            "--sampleevery="+str(cfg["sample_every"])]
    env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
               CUDA_VISIBLE_DEVICES="", FSLOUTPUTTYPE="NIFTI")
    detail = dict(input_sha256=digest(root/"inputs.json"), executable=digest(exe), workers=workers,
                  seed=seed, target=size, parts=len(pieces), options=opts, script=digest(__file__))
    write(out/"plan.json", detail)

    def one(i):
        n, z, lo, hi, keep = pieces[i]
        folder = out/f"part-{i:04d}"
        folder.mkdir()
        region = np.s_[:, lo:hi, z:z+1]
        affine = img.affine.copy()
        affine[:3, 3] = nib.affines.apply_affine(affine, [0, lo, z])
        nib.save(nib.Nifti1Image(signal[region], affine), folder/"data.nii")
        nib.save(nib.Nifti1Image(keep, affine), folder/"mask.nii")
        # Space seeds two apart so a second run with seed+1 has no stream in common.
        value = seed + 2*i
        argv = [exe, "-k", "data.nii", "-m", "mask.nii", "-b", str(root/"input/bvals"),
                "-r", str(root/"input/bvecs"), "--ld="+str(folder), *opts, "--seed="+str(value)]
        with (folder/"xfibres.log").open("w") as log:
            t = time.perf_counter()
            subprocess.run(argv, env=env, check=True, stdout=log, stderr=subprocess.STDOUT,
                           cwd=folder, timeout=3600)
            seconds = time.perf_counter()-t
        if not (folder/"dyads1.nii").is_file():
            raise ValueError(f"No FSL output for part {i}")
        receipt = dict(part=i, voxels=n, z=z, y0=lo, y1=hi, seed=value, seconds=seconds)
        write(folder/"receipt.json", receipt)
        return receipt

    start = time.perf_counter()
    print("xfibres", root.name, "parts", len(pieces), "workers", workers, flush=True)
    rows = []
    with ThreadPoolExecutor(workers) as pool:
        futures = [pool.submit(one, i) for i in range(len(pieces))]
        for task in as_completed(futures):
            rows.append(task.result())
            if len(rows) % 10 == 0 or len(rows) == len(pieces) or len(rows) == 1:
                print("done", len(rows), "/", len(pieces), "voxels", sum(x["voxels"] for x in rows),
                      "wall", round(time.perf_counter()-start, 1), flush=True)
    done = time.perf_counter()
    write(out/"fit.json", dict(**detail, prepare_s=start-t0, parallel_s=done-start,
                              subprocess_sum_s=sum(r["seconds"] for r in rows),
                              rows=sorted(rows, key=lambda r: r["part"])))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--case", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--jobs", type=int, default=1)
    p.add_argument("--seed", type=int, default=8665904)
    p.add_argument("--target", type=int, default=1024)
    a = p.parse_args()
    if min(a.jobs, a.target) < 1:
        p.error("jobs and target must be positive")
    run(a.case.resolve(), a.out.resolve(), a.jobs, a.seed, a.target)
