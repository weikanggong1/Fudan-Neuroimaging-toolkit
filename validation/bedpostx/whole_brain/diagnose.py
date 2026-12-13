"""Recheck native out-of-range voxels with independent seeds and two chain lengths."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import time

import nibabel as nib
import numpy as np

from prepare import identity, digest, write


def diagnostic(root, output):
    meta = identity(root)
    if meta["protocol"] != "single":
        raise ValueError("This diagnostic is for the two-fibre single-shell run")
    native = root/"fsl"
    receipt = json.loads((native/"receipt.json").read_text())
    exe = shutil.which("xfibres")
    if not exe or digest(exe) != receipt["executable"]:
        raise ValueError("Use the same xfibres build")
    img = nib.load(root/"input/nodif_brain_mask.nii.gz")
    mask = np.asarray(img.dataobj)>0

    def fractions(folder):
        return sum(np.asarray(nib.load(folder/f"mean_f{i}samples.nii").dataobj) for i in (1,2))

    original = fractions(native)
    selected = mask & (original > 1.00001)
    if not selected.any():
        raise ValueError("No reference excursions to check")
    output.mkdir(parents=True, exist_ok=False)
    nib.save(nib.Nifti1Image(selected.astype(np.uint8),img.affine),output/"flagged.nii")
    report = dict(input_sha256=digest(root/"inputs.json"), script=digest(__file__),
                  flagged=int(selected.sum()), n=int(mask.sum()), executable=digest(exe),
                  max_sum=float(original[selected].max()), controls={})
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", FSLOUTPUTTYPE="NIFTI",
               OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
    for name, burn, jumps, interval, seed in [("short",200,200,10,386119),
                                               ("long",1000,1250,25,386120)]:
        out = output/name
        out.mkdir()
        argv = [exe,"-k",str(root/"input/data.nii.gz"),"-m",str(output/"flagged.nii"),
                "-b",str(root/"input/bvals"),"-r",str(root/"input/bvecs"),"--forcedir",
                "--ld="+str(out),"--model=1","--nf=2","--nospat","--fudge=1.0",
                f"--burnin={burn}",f"--njumps={jumps}",f"--sampleevery={interval}",f"--seed={seed}"]
        with (out/"xfibres.log").open("w") as f:
            start = time.perf_counter()
            subprocess.run(argv,check=True,cwd=out,env=env,stdout=f,stderr=subprocess.STDOUT,timeout=1200)
            elapsed = time.perf_counter()-start
        total = fractions(out)[selected]
        f1 = np.asarray(nib.load(out/"f1samples.nii").dataobj)[selected]
        if (not np.isfinite(total).all() or not np.isfinite(f1).all() or
                f1.shape != (int(selected.sum()), jumps//interval)):
            raise ValueError("Invalid native replay")
        report["controls"][name] = dict(seed=seed, burnin=burn,njumps=jumps,sample_every=interval,
                outside=int((total > 1.00001).sum()),max_sum=float(total.max()),
                frozen_f1=int((np.ptp(f1,axis=1)==0).sum()),seconds=elapsed,
                max_abs_sum_change=float(np.abs(total-original[selected]).max()),
                sha256=digest(out/"f1samples.nii"))
        print(name,report["controls"][name],flush=True)
    write(output/"diagnostic.json",report)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--case",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    a = p.parse_args()
    diagnostic(a.case.resolve(),a.out.resolve())
