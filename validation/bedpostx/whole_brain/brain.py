"""Rescore existing posterior maps inside an independently inferred b0 brain mask."""
import argparse
import json
from pathlib import Path

import nibabel as nib
import numpy as np
import torch

from fnit.eddy.ukb import _prepare_brain_mask
from prepare import identity, write, digest
from score import read_outputs, compare


def audit(root, out, cache, weights):
    meta = identity(root)
    out.mkdir(parents=True, exist_ok=False)
    full = nib.load(root/"input/data.nii.gz")
    b0 = np.loadtxt(root/"input/bvals").ravel() <= 50
    data = np.asanyarray(full.dataobj)
    average = np.asarray(data[..., b0], np.float32).mean(axis=-1)
    del data
    image = nib.Nifti1Image(average, full.affine, header=full.header.copy())
    _prepare_brain_mask(image, out, device="cuda:0", synthstrip_weights=weights,
                        _synthstrip_cache=cache, source="mean b0", input_volumes=int(b0.sum()))
    qc = json.loads((out/"nodif_brain_mask_report.json").read_text())
    source = nib.load(root/"input/nodif_brain_mask.nii.gz")
    primary = np.asanyarray(source.dataobj)>0
    brain = np.asanyarray(nib.load(out/"nodif_brain_mask.nii.gz").dataobj)>0
    overlap = brain & primary
    if not overlap.any() or int(primary.sum()) != meta["nvoxels"]:
        raise ValueError("Inconsistent regions")
    take = brain[primary]
    files = set()
    def load(label):
        hashes = {}
        maps, axes = read_outputs(root/label, primary, source.affine, hashes, files,
                                  audit_fractions=label=="fsl")
        receipt = json.loads((root/label/"receipt.json").read_text())
        if (receipt["input_sha256"] != digest(root/"inputs.json") or
                any(h != receipt["outputs"][k] for k,h in hashes.items())):
            raise ValueError("Different posterior files")
        return {k:v[take] for k,v in maps.items()}, axes[take]
    metrics = compare(load("fnit"), load("fsl"))
    result = dict(input_sha256=digest(root/"inputs.json"), primary=int(primary.sum()),
                  synthstrip=int(brain.sum()), overlap=int(overlap.sum()),
                  fraction_of_synthstrip=float(overlap.sum()/brain.sum()),
                  primary_only=int((primary & ~brain).sum()), brain_only=int((brain & ~primary).sum()),
                  mask=digest(out/"nodif_brain_mask.nii.gz"), weights=qc["weights"],
                  peak_allocated=torch.cuda.max_memory_allocated(), b0=int(b0.sum()),
                  maps=metrics["maps"], axes=metrics["axes"])
    write(out/"scores.json", result)
    nib.save(image,out/"b0.nii.gz")
    nib.save(nib.Nifti1Image(primary.astype(np.uint8),source.affine),out/"primary.nii.gz")
    print(root.name, result["primary"], result["synthstrip"], result["overlap"],
          metrics["maps"]["f2"]["r"], flush=True)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--case", nargs="+", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--weights", type=Path)
    args = p.parse_args()
    torch.cuda.set_device(0)
    torch.cuda.set_per_process_memory_fraction(min(1.,19e9/torch.cuda.get_device_properties(0).total_memory))
    args.out.mkdir(exist_ok=False, parents=True)
    cache = {}
    rows = [audit(root,args.out/str(i),cache,args.weights) for i,root in enumerate(args.case,1)]
    write(args.out/"brain.json",dict(cases=rows,script=digest(__file__)))
