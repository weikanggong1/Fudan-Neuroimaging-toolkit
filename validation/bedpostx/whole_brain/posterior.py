"""Verify every posterior file and bind the two result sets to the same input."""
import argparse
import json
from pathlib import Path

import nibabel as nib
import numpy as np

from prepare import identity, digest, write
from merge import layout


def verify_outputs(root, sub, meta):
    folder = root/sub
    receipt = json.loads((folder/"receipt.json").read_text())
    if receipt["input_sha256"] != digest(root/"inputs.json"):
        raise ValueError("Fit not bound to input manifest")
    cfg = meta["config"]
    native = sub in ("fsl", "repeat")
    if native:
        if receipt["voxels"] != meta["nvoxels"] or receipt["fit_sha256"] != digest(folder/"fit.json"):
            raise ValueError("Inconsistent native fit")
    else:
        if (receipt["nvoxels"] != meta["nvoxels"] or
                any(receipt["config"][k] != v for k,v in cfg.items()) or
                receipt["samples"] != cfg["njumps"]//cfg["sample_every"]):
            raise ValueError("Inconsistent FNIT fit")
    region = nib.load(root/"input"/"nodif_brain_mask.nii.gz")
    m = np.asanyarray(region.dataobj).astype(bool)
    if int(m.sum()) != meta["nvoxels"]:
        raise ValueError("Mask size changed")

    def read(name, frames):
        path = folder/name
        if digest(path) != receipt["outputs"][name]:
            raise ValueError(f"Changed {name}")
        im = nib.load(path)
        if im.shape != m.shape + ((frames,) if frames > 1 else ()) or not np.allclose(
                im.affine, region.affine, atol=1e-3, rtol=0):
            raise ValueError(f"Wrong full grid {name}")
        x = np.asarray(im.dataobj)
        if not np.isfinite(x).all() or np.count_nonzero(x[~m]) != 0:
            raise ValueError(f"Nonfinite values or nonzero background {name}")
        return x[m]

    extension = ".nii" if native else ".nii.gz"
    expected = {}
    for key, frames in layout(cfg).items():
        if not native and key in ("dsamples", "d_stdsamples"):
            continue
        prefix = "" if native or frames in (1, 3) else "merged_"
        expected[key] = (prefix+key+extension, frames)
    if not native:
        expected["mask"] = ("nodif_brain_mask.nii.gz", 1)
    inventory = {n for n, _ in expected.values()}
    if set(receipt["outputs"]) != inventory or {f.name for f in folder.glob("*.nii*")} != inventory:
        raise ValueError("Missing or additional posterior output")
    means = {}
    fraction_sum = np.zeros((meta["nvoxels"],cfg["njumps"]//cfg["sample_every"]), np.float32)
    constant_f1 = np.zeros(meta["nvoxels"], bool)
    individual_outside = np.zeros(meta["nvoxels"], bool)
    max_error = 0.
    norms = []
    for k, (name, frames) in expected.items():
        values = read(name, frames)
        if k == "mask" and not (values == 1).all():
            raise ValueError("Wrong mask")
        if k.startswith("mean_"):
            means[k[5:]] = values
        if k.startswith("dyads"):
            norms.append(float(np.max(np.abs(np.linalg.norm(values, axis=1)-1))))
        if frames > 3 and k in means:
            delta = float(np.max(np.abs(values.mean(1, dtype=np.float64) - means[k])))
            max_error = max(delta, max_error)
        if k.startswith("f"):
            fraction_sum += values
            individual_outside |= ((values<0)|(values>1)).any(axis=1)
            if k == "f1samples":
                constant_f1 = np.ptp(values,axis=1)==0
    total = sum(means[f"f{i+1}samples"] for i in range(cfg["nfibres"]))
    outside = total > 1.00001
    sample_outside = (fraction_sum > 1.00001).any(axis=1)
    if max_error > 2e-5 or (not native and (individual_outside | outside | sample_outside).any()):
        raise ValueError(f"Posterior consistency failure {max_error}, {total.max()}")
    return dict(files=len(expected), n=int(m.sum()), max_sample_mean_delta=max_error,
                any_individual_outside=int(individual_outside.sum()),
                any_sum_outside=int(sample_outside.sum()), mean_sum_outside=int(outside.sum()),
                outside_with_constant_f1=int((outside & constant_f1).sum()),
                max_f_sum=float(total.max()), max_axis_norm_delta=max(norms),
                receipt_sha256=digest(folder/"receipt.json"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--case", type=Path, required=True)
    p.add_argument("--label", choices=("fnit","previous","fsl","repeat","alternate"), required=True)
    a = p.parse_args()
    m = identity(a.case)
    result = verify_outputs(a.case, a.label, m)
    write(a.case/f"{a.label}_qc.json", result)
    print(a.case.name, a.label, result, flush=True)
