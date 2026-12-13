"""Build a full-grid SynthStrip input independently of any BEDPOSTX prediction."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil

import nibabel as nib
import numpy as np

from prepare import FILES, digest, identity, write


def build(source, dest, existing=None, weights=None):
    from fnit.eddy.ukb import _prepare_brain_mask
    from fnit.weights import WEIGHT_FILES
    import torch

    meta = identity(source)
    inp = dest/"input"
    inp.mkdir(exist_ok=False, parents=True)
    src = source/"input"
    x = nib.load(src/FILES[0])
    b0 = np.loadtxt(src/"bvals").ravel() <= 50
    data = np.asanyarray(x.dataobj)
    average = np.asarray(data[..., b0],np.float32).mean(axis=-1)
    if existing is None:
        torch.cuda.set_device(0)
        torch.cuda.set_per_process_memory_fraction(min(1.,19e9/torch.cuda.get_device_properties(0).total_memory))
        image = nib.Nifti1Image(average,x.affine,header=x.header.copy())
        existing = dest/"synthstrip"
        _prepare_brain_mask(image, existing, device="cuda:0", synthstrip_weights=weights,
                            source="mean b0", input_volumes=int(b0.sum()))
    qc = json.loads((existing/"nodif_brain_mask_report.json").read_text())
    w = qc["weights"]
    registered = WEIGHT_FILES["synthstrip.1.pt"]
    if (not w["verified"] or w["sha256"] != registered[2] or w["size_bytes"] != registered[1]
            or qc["input"]["mean_sha256"] != hashlib.sha256(average.tobytes()).hexdigest()):
        raise ValueError("Different b0 or weights")
    brain = nib.load(existing/FILES[1])
    m = np.asanyarray(brain.dataobj)
    if (m.shape != x.shape[:3] or not np.allclose(brain.affine, x.affine, atol=1e-4, rtol=0)
            or not np.isin(m,[0,1]).all() or int(m.sum()) != qc["brain_voxels"]):
        raise ValueError("Invalid brain mask")
    region = m > 0
    keep = region.copy()
    keep[region] = np.any(data[region]!=0,axis=1)
    signals = data[keep]
    if not np.isfinite(signals).all() or not len(signals):
        raise ValueError("Invalid masked data")
    nib.save(nib.Nifti1Image(keep.astype(np.uint8),x.affine,header=brain.header.copy()),inp/FILES[1])
    for name in (FILES[0],"bvals","bvecs"):
        shutil.copyfile(src/name,inp/name)
    overlap = np.asanyarray(nib.load(src/FILES[1]).dataobj)>0
    meta.update(foreground_sha256=digest(source/"inputs.json"), synthstrip=w, method="synthstrip_b0",
                raw_mask=digest(existing/FILES[1]), signal_mean=qc["input"]["mean_sha256"],
                foreground_overlap=int((keep & overlap).sum()), original=int(region.sum()),
                nvoxels=int(keep.sum()), all_zero=int((region & ~keep).sum()),
                negative_samples=int((signals<0).sum()),negative_voxels=int((signals<0).any(axis=1).sum()),
                b0_nonpositive=int((signals[:,b0].mean(axis=1)<=0).sum()),
                files={k:digest(inp/k) for k in FILES})
    write(dest/"inputs.json",meta)
    print(dest.name, meta["original"],meta["all_zero"],meta["nvoxels"],meta["foreground_overlap"],flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path,required=True)
    p.add_argument("--out", type=Path,required=True)
    p.add_argument("--existing", type=Path)
    p.add_argument("--weights",type=Path)
    a = p.parse_args()
    build(a.source,a.out,a.existing,a.weights)
