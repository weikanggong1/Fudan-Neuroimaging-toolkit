"""Prepare the uncropped FNIT and xfibres inputs from the standard benchmark."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import shutil

import nibabel as nib
import numpy as np

FILES = ("data.nii.gz", "nodif_brain_mask.nii.gz", "bvals", "bvecs")
PROTOCOLS = {
    "dual": dict(model=2, nfibres=3, burnin=1000, njumps=1250, sample_every=25),
    "single": dict(model=1, nfibres=2, burnin=200, njumps=200, sample_every=10),
}


def digest(path):
    h = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(2**20), b""):
            h.update(block)
    return h.hexdigest()


def write(path, value):
    with path.open("x") as f:
        json.dump(value, f, indent=2, allow_nan=False)
        f.write("\n")


def identity(root):
    meta = json.loads((root/"inputs.json").read_text())
    if meta["files"] != {k: digest(root/"input"/k) for k in FILES}:
        raise ValueError("Inputs changed")
    return meta


def prepare(folder, root, gradients=None):
    if gradients is None:
        frozen = Path(__file__).resolve().parents[2]/"standard"/"advanced_dwi.public.json"
        expected = json.loads(frozen.read_text())["inputs"]
        keys = ("corrected.nii", "mask.nii", "bval", "corrected.bvec")
        src = [folder/k for k in keys]
        mode = "dual"
    else:
        info = json.loads((folder/"inputs.json").read_text())
        expected = {**info["sha256"], **info["derived"]}
        keys = ("dwi", "b0_mask", "bval", "bvec")
        src = [folder/"dwi.nii", folder/"mask.nii", gradients/"dwi.bval", gradients/"dwi.bvec"]
        mode = "single"
    hashes = {k: digest(file) for k, file in zip(keys, src)}
    if any(hashes[k] != expected[k] for k in keys):
        raise ValueError("Different inputs from the standard benchmark")
    image, brain = map(nib.load, src[:2])
    if image.shape[:3] != brain.shape or not np.allclose(image.affine, brain.affine, atol=1e-4, rtol=0):
        raise ValueError("Mask and signal geometry differ")
    bvals, bvecs = np.loadtxt(src[2]).ravel(), np.loadtxt(src[3])
    if (image.shape[3] != len(bvals) or bvecs.shape != (3, len(bvals)) or
            not np.isfinite(bvecs).all() or not np.isfinite(bvals).all() or
            not np.any(bvals <= 50) or not np.allclose(np.linalg.norm(bvecs[:, bvals > 50], axis=0), 1, atol=.005)):
        raise ValueError("Invalid bvals or bvecs")
    m = np.asarray(brain.dataobj)
    if not np.isin(m, (0, 1)).all() or not m.any():
        raise ValueError("Expected a binary mask")
    original = m.astype(bool)
    data = np.asanyarray(image.dataobj)[original]
    if not np.isfinite(data).all():
        raise ValueError("Non-finite masked signal")
    valid = original.copy()
    valid[original] = np.any(data != 0, axis=1)
    if not valid.any():
        raise ValueError("No usable signal")
    inp = root/"input"
    inp.mkdir(parents=True, exist_ok=False)
    with src[0].open("rb") as f, (inp/FILES[0]).open("xb") as stream:
        with gzip.GzipFile(filename="", fileobj=stream, mode="wb", compresslevel=1, mtime=0) as gz:
            shutil.copyfileobj(f, gz, length=2**20)
    nib.save(nib.Nifti1Image(valid.astype(np.uint8), brain.affine, header=brain.header.copy()), inp/FILES[1])
    for i in [2, 3]:
        shutil.copyfile(src[i], inp/FILES[i])
    record = dict(protocol=mode, config=PROTOCOLS[mode], source=hashes, shape=image.shape,
                  voxel_mm=list(map(float, image.header.get_zooms()[:3])),
                  original=int(original.sum()), all_zero=int((original & ~valid).sum()),
                  nvoxels=int(valid.sum()), negative_samples=int((data < 0).sum()),
                  negative_voxels=int((data < 0).any(axis=1).sum()),
                  b0_nonpositive=int((data[:, bvals <= 50].mean(axis=1) <= 0).sum()),
                  files={k: digest(inp/k) for k in FILES})
    write(root/"inputs.json", record)
    print(mode, root.name, record["original"], record["all_zero"], record["nvoxels"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", required=True, type=Path)
    p.add_argument("--gradients", type=Path, help="ds000114 standard bval/bvec directory (single-shell only)")
    p.add_argument("--out", required=True, type=Path)
    a = p.parse_args()
    prepare(a.data, a.out, a.gradients)
