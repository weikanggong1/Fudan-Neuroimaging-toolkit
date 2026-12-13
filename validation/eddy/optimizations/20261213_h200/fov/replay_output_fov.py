"""Replay final masks on the reduced ds003138 scan, without fitting EDDY again.

Run on CPU with the project checkout on PYTHONPATH. Only the support of the
native output is used as a target. Native parameters are a separate geometry
control. Neither replay includes the original outlier replacement procedure.
"""
from argparse import ArgumentParser
import hashlib
import json
from pathlib import Path

import nibabel as nib
import numpy as np
import torch

from fnit.eddy.fsl2111_strict.geometry import identity_grid, quadratic_ec_basis
from fnit.eddy.fsl2111_strict.warp import unwarp_scan_to_model


def digest(path):
    with path.open("rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def score(raw, mask, native, keep, edge):
    values = np.where(keep[..., None], raw, 0.0)
    candidate = mask & keep
    support = mask & (native != 0).any(-1)
    delta = np.abs(values.astype(float) - native)
    return dict(kept=int(candidate.sum()), native_positive=int(support.sum()),
                missed=int((support & ~candidate).sum()),
                extra=int((candidate & ~support).sum()),
                mae=float(delta[mask].mean()), edge_mae=float(delta[mask & edge].mean()),
                inner_mae=float(delta[mask & ~edge].mean()),
                r=float(np.corrcoef(values[mask].ravel(), native[mask].ravel())[0, 1]))


def replay(data, pair):
    source = json.loads((data / "provenance.json").read_text())
    if source["source"] != "ds003138" or source["crop"] != "36:84,:,22:46":
        raise ValueError("Expected the standard reduced ds003138 acquisition")
    checksums = source["sha256"]
    for name in ("dwi.nii", "mask.nii", "bval", "bvec", "acqparams.txt", "index.txt"):
        if digest(data / name) != checksums[name]:
            raise ValueError(f"Changed input: {name}")
    record = pair / "rescored.json"
    row = json.loads((record if record.is_file() else pair / "record.json").read_text())
    if row["status"] != "paired" or row["function"] != "FNIT_eddy":
        raise ValueError("A completed EDDY pair is required")

    def verified(field, side):
        output = row["metrics"][field]
        path = pair / output[side + "_file"]
        if digest(path) != output[side + "_sha256"]:
            raise ValueError(f"Changed output: {path.name}")
        return path

    dwi = nib.load(data / "dwi.nii")
    mask = nib.load(data / "mask.nii")
    native = nib.load(verified("corrected_dwi", "reference"))
    if dwi.shape != (48, 120, 24, 22) or dwi.shape != native.shape or mask.shape != dwi.shape[:3]:
        raise ValueError("Expected matching 22-volume images and 3D mask")
    for image in (native, mask):
        if not np.allclose(image.affine, dwi.affine, rtol=0, atol=1e-4):
            raise ValueError("Mismatched grid")
    mask = np.asarray(mask.dataobj) > 0
    native = native.get_fdata(dtype=np.float32)
    raw = dwi.get_fdata(dtype=np.float32)
    acquisitions = np.loadtxt(data / "acqparams.txt", ndmin=2)
    indices = np.loadtxt(data / "index.txt", dtype=int).ravel() - 1
    if len(indices) != raw.shape[-1] or np.any(indices != 0):
        raise ValueError("Expected a shared first acquisition row")
    phase = torch.tensor(acquisitions[0, :3], dtype=torch.float32)
    readout = torch.tensor(acquisitions[0, 3], dtype=torch.float32)
    shape, spacing = mask.shape, dwi.header.get_zooms()[:3]
    edge = np.zeros(shape, bool)
    edge[[0, -1], :, :] = True
    edge[:, :, [0, -1]] = True
    grid = identity_grid(shape, "cpu", torch.float32)
    basis = quadratic_ec_basis(shape, spacing, "cpu")
    susceptibility = torch.zeros_like(grid[0])
    scale = 100.0 / float(raw[..., 0][mask].mean())
    results = {}
    for side in ("candidate", "reference"):
        params = torch.tensor(np.loadtxt(verified("motion", side)), dtype=torch.float32)
        if params.shape != (raw.shape[-1], 16) or not torch.isfinite(params).all():
            raise ValueError("Invalid movement and EC parameters")
        images = []
        masks = {name: np.ones(shape, bool) for name in ("fsl_cuda", "fsl_cpu")}
        for p, volume in zip(params, np.moveaxis(raw, -1, 0)):
            scan = torch.as_tensor(np.copy(volume)) * scale
            previous = None
            for mode, fov in masks.items():
                y, valid, _, _ = unwarp_scan_to_model(
                    scan, p[:6], p[6:], susceptibility, phase, readout, spacing,
                    pe_extrapolation_valid=True, grid=grid, basis=basis, output_fov=mode)
                if previous is not None and not torch.equal(previous, y):
                    raise ValueError("Mask policy must not change the unmasked intensities")
                previous = y
                fov &= valid.numpy()
            images.append(y.numpy() / scale)
        replayed = np.stack(images, -1)
        if not np.all(np.isfinite(replayed)) or not np.all(np.isfinite(native)):
            raise ValueError("Nonfinite intensity")
        results[side] = {k: score(replayed, mask, native, m, edge) for k, m in masks.items()}
    return dict(scope="Fixed parameters on raw frames, no outlier replacement; CPU diagnostic",
                inputs=checksums, native_sha256=row["metrics"]["corrected_dwi"]["reference_sha256"],
                parameter_sha256={side: row["metrics"]["motion"][side + "_sha256"]
                                  for side in results}, results=results)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="Directory from --reduced-eddy")
    parser.add_argument("--pair", type=Path, required=True, help="Paired result directory with record.json")
    parser.add_argument("--out", type=Path, required=True, help="New diagnostic JSON file")
    args = parser.parse_args()
    result = replay(args.data, args.pair)
    with args.out.open("x") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps(result["results"], indent=2))
