"""Verify native block geometry, exact mask partition and complete posterior maps."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import time

import nibabel as nib
import numpy as np

from prepare import identity, write, digest
from reference import blocks


def layout(config):
    n = config["njumps"]//config["sample_every"]
    maps = {"mean_S0samples": 1, "mean_dsamples": 1, "dsamples": n}
    if config["model"] == 2:
        maps.update(mean_d_stdsamples=1, d_stdsamples=n)
    for i in range(1, config["nfibres"]+1):
        maps[f"dyads{i}"] = 3
        maps[f"mean_f{i}samples"] = 1
        for key in ["f", "th", "ph"]:
            maps[f"{key}{i}samples"] = n
    return maps


def merge(root, out):
    meta = identity(root)
    record = json.loads((out/"fit.json").read_text())
    plan = json.loads((out/"plan.json").read_text())
    if any(record[k] != v for k, v in plan.items()) or record["input_sha256"] != digest(root/"inputs.json"):
        raise ValueError("Reference and case disagree")
    cfg = meta["config"]
    for name, opt in [("model", "model"), ("nfibres", "nf"), ("burnin", "burnin"),
                      ("njumps", "njumps"), ("sample_every", "sampleevery")]:
        if f"--{opt}={cfg[name]}" not in plan["options"]:
            raise ValueError(f"Reference mismatch for {name}")
    start = time.perf_counter()
    img = nib.load(root/"input/data.nii.gz")
    original = np.asanyarray(img.dataobj)
    mask = np.asarray(nib.load(root/"input/nodif_brain_mask.nii.gz").dataobj) > 0
    parts = blocks(mask, record["target"])
    if len(parts) != record["parts"] or len(record["rows"]) != len(parts):
        raise ValueError("Missing native fits")
    count = np.zeros(mask.shape, np.uint16)
    shapes = layout(cfg)
    merged = {name: np.zeros(mask.shape+(frames,), dtype=np.float32) for name, frames in shapes.items()}

    def read(i):
        folder = out/f"part-{i:04d}"
        n, z, y0, y1, selected = parts[i]
        row = json.loads((folder/"receipt.json").read_text())
        if row != record["rows"][i] or (row["part"], row["voxels"], row["z"], row["y0"],
                                        row["y1"], row["seed"]) != (i,n,z,y0,y1,record["seed"]+2*i):
            raise ValueError(f"Wrong part {i}")
        region = np.s_[:, y0:y1, z:z+1]
        affine = img.affine.copy()
        affine[:3, 3] = nib.affines.apply_affine(affine, [0,y0,z])

        def values(name, frames):
            image = nib.load(folder/(name+".nii"))
            # FSL squeezes trailing singleton spatial axes on scalar maps.
            target = selected.shape + (frames,)
            if (*image.shape, *((1,)*(4-image.ndim))) != target or not np.allclose(
                    image.affine, affine, atol=1e-3, rtol=0):
                raise ValueError(f"Wrong grid {i} {name} {image.shape} {target}")
            return np.asarray(image.dataobj).reshape(target)

        if not np.array_equal(values("mask",1)[...,0], selected):
            raise ValueError(f"Changed mask {i}")
        if not np.array_equal(values("data", img.shape[-1]), original[region]):
            raise ValueError(f"Changed signal {i}")
        keep = selected.astype(bool)
        data = {name: values(name, frames)[keep] for name, frames in shapes.items()}
        if any(not np.isfinite(v).all() for v in data.values()):
            raise ValueError(f"Nonfinite reference {i}")
        return region, keep, data

    with ThreadPoolExecutor(4) as pool:
        for roi, keep, values in pool.map(read, range(len(parts))):
            count[roi] += keep
            for name, y in values.items():
                merged[name][roi][keep] = y
    if not np.array_equal(count, mask) or int(count.sum()) != meta["nvoxels"]:
        raise ValueError("Dropped or duplicated voxels")
    for name, volume in merged.items():
        if volume.shape[-1] == 1:
            volume = volume[..., 0]
        nib.save(nib.Nifti1Image(volume, img.affine), out/(name+".nii"))
    merge_s = time.perf_counter()-start
    wall = record["prepare_s"] + record["parallel_s"] + merge_s
    output = {name+".nii": digest(out/(name+".nii")) for name in shapes}
    receipt = dict(**plan, outputs=output, voxels=int(count.sum()), merge_s=merge_s,
                   native_s=wall, prepare_s=record["prepare_s"], parallel_s=record["parallel_s"],
                   subprocess_sum_s=record["subprocess_sum_s"], merge_script=digest(__file__),
                   fit_sha256=digest(out/"fit.json"))
    write(out/"receipt.json", receipt)
    print(root.name, out.name, "merged", int(count.sum()), "seconds", round(wall, 3), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--case", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True, help="Completed reference directory")
    args = p.parse_args()
    merge(args.case, args.out)
