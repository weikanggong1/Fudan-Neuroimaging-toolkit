"""Isolated negative-control experiment. No reference used in local updates."""
from pathlib import Path
import argparse
import json
import hashlib
import nibabel as nib
import numpy as np
import torch
from fnit.convertwarp.core import _PullField, _field_image
from fnit.applywarp.core import _spatial_grid, _fsl_voxel_matrix, FSL_FNIRT_DISPLACEMENT_FIELD


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def trial(a, warp, old, target):
    device = torch.device("cpu")
    reference = nib.load(a)
    field = _PullField(warp, device, "relative")
    axes = torch.meshgrid(*(torch.linspace(0, n - 1, min(5, n), dtype=torch.float64)
                           for n in field.shape), indexing="ij")
    grid = torch.stack(axes).reshape(3, -1)
    scaled = torch.as_tensor(field.scaled)
    probes = (scaled[:3, :3] @ grid + scaled[:3, 3:4]).reshape(3, *axes[0].shape)
    src = field.values[None].contiguous(memory_format=torch.channels_last_3d)
    samples, _ = field.sample(probes, prepared_source=src)
    x = np.column_stack((probes.reshape(3, -1).T.numpy(), np.ones(grid.shape[1])))
    fit = np.linalg.lstsq(x, samples.reshape(3, -1).T.numpy(), rcond=None)[0]
    affine = np.eye(4)
    affine[:3] = fit.T
    inv = torch.from_numpy(np.linalg.inv(affine)[:3, :3])
    ref = _spatial_grid(reference.shape, _fsl_voxel_matrix(reference), device).reshape(3, *reference.shape)
    def measure(delta):
        mapped, valid = field.sample(ref + delta.double(), prepared_source=src)
        diff = ref - mapped
        step = (inv @ diff.reshape(3, -1)).view_as(ref)
        return step, valid, diff.norm(dim=0)
    data = torch.from_numpy(nib.load(old).get_fdata(dtype=np.float32)).movedim(-1, 0)
    step, valid, distance = measure(data)
    norm = step.abs().amax(0)
    sites = valid & (norm >= .01)
    delta = step * (.025 / norm.clamp_min(.025))
    trial = (data.double() + delta).float()
    next_step, inside, next_distance = measure(trial)
    accept = sites & inside & (next_step.abs().amax(0) < norm) & (next_distance < distance)
    updated = torch.where(accept[None], trial, data)
    nib.save(_field_image(reference, updated, intent_code=FSL_FNIRT_DISPLACEMENT_FIELD), target)
    reread = torch.from_numpy(nib.load(target).get_fdata(dtype=np.float32)).movedim(-1, 0)
    assert torch.equal(reread, updated)
    final = measure(reread)[0].abs().amax(0)
    return dict(start=int((norm >= .01).sum()), end=int((final >= .01).sum()), interior=int(sites.sum()),
                changed=int(accept.sum()), input_sha256=sha(old), output_sha256=sha(target))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "reference", "baseline", "out"):
        p.add_argument("--" + name, type=Path, required=True)
    args = p.parse_args()
    args.out.mkdir(exist_ok=False)
    rows = []
    for i in range(1, 11):
        case = f"sub-{i:02d}"
        folder = args.data / f"batch{1 + (i-1)%5}" / case / "FNIT_fnirt/1"
        previous = args.baseline / "invwarp" / case
        row = trial(folder / "first.nii", folder / "native_coeff.nii",
                    previous / "new/inv.nii", args.out / (case + ".nii"))
        record = json.loads((previous / "audit.json").read_text())
        assert record["signatures"]["new"]["inv.nii"] == row["input_sha256"]
        assert row["start"] == record["metrics"]["above"]
        rows.append(row)
    # All candidates exist before the first reference segmentation is read.
    for i, row in enumerate(rows, 1):
        case = f"sub-{i:02d}"
        base = args.baseline / "invwarp" / case
        official = args.reference / case / "native.nii"
        assert json.loads((base / "audit.json").read_text())["reference"] == sha(official)
        ref = nib.load(official).get_fdata()
        for key, path in (("before", base / "new/inv.nii"), ("after", args.out / (case + ".nii"))):
            error = np.linalg.norm(nib.load(path).get_fdata() - ref, axis=3)
            row[key] = dict(mean_mm=float(error.mean()), maximum_mm=float(error.max()),
                            ge_1mm=int((error >= 1).sum()))
        row["case"] = i
        print(i, row["start"], row["end"], row["before"]["mean_mm"], row["after"]["mean_mm"])
    (args.out / "results.json").write_text(json.dumps(rows, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
