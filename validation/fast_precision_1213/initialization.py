"""Compare FAST's initial posteriors with independent -p --nopve runs."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import nibabel as nib
import numpy as np
import torch

from fnit.fast import algorithm


def digest(path):
    with path.open("rb") as stream:
        return sha256(stream.read()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("brain", "references", "out"):
        parser.add_argument("--" + key, required=True, type=Path)
    parser.add_argument("--subject", default="sub-06")
    parser.add_argument("--steps", type=int, nargs="+", default=[1, 2, 3, 5, 19, 20])
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    if min(args.steps) < 1 or len(set(args.steps)) != len(args.steps):
        parser.error("Use distinct positive iteration counts")
    device = torch.device(args.device)
    if device.type == "cuda":
        torch.cuda.set_device(device)
        cap = min(1., 20e9 / torch.cuda.get_device_properties(device).total_memory)
        torch.cuda.set_per_process_memory_fraction(cap, device)
        torch.backends.cuda.matmul.allow_tf32 = True
    image = nib.load(args.brain)
    raw = np.asarray(image.dataobj, dtype=np.float32)
    if raw.ndim != 3 or not np.isfinite(raw).all() or raw.min() < 0:
        raise ValueError("Expected a non-negative finite 3D brain")
    reverse = np.linalg.det(image.affine[:3, :3]) > 0

    def flatten(array):
        return np.ascontiguousarray((array[::-1] if reverse else array).T).ravel()

    mask = flatten(raw) > 0
    y = torch.from_numpy(flatten(raw)[mask]).to(device)
    data = (y.double() + 1).log().float()
    result = dict(input_sha256=digest(args.brain), device=str(device),
                  voxels=len(data), distinct_log_values=int(data.unique().numel()), stages=[])
    # Emulate the previous arithmetic using the same energy and moment
    # helpers. FAST saves the normalised memberships entering update W.
    ordered = data.sort().values
    means = torch.stack([ordered[int(len(data) * f)] for f in (.25, .5, .75)])
    nearest = (data - means[:, None]).square().argmin(0)
    p = (nearest[None] == torch.arange(3, device=device)[:, None]).float()
    from fnit.fast._ordered_cuda import _energy, _moments
    from fnit.fast._fsl_cpu import thread_budget

    for step in range(1, max(args.steps)+1):
        if step in args.steps:
            folder = args.references / f"{args.subject}_{step}_0"
            paths = [folder / f"fsl_prob_{j}.nii" for j in range(3)]
            arrays = []
            for path in paths:
                im = nib.load(path)
                if im.shape != image.shape or not np.allclose(im.affine, image.affine, rtol=0, atol=1e-3):
                    raise ValueError("Reference image grid differs")
                arrays.append(flatten(np.asarray(im.dataobj, dtype=np.float32))[mask])
            reference = torch.from_numpy(np.stack(arrays)).to(device)
            if not torch.isfinite(reference).all():
                raise ValueError("Non-finite probability")
            with thread_budget(min(4, torch.get_num_threads())):
                _, _, updated = algorithm._ordered_initial(data, step-1)
            row = dict(W=step, reference_sha256=[digest(path) for path in paths])
            for key, candidate in (("previous", p), ("updated", updated)):
                norm = candidate[0]+candidate[1]+candidate[2]
                diff = (torch.where(norm > 0, candidate/norm, 0.) - reference).abs()
                row[key] = dict(unequal=int(torch.count_nonzero(diff)),
                                mae=float(diff.double().mean()), max_abs=float(diff.max()))
            result["stages"].append(row)
            print(step, row["previous"], row["updated"], flush=True)
        if step < max(args.steps):
            mu, var = _moments(data, p)
            likelihood = (-_energy(data, mu, var).double()).exp().float()
            norm = likelihood[0]+likelihood[1]+likelihood[2]
            p = torch.where(norm > 0, likelihood/norm, 0.)
    with args.out.open("x") as stream:
        json.dump(result, stream, allow_nan=False, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    main()
