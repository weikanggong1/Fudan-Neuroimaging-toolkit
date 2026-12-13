"""Compare FNIT mesh anatomy against an independent FreeSurfer subject."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import nibabel as nib
import numpy as np
import torch


@torch.inference_mode()
def compare(candidate, reference, device="cuda:0", *, verify_native=False):
    grid = nib.load(candidate / "mri/orig.mgz")

    def read(root, name):
        image = nib.load(root / "mri" / (name + ".mgz"))
        if (image.shape[:3] != grid.shape or
                not np.allclose(image.affine, grid.affine, atol=1e-4, rtol=0)):
            raise ValueError(f"{name}: inconsistent image geometry")
        return torch.as_tensor(np.array(image.dataobj, dtype=np.float32), device=device)

    first, second = read(candidate, "orig"), read(reference, "orig")
    stats = {}
    if verify_native:
        for name in ("rawavg.mgz", "orig/001.mgz"):
            a, b = (nib.load(root / "mri" / name) for root in (candidate, reference))
            if (a.shape != b.shape or not np.allclose(a.affine, b.affine, atol=1e-4, rtol=0)
                    or not np.array_equal(np.asanyarray(a.dataobj), np.asanyarray(b.dataobj))):
                raise ValueError(f"native volumes differ: {name}")
        if first.shape != second.shape or first.ndim != 3 or not (first-second).abs().le(1).all():
            raise ValueError("invalid conformed volume or difference larger than one intensity unit")
        stats["orig"] = {"verified_native": True, "unequal": int((first != second).sum()),
                         "max_abs": float((first-second).abs().max())}
    elif not torch.equal(first, second):
        raise ValueError("conformed original volumes differ; check subject and session")
    for key in ("synthstrip", "nu", "T1", "brainmask", "norm", "brain", "antsdn.brain"):
        x, y = read(candidate, key), read(reference, key)
        if (x.shape != y.shape or x.ndim != 3 or not torch.isfinite(x).all()
                or not torch.isfinite(y).all()):
            raise ValueError(f"{key}: invalid volume")
        inside = y > 0
        support = x > 0
        xval, yval = x[inside].double(), y[inside].double()
        delta = xval - yval
        corr = torch.corrcoef(torch.stack((xval, yval)))[0, 1]
        stats[key] = {
            "all_voxels": y.numel(), "unequal": int(torch.count_nonzero(x != y)),
            "max_abs": float((x - y).abs().max()),
            "dice_nonzero": float(2.0 * (inside & support).sum().double() /
                                  (inside.sum() + support.sum())),
            "reference_positive": {"n": len(yval), "mae": float(delta.abs().mean()),
                                   "rmse": float(delta.square().mean().sqrt()),
                                   "bias": float(delta.mean()), "r": float(corr)},
        }
    # Experimental control-point scheme. Only compare label support, not
    # the numerical distribution of target means from two different priors.
    x, y = read(candidate, "ctrl_pts"), read(reference, "ctrl_pts")
    if x.shape != y.shape or x.ndim != 4 or x.shape[-1] != 6:
        raise ValueError("expected six control-point frames")
    stages = []
    for i in range(3):
        a, b = x[..., i] > 0, y[..., i] > 0
        if not a.any() or not b.any() or not torch.equal(a, x[..., i+3] > 0):
            raise ValueError("invalid or empty control point set")
        stages.append({"pass": i+1, "candidate": int(a.sum()), "reference": int(b.sum()),
                       "same_location_and_label": int((a & b & (x[..., i] == y[..., i])).sum())})
    stats["ctrl_pts"] = stages
    return stats


def render(pairs, output):
    """Render an offline axial comparison for pre-verified pairs of subject roots."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = len(pairs)
    fig = plt.figure(figsize=(13.2, 2.45 * rows + 1.15), facecolor="white")
    columns = ("FreeSurfer 8.2 brain", "FNIT brain", "T1 error", "norm error", "brain error")
    grid = fig.add_gridspec(rows, 5, left=0.065, right=0.924, top=0.87, bottom=0.117,
                            wspace=0.035, hspace=0.04)
    for i, (candidate, reference) in enumerate(pairs):
        def read(source, key):
            image = nib.load(source / "mri" / (key + ".mgz"))
            return np.asarray(image.dataobj[23:233, 120, 23:233], dtype=np.float32).T
        maps = [read(reference, "brain"), read(candidate, "brain")]
        maps.extend(abs(read(candidate, k) - read(reference, k)) for k in ("T1", "norm", "brain"))
        for j, (values, title) in enumerate(zip(maps, columns)):
            ax = fig.add_subplot(grid[i, j])
            ax.set_xticks([])
            ax.set_yticks([])
            for edge in ax.spines.values():
                edge.set_visible(False)
            if i == 0:
                ax.set_title(title, fontsize=12, pad=10)
            if j == 0:
                ax.set_ylabel(candidate.name, fontsize=13, labelpad=10)
            if j < 2:
                ax.imshow(values, origin="lower", cmap="gray", vmin=0, vmax=145, interpolation="nearest")
                ax.text(0.94, 0.05, "L", color="white", ha="right", transform=ax.transAxes)
            else:
                error = ax.imshow(values, origin="lower", cmap="magma", vmin=0, vmax=10,
                                  interpolation="nearest")
    cax = fig.add_axes((0.94, 0.20, 0.012, 0.57))
    bar = fig.colorbar(error, cax=cax, ticks=range(0, 11, 2), extend="max")
    bar.ax.set_title("|Δ|", fontsize=12, pad=9)
    fig.text(0.065, 0.038, "OpenNeuro ds000114  /  ses-test     •     Axial LIA index 120"
             "     •     Absolute intensity error against the corresponding FreeSurfer volume",
             fontsize=11, color="#344659")
    fig.savefig(output, dpi=155, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("reference", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--verify-native", action="store_true",
                        help="Require matching native images and report conform differences up to one level")
    args = parser.parse_args()
    result = compare(args.candidate, args.reference, args.device, verify_native=args.verify_native)
    with args.output.open("x", encoding="utf-8") as out:
        json.dump(result, out, indent=2, allow_nan=False)
        out.write("\n")
