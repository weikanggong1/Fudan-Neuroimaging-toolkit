"""Render central axial sections from the prespecified first held-out case."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
from validation.standard.anatomy import digest


def read(p):
    return json.loads(p.read_text())


def load(path, sha=None):
    if sha is not None and digest(path) != sha:
        raise ValueError("Image changed after scoring")
    return np.asarray(nib.load(path).dataobj, dtype=np.float32)


def panel(destination, title, subtitle, lines):
    fig, axes = plt.subplots(
        len(lines),
        3,
        figsize=(11.8, 3.5 * len(lines) + 1.1),
        squeeze=False,
        facecolor="#f5f7fa",
    )
    fig.subplots_adjust(
        left=0.038, right=0.935, top=0.84, bottom=0.053, wspace=0.07, hspace=0.23
    )
    fig.text(0.05, 0.95, title, color="#142e48", fontsize=17, weight="bold")
    fig.text(0.05, 0.904, subtitle, color="#47596e", fontsize=11)
    for row, (name, reference, pre, post, roi, cmap, unit) in enumerate(lines):
        z = reference.shape[-1] // 2
        select = roi[:, :, z]
        coords = np.argwhere(select)
        lower = np.maximum(coords.min(0) - 7, 0)
        upper = coords.max(0) + 8

        def crop(x, lower=lower, upper=upper, z=z):
            return np.rot90(x[lower[0] : upper[0], lower[1] : upper[1], z])

        vmin, vmax = np.percentile(reference[roi], [1, 99])
        if cmap == "RdBu_r":
            delta = max(abs(1 - vmin), abs(1 - vmax))
            vmin, vmax = 1 - delta, 1 + delta
        emax = max(np.percentile(pre[roi], 99), np.percentile(post[roi], 99), 1e-7)
        for col, values in enumerate((reference, pre, post)):
            ax = axes[row, col]
            ax.set_axis_off()
            if col == 0:
                im = ax.imshow(
                    crop(reference),
                    cmap=cmap,
                    vmin=vmin,
                    vmax=vmax,
                    interpolation="nearest",
                )
                ax.set_title(name, fontsize=11, loc="left", color="#142e48")
            else:
                ax.set_facecolor("#0c101b")
                img = np.where(roi, values, np.nan)
                ax.imshow(
                    crop(reference),
                    cmap="gray",
                    vmin=vmin,
                    vmax=vmax,
                    interpolation="nearest",
                    alpha=0.35,
                )
                im = ax.imshow(
                    crop(img),
                    cmap="inferno",
                    vmin=0,
                    vmax=emax,
                    interpolation="nearest",
                )
                which = "Before" if col == 1 else "After"
                ax.set_title(
                    f"{which}  |  {values[roi].mean():.5f} {unit}",
                    fontsize=11,
                    loc="left",
                    color="#142e48",
                )
            if col != 1:
                colorbar = fig.colorbar(im, ax=ax, fraction=0.043, pad=0.035)
                colorbar.ax.tick_params(labelsize=8)
    fig.savefig(destination, dpi=155)
    plt.close(fig)


def mmorf_plot(root, before, after, dest):
    reference = root / "mm-gpu/3"
    roi = load(root / "mm/3/ref/mask.nii") > 0
    lines = []
    for kind in ("warp", "jacobian"):
        key = "native_" + kind + ".nii"
        ref = load(reference / key, read(reference / "native.json")["outputs"][key])
        err = []
        for folder in [before, after]:
            p = folder / "3"
            row = read(p / "paired.json")
            if row["reference"] != digest(reference / "native.json") or row[
                "candidate"
            ] != digest(p / "timing.json"):
                raise ValueError("Mismatched pair")
            name = "mmorf_" + kind + ".nii.gz"
            new = load(p / "fnit" / name, read(p / "timing.json")["outputs"][name])
            err.append(
                np.linalg.norm(new - ref, axis=-1)
                if kind == "warp"
                else np.abs(new - ref)
            )
        if kind == "warp":
            lines.append(
                (
                    "FSL GPU displacement norm (mm)",
                    np.linalg.norm(ref, axis=-1),
                    *err,
                    roi,
                    "viridis",
                    "mm",
                )
            )
        else:
            lines.append(("FSL GPU Jacobian determinant", ref, *err, roi, "RdBu_r", ""))
    panel(
        dest,
        "MMORF    /    Held-out case 03",
        "Axial slice 34   ·   Mean foreground errors over all slices   ·   Shared error scale within each row",
        lines,
    )


def eddy_plot(root, before, after, dest):
    ref_path = root / "eddy_cuda/3"
    ref = load(
        ref_path / "native.nii",
        read(ref_path / "reference.json")["outputs"]["native.nii"],
    )
    roi = load(root / "input/3/mask.nii") > 0
    b = np.loadtxt(root / "input/3/bval").ravel()
    errors = []
    for folder in [before, after]:
        run = folder / "3"
        pair = read(run / "paired.json")
        if pair["hashes"]["timing"] != digest(run / "1/timing.json") or pair["hashes"][
            "reference"
        ] != digest(ref_path / "reference.json"):
            raise ValueError("Mismatched pair")
        name = "fnit.nii.gz" if (run / "1/fnit.nii.gz").is_file() else "fnit.nii"
        errors.append(
            np.abs(
                load(run / "1" / name, read(run / "1/timing.json")["outputs"][name])
                - ref
            )
        )
    lines = []
    for shell in [1000, 2000]:
        group = b == shell
        lines.append(
            (
                f"FSL GPU mean   b = {shell}",
                ref[..., group].mean(-1),
                *(x[..., group].mean(-1) for x in errors),
                roi,
                "gray",
                "",
            )
        )
    panel(
        dest,
        "EDDY    /    Held-out case 03",
        "Axial slice 34   ·   Brain MAE over all slices and frames in each shell   ·   Paired colour scales",
        lines,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("function", choices=["eddy", "mmorf"])
    for name in ("root", "before", "after", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    (eddy_plot if args.function == "eddy" else mmorf_plot)(
        args.root, args.before, args.after, args.out
    )


if __name__ == "__main__":
    main()
