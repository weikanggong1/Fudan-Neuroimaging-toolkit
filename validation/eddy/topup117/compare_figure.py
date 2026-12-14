"""Compare one EDDY slice selected by the largest in-mask baseline error."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np


def render(reference, baseline, candidate, out):
    mask_img = nib.load(reference / "nodif_brain_mask.nii.gz")
    mask = np.asarray(mask_img.dataobj) > 0
    if mask.ndim != 3 or not mask.any():
        raise ValueError("Expected a nonempty 3D reference mask")

    images = [nib.load(folder / "data.nii.gz") for folder in (reference, baseline, candidate)]
    for image in images:
        if (image.ndim != 4 or image.shape != images[0].shape or image.shape[:3] != mask.shape
                or not np.allclose(image.affine, mask_img.affine, rtol=0, atol=1e-4)):
            raise ValueError("All images must share the reference grid and frame count")

    # Read each compressed volume once. Keep only brain voxels in memory.
    ref, old, new = (np.asarray(image.dataobj, dtype=np.float32)[mask] for image in images)
    if not all(np.isfinite(values).all() for values in (ref, old, new)):
        raise ValueError("Non-finite signal inside the reference mask")
    errors = np.abs(old - ref)
    voxel, frame = np.unravel_index(errors.argmax(), errors.shape)
    x, y, z = np.unravel_index(np.flatnonzero(mask)[voxel], mask.shape)
    active = np.nonzero(mask)[2] == z
    plane = mask[:, :, z]
    signals = [values[active, frame] for values in (ref, old, new)]
    differences = [np.abs(values - signals[0]) for values in signals[1:]]
    high = max(float(np.percentile(signals[0], 99.8)), 1.0)
    limit = max(float(np.max(differences)), 1.0)
    dx, dy = mask_img.header.get_zooms()[:2]

    fig, axes = plt.subplots(1, 5, figsize=(14, 4.35))
    fig.subplots_adjust(left=.02, right=.98, bottom=.21, top=.79, wspace=.035)
    fig.text(.02, .925, "EDDY   /   Largest baseline error", size=17, weight="bold", color="#143752")
    fig.text(.02, .855, f"Frame {frame}   ·   Slice {z}   ·   Zero-based indices   ·   Reference brain mask",
             size=10, color="#46617a")
    titles = ["FSL CUDA", "FNIT before", "FNIT after", "Error before", "Error after"]
    for i, (ax, title, values) in enumerate(zip(axes, titles, signals + differences)):
        panel = np.full(plane.shape, np.nan)
        panel[plane] = values if i < 3 else np.log1p(values)
        artist = ax.imshow(panel.T, origin="lower", aspect=dy / dx, interpolation="nearest",
                           cmap="gray" if i < 3 else "magma", vmin=0,
                           vmax=high if i < 3 else np.log1p(limit))
        if i == 0:
            signal = artist
        ax.plot(x, y, "o", ms=12, mfc="none", mec="#2fc8dd", mew=1.2)
        ax.set_title(title, size=11, color="#143752")
        ax.set_axis_off()

    bar = fig.colorbar(signal, cax=fig.add_axes([.07, .155, .47, .025]), orientation="horizontal")
    bar.set_label("Signal  ·  clipped to reference slice P99.8", size=9)
    ticks = [0] + [10**i for i in range(int(np.log10(limit)) + 1)]
    bar = fig.colorbar(artist, cax=fig.add_axes([.625, .155, .34, .025]), orientation="horizontal")
    bar.set_ticks(np.log1p(ticks), labels=[str(v) for v in ticks])
    bar.set_label("Absolute error  ·  log(1 + error) scale", size=9)
    fig.text(.02, .015, f"At the circled voxel   |   Absolute error before {errors[voxel, frame]:,.2f}"
             f"   ·   after {abs(new[voxel, frame] - ref[voxel, frame]):,.2f}", size=9, color="#143752")
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=180, format="png")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("reference", "baseline", "candidate", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    render(**vars(parser.parse_args()))
