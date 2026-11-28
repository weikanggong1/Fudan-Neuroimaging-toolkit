"""Draw the CC0 CON03 mean-EPI comparison used in the FNIT MCFLIRT documentation."""
import argparse
import hashlib
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import nibabel as nib
import numpy as np

PUBLIC_BYTES = 37_650_675
PUBLIC_MD5 = "e076fec7438bb3140bb53b4507b97955"


def verify_public_source(path):
    # OpenNeuro v5.0.1 git-annex key for the compressed CON03 resting-state run.
    if path.stat().st_size != PUBLIC_BYTES:
        raise ValueError("Input size differs from the published CON03 file")
    digest = hashlib.md5()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    if digest.hexdigest() != PUBLIC_MD5:
        raise ValueError("Input differs from the OpenNeuro v5.0.1 CON03 git-annex object")
    image = nib.load(path)
    if image.shape != (64, 64, 42, 180):
        raise ValueError("Expected the full CON03 time series")
    return image


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-bold", required=True, type=Path)
    parser.add_argument("--fsl-mean", required=True, type=Path)
    parser.add_argument("--fnit-mean", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--metrics", type=Path)
    args = parser.parse_args()
    raw = verify_public_source(args.input_bold)
    means = []
    for path in (args.fsl_mean, args.fnit_mean):
        image = nib.load(path)
        if image.shape != raw.shape[:3] or not np.allclose(image.affine, raw.affine, atol=1e-3, rtol=0):
            raise ValueError("The mean EPI does not share the published CON03 native grid")
        data = nib.as_closest_canonical(image).get_fdata(dtype=np.float32)
        if not np.isfinite(data).all():
            raise ValueError("Nonfinite mean EPI data")
        means.append(data)
    fsl, fnit = means
    difference = np.abs(fnit - fsl)
    positive = fsl[fsl > 0]
    if positive.size == 0:
        raise ValueError("The reference EPI is empty")
    display_max = float(np.percentile(positive, 99.5))
    signal = fsl > 0.1 * np.percentile(positive, 98)
    diff_max = float(np.percentile(difference[signal], 99.5))
    if diff_max <= 0:
        diff_max = float(difference.max()) or 1.0
    slices = np.rint(np.array([0.35, 0.50, 0.65]) * (fsl.shape[2] - 1)).astype(int)
    fig = plt.figure(figsize=(9.0, 8.25), facecolor="white")
    grid = fig.add_gridspec(
        3, 4, width_ratios=[1, 1, 1, 0.06],
        left=0.17, right=0.89, bottom=0.07, top=0.89, hspace=0.09, wspace=0.055,
    )
    fig.text(0.17, 0.963, "Motion-corrected mean EPI", fontsize=18, weight="bold", ha="left")
    fig.text(
        0.17, 0.923, "OpenNeuro ds001226 v5.0.1   |   sub-CON03   |   180 frames",
        fontsize=10, color=".30", ha="left",
    )
    panels = [(fsl, "FSL"), (fnit, "FNIT"), (difference, "Absolute\ndifference")]
    for row, (volume, label) in enumerate(panels):
        for col, slice_index in enumerate(slices):
            ax = fig.add_subplot(grid[row, col])
            im = ax.imshow(
                volume[:, :, slice_index].T, origin="lower", interpolation="nearest",
                cmap="magma" if row == 2 else "gray", vmin=0,
                vmax=diff_max if row == 2 else display_max,
            )
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_visible(False)
            if row == 0:
                ax.set_title(f"Axial slice {slice_index}", fontsize=10, pad=6)
            if col == 0:
                ax.set_ylabel(label, rotation=0, ha="right", va="center", fontsize=12, labelpad=10)
        if row in (1, 2):
            cax = fig.add_subplot(grid[:2, 3] if row == 1 else grid[2, 3])
            bar = fig.colorbar(im, cax=cax)
            bar.locator = MaxNLocator(nbins=4, min_n_ticks=2)
            bar.update_ticks()
            bar.ax.tick_params(labelsize=8)
            bar.set_label("EPI intensity" if row == 1 else "Absolute difference", fontsize=9)
    fig.text(
        0.17, 0.027, "Native-grid slices in closest RAS orientation. FSL and FNIT share one intensity scale.",
        fontsize=8, color=".35", ha="left",
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=180, facecolor="white", metadata={"Software": "FNIT mean-EPI comparison"})
    plt.close(fig)
    fsl_signal, fnit_signal = (volume[signal].astype(np.float64) for volume in (fsl, fnit))
    metrics = {
        "dataset": "OpenNeuro ds001226 v5.0.1, sub-CON03",
        "license": "CC0",
        "raw_bytes": PUBLIC_BYTES,
        "raw_md5": PUBLIC_MD5,
        "frames": raw.shape[-1],
        "native_shape": list(fsl.shape),
        "closest_ras_axial_slices": slices.tolist(),
        "mean_epi_shared_display_max": display_max,
        "absolute_difference_display_max": diff_max,
        "signal_voxels": int(signal.sum()),
        "signal_ncc": float(np.corrcoef(fsl_signal, fnit_signal)[0, 1]),
        "signal_mae": float(np.abs(fsl_signal - fnit_signal).mean()),
        "whole_grid_max_absolute_difference": float(difference.max()),
    }
    if args.metrics:
        args.metrics.parent.mkdir(parents=True, exist_ok=True)
        args.metrics.write_text(json.dumps(metrics, indent=2, allow_nan=False) + "\n")
    print(json.dumps(metrics, allow_nan=False))


if __name__ == "__main__":
    main()
