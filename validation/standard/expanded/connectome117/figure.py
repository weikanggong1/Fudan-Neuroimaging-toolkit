"""Group means of verified FBC matrices, without brain images or individual tracks."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LogNorm
from metrics import check_file
from verify import verify


def group_heatmap(
    benchmark_root, report_file, figure_file, reference="reference", candidate="post"
):
    report = json.loads(report_file.read_bytes())
    verify(report, 10)
    pairs = []
    for measured in report["measured"]:
        case = f"case{measured['case']:02d}"
        paths = [benchmark_root / name / case for name in (reference, candidate)]
        receipts = [json.loads((p / "final.json").read_bytes()) for p in paths]
        check_file(paths[0] / "final.json", receipts[1]["official"])
        arrays = []
        for folder, doc in zip(paths, receipts):
            path = folder / "sift2_fbc.csv"
            check_file(path, doc["artifacts"][path.name])
            values = np.loadtxt(path, delimiter=",")
            if (
                values.shape != (84, 84)
                or np.any(~np.isfinite(values))
                or (values < 0).any()
            ):
                raise ValueError("Expected finite, nonnegative 84-by-84 FBC")
            np.fill_diagonal(values, 0)
            arrays.append(values)
        pairs.append(arrays)
    left, right = np.transpose(np.stack(pairs), (1, 0, 2, 3))
    data = [
        left.mean(axis=0),
        right.mean(axis=0),
        np.mean(np.abs(right - left), axis=0),
    ]
    strength = LogNorm(vmin=1e-5, vmax=10)
    delta = LogNorm(vmin=1e-9, vmax=1e-2)
    figure, axes = plt.subplots(1, 3, figsize=(13.7, 5.6))
    figure.subplots_adjust(top=0.76, bottom=0.15, left=0.055, right=0.985, wspace=0.21)
    color = "#163348"
    figure.text(
        0.048,
        0.925,
        "SIFT2-weighted structural connectivity",
        size=20,
        weight="bold",
        color=color,
    )
    figure.text(
        0.048,
        0.862,
        "10 participants   |   84 regions   |   Matched streamlines and tissue maps   |   Self-connections excluded",
        size=11,
        color="#466579",
    )
    for j, (ax, array, title) in enumerate(
        zip(
            axes,
            data,
            ("MRtrix3  ·  mean FBC", "FNIT  ·  mean FBC", "Mean absolute difference"),
        )
    ):
        cmap = plt.get_cmap("viridis" if j != 2 else "inferno").copy()
        cmap.set_bad("#edf2f5")
        image = ax.imshow(
            np.ma.masked_where(array == 0, array),
            norm=strength if j != 2 else delta,
            cmap=cmap,
            interpolation="nearest",
        )
        ax.set_title(
            title, loc="left", fontsize=12.5, color=color, weight="bold", pad=8
        )
        ax.axvline(41.5, color="#9cabb2", lw=0.55)
        ax.axhline(41.5, color="#9cabb2", lw=0.55)
        for axis in (ax.xaxis, ax.yaxis):
            axis.set_ticks([20.5, 62.5], ["Left", "Right"])
        ax.tick_params(labelsize=10, colors=color, length=0, pad=5)
        for edge in ax.spines.values():
            edge.set_visible(False)
        bar = figure.colorbar(
            image,
            ax=ax,
            orientation="horizontal",
            pad=0.115,
            aspect=32,
            fraction=0.05,
            ticks=[1e-5, 1e-3, 0.1, 10] if j != 2 else [1e-9, 1e-7, 1e-5, 1e-3, 1e-2],
        )
        bar.outline.set_visible(False)
        bar.ax.tick_params(labelsize=9, colors=color, length=0)
        bar.ax.minorticks_off()
    figure.text(
        0.048,
        0.035,
        "Gray cells are zero. Both group means share a log scale. Differences use the separate scale at right.",
        fontsize=10,
        color="#466579",
    )
    figure.savefig(figure_file, dpi=170, facecolor="white")
    plt.close(figure)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    group_heatmap(args.output, args.output / "results.json", args.output / "fbc.png")
