"""Plot the validated 91k comparison. Use only exported software agreement metrics."""

import argparse
import csv
import json
from pathlib import Path
from statistics import median

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import PercentFormatter


def read_table(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def label(name):
    key = name.removeprefix("CIFTI_STRUCTURE_")
    if key == "BRAIN_STEM":
        return "Brain stem"
    region, side = key.rsplit("_", 1)
    text = {
        "DIENCEPHALON_VENTRAL": "Ventral diencephalon",
        "ACCUMBENS": "Accumbens",
    }.get(region, region.title().replace("_", " "))
    return f"{text}   {side[0]}"


def make_plot(folder):
    meta = json.loads((folder / "summary.json").read_bytes())
    if not meta["final"] or meta["paired"] != 10 or meta["frames"] != 184:
        raise ValueError("Expected the final ten-case, 184-frame comparison")
    rows = read_table(folder / "structures.csv")
    subjects = [f"sub-{n:02d}" for n in range(1, 11)]
    names = sorted({r["structure"] for r in rows})
    lookup = {(r["structure"], r["subject"]): r for r in rows}
    if len(rows) != 210 or len(lookup) != 210 or len(names) != 21:
        raise ValueError("Expected 21 distinct structures per participant")
    names.sort(
        key=lambda key: median(float(lookup[key, sub]["mean_r"]) for sub in subjects)
    )
    for sub in subjects:
        if sum(int(lookup[name, sub]["points"]) for name in names) != 91282:
            raise ValueError("Wrong brain model")
    for r in read_table(folder / "structure_summary.csv"):
        for value in ["mean_r", "nrmse"]:
            measured = median(float(lookup[r["structure"], s][value]) for s in subjects)
            if abs(measured - float(r[value + "_median"])) > 1e-12:
                raise ValueError("Inconsistent structure-level summary")

    dark, muted = "#102c45", "#456175"
    fig, axes = plt.subplots(1, 2, figsize=(13.6, 10.4), sharey=True)
    fig.subplots_adjust(left=0.19, right=0.91, top=0.82, bottom=0.13, wspace=0.36)
    fig.text(
        0.044,
        0.958,
        "FNIT    /    fMRIPrep 25.2.4     •     ds000114     •     10 participants     •     184 frames",
        fontsize=11,
        color=muted,
        weight="bold",
    )
    fig.text(
        0.044,
        0.907,
        "Agreement across 21 CIFTI structures",
        fontsize=24,
        weight="bold",
        color=dark,
    )
    fig.text(
        0.044,
        0.87,
        "Each dot represents one participant. Diamonds and labels show the median across participants.",
        fontsize=12,
        color=muted,
    )
    y = np.arange(len(names))
    axes[0].set_yticks(y, [label(n) for n in names], fontsize=11)
    for index, (k, title, color) in enumerate(
        [
            ("mean_r", "Mean temporal correlation", "#087772"),
            ("nrmse", "Normalized RMSE", "#B35326"),
        ]
    ):
        ax = axes[index]
        a = np.array([[float(lookup[n, sub][k]) for sub in subjects] for n in names])
        if not np.isfinite(a).all():
            raise ValueError("Invalid metrics")
        ax.set_xlim(
            (min(0.65, np.floor(20 * a.min()) / 20 - 0.015), 1.013)
            if index == 0
            else (0, np.ceil(20 * a.max()) / 20 + 0.005)
        )
        ax.set_ylim(len(names) - 0.4, -0.6)
        for j in range(len(y)):
            if j % 2 == 0:
                ax.axhspan(j - 0.47, j + 0.47, color="#f1f6f8", zorder=-1)
        ax.grid(axis="x", color="#dce5ed", lw=0.7, zorder=0)
        for j, vals in enumerate(a):
            pos = y[j] + np.linspace(-0.17, 0.17, len(vals))
            ax.scatter(vals, pos, fc=color, alpha=0.4, s=22, linewidths=0, zorder=2)
            med = median(vals)
            ax.scatter(
                med,
                y[j],
                marker="D",
                s=49,
                fc=color,
                ec="white",
                linewidth=0.9,
                zorder=3,
            )
            ax.text(
                1.035,
                y[j],
                f"{med:.4f}" if index == 0 else f"{med:.2%}",
                transform=ax.get_yaxis_transform(),
                ha="left",
                va="center",
                color=color,
                fontsize=10.4,
                weight="bold",
            )
        ax.tick_params(length=0, pad=8, labelcolor=dark)
        ax.spines[:].set_visible(False)
        ax.set_title(
            title, loc="left", fontsize=13.5, pad=12, color=color, weight="bold"
        )
        if index == 1:
            ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    fig.text(
        0.044,
        0.058,
        "Correlations exclude constant time series. RMSE includes all samples and is divided by the reference RMS.",
        color=muted,
        fontsize=11,
    )
    fig.text(
        0.044,
        0.029,
        "L and R indicate hemisphere. Rows are ordered by median correlation. Matching uses structure, vertex and voxel indices.",
        color=muted,
        fontsize=10.5,
    )
    fig.savefig(folder / "agreement.png", dpi=155, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--directory", type=Path, default=Path(__file__).resolve().parent
    )
    make_plot(parser.parse_args().directory)
