"""Plot a measured cortical pair on the independent fsLR-32k area mesh."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
from matplotlib import colors, pyplot as plt
from matplotlib.collections import PolyCollection
import nibabel as nib
import numpy as np

if __package__:
    from . import surface_pair as pair
else:
    import surface_pair as pair


def plot(candidate, reference, subject, out):
    folder = reference / subject
    record = pair.read(folder / "paired.json")
    source, = (candidate / subject).rglob("*.dtseries.nii")
    target = folder / "reference.dtseries.nii"
    pair.require(record["subject"] == subject and record["status"] == "paired"
                 and pair.digest(source) == record["candidate_outputs"]["dtseries"]
                 and pair.digest(target) == record["reference_outputs"]["reference.dtseries.nii"],
                 "Mismatched surface results")
    x, y, axis, _ = pair.ordered_cifti(source, target)
    fig = plt.figure(figsize=(11.2, 7.5), facecolor="white")
    ink = "#142d40"
    color = "#086878"
    fig.text(0.06, 0.935, "Cortical BOLD after MSMSulc registration", fontsize=20,
             weight="bold", color=ink)
    fig.text(0.06, 0.892, f"OpenNeuro ds000114    /    {subject}    /    fingerfootlips"
             "    /    184 frames    /    lateral views", color="#49606d", fontsize=11)
    scale = colors.LogNorm(vmin=1e-5, vmax=1e-2, clip=True)
    cmap = plt.get_cmap("magma")
    for h, side, start, sign in [("L", "LEFT", 0.04, -1), ("R", "RIGHT", 0.515, 1)]:
        p, t = pair.coordinates(folder / h / "area.surf.gii")
        selected = axis.name == "CIFTI_STRUCTURE_CORTEX_" + side
        mae = np.full(len(p), np.nan)
        mae[axis.vertex[selected]] = np.abs(x[:, selected] - y[:, selected]).mean(axis=0)
        values = mae[t].mean(axis=1)
        points = p[t]
        depth = sign * points[..., 0].mean(axis=1)
        order = np.argsort(depth)
        surface = points[:, :, 1:] * np.array([sign, 1])
        face_color = cmap(scale(np.maximum(values, 1e-5)))
        face_color[~np.isfinite(values)] = [0.84, 0.86, 0.87, 1]
        ax = fig.add_axes([start, 0.485, 0.445, 0.366])
        ax.add_collection(PolyCollection(surface[order], facecolors=face_color[order],
                                         edgecolors="none", antialiased=False))
        ax.autoscale_view()
        ax.set_aspect("equal")
        ax.set_axis_off()
        ax.text(0, 1, h, color=ink, transform=ax.transAxes, weight="bold", fontsize=14)
    fig.text(0.064, 0.428, "Mean absolute error", fontsize=11, weight="bold", color=ink)
    bar = fig.add_axes([0.305, 0.428, 0.61, 0.018])
    fig.colorbar(plt.cm.ScalarMappable(norm=scale, cmap=cmap), cax=bar,
                 orientation="horizontal", extend="both")
    fig.text(0.064, 0.37, "BOLD units. Each triangle averages its three vertices. "
             "Gray indicates missing cortical support.", fontsize=9, color="#49606d")
    mask = np.where(axis.vertex >= 0)[0]
    dist = np.abs(x[:, mask] - y[:, mask])
    frame, j = np.unravel_index(dist.argmax(), dist.shape)
    idx = mask[j]
    side = str(axis.name[idx]).split("_")[-1].lower()
    fig.text(0.064, 0.313, f"Largest single-frame difference    /    {side} cortex, "
             f"vertex {axis.vertex[idx]}    /    {dist[frame, j]:.3f} BOLD units",
             color=ink, fontsize=11, weight="bold")
    ax = fig.add_axes([0.105, 0.09, 0.83, 0.192])
    times = np.arange(len(x)) * 2.5
    ax.axvline(times[frame], color="#99abb3", lw=1, zorder=1)
    ax.plot(times, y[:, idx], c=color, label="Independent reference", lw=1.5)
    ax.plot(times, x[:, idx], c="#d45029", label="FNIT", lw=1.1, ls="--")
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_xlim(0, times[-1])
    ax.set_ylabel("BOLD", color=ink)
    ax.set_xlabel("Time (s)", color=ink)
    ax.tick_params(labelsize=9, colors=ink)
    ax.legend(fontsize=8, loc="best", frameon=True, ncol=2)
    with out.open("xb") as stream:
        fig.savefig(stream, format="png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--subject", required=True)
    parser.add_argument("--out", type=Path, required=True)
    plot(**vars(parser.parse_args()))
