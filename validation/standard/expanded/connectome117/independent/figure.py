"""Create the ten-case group graph and time/accuracy figure from checked matrices."""

import argparse
import json
from pathlib import Path
import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
import nibabel as nib
import numpy as np
from score import read_case, require, score, details


def make_figure(references, candidates, repeats, atlases, output):
    stats = score(references, candidates)
    details(stats, references, candidates, repeats)
    rows = stats["measured"]
    centers = []
    group = []
    for row in rows:
        i = row["case"]
        first, ref = read_case(references, i)
        _, fn = read_case(candidates, i)
        _, rep = read_case(repeats, i, seed=1)
        atlas = atlases[i - 1]
        from hashlib import sha256

        require(
            sha256(atlas.read_bytes()).hexdigest() == first["input_files"]["atlas_dwi"],
            "atlas mismatch",
        )
        vol = nib.load(atlas)
        data = np.asarray(vol.dataobj)
        idx = np.nonzero(data)
        label = data[idx].astype(np.int64)
        require(label.min() == 1 and label.max() == 84, "atlas labels")
        sizes = np.bincount(label, minlength=85)[1:]
        require((sizes > 0).all(), "node absent")
        centers_ijk = np.column_stack(
            [np.bincount(label, weights=axis, minlength=85)[1:] / sizes for axis in idx]
        )
        xyz = nib.affines.apply_affine(vol.affine, centers_ijk)
        require(np.isfinite(xyz).all(), "node absent")
        centers.append(xyz - xyz.mean(0))
        group.append([r["sift2_fbc"] for r in (ref, fn, rep)])
    node = np.mean(centers, axis=0)[:, :2]
    mat = np.mean(group, axis=0)
    for m in mat:
        np.fill_diagonal(m, 0)
    a, b = np.triu_indices(84, 1)
    peak = mat.max()
    colors = ["#41536c", "#008672", "#9a6320"]
    fig = plt.figure(figsize=(13.4, 8.6), facecolor="white")
    grid = fig.add_gridspec(
        2,
        3,
        left=0.058,
        right=0.968,
        top=0.852,
        bottom=0.103,
        wspace=0.28,
        hspace=0.51,
        height_ratios=[1.24, 1],
    )
    navy = "#182e46"
    fig.text(
        0.045,
        0.944,
        "Independent tractography   /   84 regions",
        fontsize=21,
        weight="bold",
        color=navy,
    )
    fig.text(
        0.045,
        0.905,
        "10 participants    •    117 DWI volumes    •    10,000 seed attempts each    •    strongest 100 group FBC edges, axial projection",
        fontsize=11,
        color="#526579",
    )
    for j, title in enumerate(
        ("MRtrix3  /  seed 0", "FNIT PyTorch  /  seed 0", "MRtrix3  /  seed 1")
    ):
        ax = fig.add_subplot(grid[0, j])
        w = mat[j, a, b]
        edges = np.argsort(w)[-100:]
        lines = np.stack([node[a[edges]], node[b[edges]]], axis=1)
        strength = (w[edges] / peak) ** 0.5
        ax.add_collection(
            LineCollection(
                lines,
                linewidths=0.3 + 3 * strength,
                colors=[
                    mpl.colors.to_rgba(colors[j], 0.14 + 0.81 * f) for f in strength
                ],
            )
        )
        ax.scatter(
            *node.T,
            s=11 + 4 * np.sqrt(mat[j].sum(1)),
            facecolor=colors[j],
            edgecolors="white",
            lw=0.45,
            zorder=3,
        )
        ax.set_aspect("equal")
        ax.autoscale_view()
        ax.axis("off")
        ax.set_title(title, color=colors[j], fontsize=12, weight="bold")
        ax.text(0.02, 0.48, "L", transform=ax.transAxes, color="#6e7d8b")
        ax.text(0.94, 0.48, "R", transform=ax.transAxes, color="#6e7d8b")
    for j, (label, measure) in enumerate(
        (
            ("Full pipeline  /  seconds", "time"),
            ("Streamline count  /  Pearson r", "count"),
            ("FBC  /  Pearson r", "sift2_fbc"),
        )
    ):
        ax = fig.add_subplot(grid[1, j])
        if measure == "time":
            vals = np.array(
                [
                    [
                        r["times"]["complete"][k + "_seconds"]
                        for k in ("original", "fnit")
                    ]
                    for r in rows
                ]
            )
            names = ["MRtrix3", "FNIT"]
            c = colors[:2]
        else:
            vals = np.array(
                [
                    [r[k][measure]["all_offdiag"]["r"] for k in ("metrics", "repeat")]
                    for r in rows
                ]
            )
            names = ["FNIT vs ref.", "Repeat vs ref."]
            c = colors[1:]
        ax.plot([0, 1], vals.T, color="#c6d1db", lw=1.2, zorder=2)
        for k in range(2):
            median = np.median(vals[:, k])
            ax.scatter([k] * 10, vals[:, k], color=c[k], s=25, alpha=0.83, zorder=3)
            ax.scatter(
                k, median, marker="D", color=c[k], s=95, ec="white", lw=1.1, zorder=4
            )
            ax.annotate(
                f"{median:.2f}" if not j else f"{median:.3f}",
                (k, median),
                xytext=(-13 if not k else 13, 0),
                textcoords="offset points",
                ha="right" if not k else "left",
                va="center",
                color=c[k],
                weight="bold",
            )
        ax.set_xlim(-0.62, 1.62)
        if not j:
            ax.set_ylim(0, vals.max() * 1.07)
        else:
            ax.set_ylim(min(0.5, vals.min() - 0.04), 1)
        ax.set_xticks([0, 1], names)
        ax.set_title(label, color=navy, fontsize=11.2, pad=10, weight="bold")
        ax.spines[:].set_visible(False)
        ax.tick_params(colors="#505f70", length=0, pad=6)
        ax.grid(axis="y", color="#e4ebf1")
        ax.set_axisbelow(True)
    fig.text(
        0.045,
        0.025,
        "Lines pair the same person. Diamonds mark medians. Correlations use all 3,486 non-self edges per person. Reference: MRtrix3 seed 0.",
        fontsize=10,
        color="#526579",
    )
    fig.savefig(output, dpi=155)
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("manifest", type=Path)
    args = p.parse_args()
    files = [
        (args.manifest.parent / r["atlas_dwi"]).resolve(strict=True)
        for r in json.loads(args.manifest.read_text())
    ]
    root = args.output
    make_figure(
        root / "reference",
        root / "independent",
        root / "repeat",
        files,
        root / "agreement.png",
    )
