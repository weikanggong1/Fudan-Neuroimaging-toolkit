"""Plot full-volume agreement and actual projections for the prespecified outlier."""
import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

from audit import FROZEN, Path, collect, read_json


def draw(args):
    report = read_json(args.report)["long"]
    records, chains = collect(args, "long", read_json(args.reports / "long.json"), 6)
    if report["cases"][5]["runs"] != records:
        raise ValueError("Source maps differ from the audit")
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.spines.left": False, "axes.spines.bottom": False,
                         "axes.titleweight": "bold", "axes.titlepad": 12,
                         "axes.labelcolor": "#27384e", "text.color": "#152b41",
                         "xtick.color": "#394a5e", "ytick.color": "#394a5e"})
    fig = plt.figure(figsize=(13.2, 8.25), facecolor="white")
    fig.text(.045, .94, "BEDPOSTX   /   Second-fibre fraction", weight="bold", fontsize=19)
    fig.text(.045, .903, "OpenNeuro ds000114    •    10 participants    •    71 volumes    •    "
             "512 voxels per participant    •    1,000 burn-in + 1,250 sampling steps", color="#536877")
    series = (("original", "Single chain", "#245cb6", "o"),
              ("averaged", "Two-chain means", "#008678", "D"),
              ("fsl_repeat", "FSL repeat", "#be6512", "^"),
              ("fnit_repeat", "FNIT repeat", "#9760a5", "s"))
    legend = [Line2D([0], [0], color=c, marker=m, linestyle="none", label=label, markersize=7)
              for _, label, c, m in series]
    fig.legend(handles=legend, ncol=4, loc="upper center", bbox_to_anchor=(.5, .885), frameon=False)
    x = np.arange(1, 11)
    for pos, metric, title in ((.066, "r", "A    Pearson correlation"),
                               (.565, "mae", "B    Mean absolute error")):
        ax = fig.add_axes([pos, .555, .397, .205])
        ax.axvspan(5.52, 6.48, color="#e9eff6", zorder=0)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#dbe2ea")
        ax.set_title(title, loc="left")
        for n, (key, _, color, marker) in enumerate(series):
            y = [row["metrics"][key][metric] for row in report["cases"]]
            ax.scatter(x + (n - 1.5) * .16, y, marker=marker, color=color, s=31)
        ax.set_xticks(x, [f"{i:02d}" for i in x])
        ax.set(xlim=(.5, 10.5), xlabel="Participant")
        ax.tick_params(length=0)
    fig.text(.045, .414, "C    Participant 06  /  maximum projection through 8 slices", weight="bold", fontsize=12)
    images = [chains[key][:count].mean(0).max(axis=2).T for count in (1, 8) for key in ("fsl", "fnit")]
    for n, (title, img) in enumerate(zip(("FSL 1", "FNIT 1", "FSL 8 mean", "FNIT 8 mean"), images)):
        ax = fig.add_axes([.045 + n * .113, .192, .102, .163])
        im = ax.imshow(img, cmap="magma", origin="lower", interpolation="nearest",
                       vmin=0, vmax=max(a.max() for a in images))
        ax.set_axis_off()
        ax.set_title(title, fontsize=10, pad=6)
    fig.colorbar(im, cax=fig.add_axes([.087, .146, .355, .011]), orientation="horizontal")
    fig.text(.044, .144, "f2", fontsize=10, weight="bold")
    ext = report["cases"][5]["extended"]
    ax = fig.add_axes([.615, .159, .342, .216])
    fig.text(.554, .414, "D    Participant 06  /  all pairs across 8 chains", weight="bold", fontsize=12)
    rng = np.random.default_rng(1)
    for i, (key, color) in enumerate((("fsl", "#be6512"), ("fnit", "#9760a5"), ("fnit_fsl", "#245cb6"))):
        values = ext["pair_summary"][key]["r"]
        ax.scatter(values, 2 - i + rng.uniform(-.21, .21, len(values)), s=17, alpha=.65, color=color)
        ax.plot([np.median(values)] * 2, [2 - i - .27, 2 - i + .27], color="#14243a", lw=2.5)
    ax.set_yticks([2, 1, 0], ["FSL × FSL  28", "FNIT × FNIT  28", "FNIT × FSL  64"])
    ax.grid(axis="x", color="#dbe2ea")
    ax.set_axisbelow(True)
    ax.set_xlabel("Pearson r   /   black bars show medians")
    ax.tick_params(length=0)
    score = ext["averaged"]
    fig.text(.045, .035, f"Participant 06    •    Eight-chain means: r = {score['r']:.3f}.  "
             f"Only {score['support_both']} of 512 voxels reached f2 ≥ 0.1 in both means.  "
             "All scores use all 512 voxels.", fontsize=11, weight="bold")
    if args.image.exists():
        raise FileExistsError(args.image)
    fig.savefig(args.image, dpi=165)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reports", type=Path, default=FROZEN)
    for flag in ("standard-run", "out", "original", "reference", "report", "image"):
        parser.add_argument("--" + flag, type=Path, required=True)
    draw(parser.parse_args())
