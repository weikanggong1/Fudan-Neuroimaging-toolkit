"""Draw a canonical axial slice using the exact files recorded by audit.py."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import nibabel as nib
import numpy as np

from validation.standard.anatomy import digest
from .audit import TASKS


def render(report, native, standard, candidate, case, out):
    if out.exists():
        raise FileExistsError(out)
    records = {r["function"]: r for r in json.loads(report.read_text())["rows"] if r["case"] == case}
    if set(records) != set(TASKS):
        raise ValueError("The report must contain all five tasks for the selected case")
    fig, axes = plt.subplots(5, 3, figsize=(8.5, 12.8), facecolor="white")
    fig.subplots_adjust(.16, .04, .92, .91, wspace=.09, hspace=.21)
    fig.text(.04, .962, "FNIT   /   T1w agreement", fontsize=19, weight="bold", color="#162f47")
    fig.text(.04, .937, f"ds000114     •     case {case:02d}     •     mid-axial sections in RAS orientation",
             fontsize=11, color="#456075")
    for j, name in enumerate(("FreeSurfer 8.2 CPU", "FNIT H200", "Difference")):
        axes[0, j].set_title(name, fontsize=12, pad=8, color="#162f47")
    subject = f"sub-{case:02d}"
    for row, (name, (folder, _, _, kind, key)) in enumerate(TASKS.items()):
        rec = records[name]
        run = standard / folder if standard is not None else candidate
        a = native / subject / name / "native.nii.gz"
        b = run / subject / name / "1/fnit.nii.gz"
        if digest(a) != rec["reference_sha256"] or digest(b) != rec["candidate_sha256"]:
            raise ValueError("Output files changed after scoring")

        def slice_at(p):
            im = nib.as_closest_canonical(nib.load(p))
            return (np.asarray(im.dataobj)[:, :, im.shape[2] // 2].T.astype(float),
                    im.header.get_zooms()[1] / im.header.get_zooms()[0])

        (x, aspect), (y, _) = slice_at(a), slice_at(b)
        categorical = kind in ("mask", "labels")
        if kind == "mask":
            x, y = (x > 0).astype(float), (y > 0).astype(float)
        diff = (x != y) if categorical else abs(x - y)
        if kind == "labels":
            labels = np.unique(np.concatenate([x.ravel(), y.ravel()]))
            x, y = np.searchsorted(labels, x), np.searchsorted(labels, y)
        high = max(x.max() if categorical else np.percentile(x, 99.9), 1e-10)
        for j, plane in enumerate((x, y, diff)):
            ax = axes[row, j]
            palette = "gray"
            if j == 2:
                if categorical:
                    palette = ListedColormap(["#0b192a", "#ffbe53"])
                else:
                    palette = "magma"
                high = 1 if categorical else max(1e-10, diff.max())
            art = ax.imshow(plane, interpolation="nearest", origin="lower",
                            vmin=0, vmax=high, aspect=aspect, cmap=palette)
            ax.axis("off")
            if j == 2 and not categorical:
                cax = ax.inset_axes([1.03, .10, .035, .80])
                fig.colorbar(art, cax=cax, ticks=[0, high], format="%.3g")
                cax.tick_params(labelsize=8, length=2)
        title = name.removeprefix("FNIT_").replace("SegPlus", "Seg+")
        axes[row, 0].text(-.08, .5, title, ha="right", va="center",
                          transform=axes[row, 0].transAxes, fontsize=10, weight="bold", color="#162f47")
        measure = {"dice":"Dice", "r":"r", "mae":"MAE"}[key]
        axes[row, 2].text(.5, -.06, f"{measure} {rec['value']:.7f}",
                          transform=axes[row, 2].transAxes, ha="center", va="top", fontsize=9)
    fig.savefig(out, dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--report", type=Path, required=True)
    p.add_argument("--native", type=Path, required=True)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--standard", type=Path)
    g.add_argument("--candidate", type=Path)
    p.add_argument("--case", type=int, default=2, choices=range(1, 11))
    p.add_argument("--out", type=Path, required=True)
    render(**vars(p.parse_args()))
