"""Independent assessment figure for three matching FNIT and reference results."""
from pathlib import Path
import argparse

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
import nibabel as nib
import numpy as np


def plot(baseline, candidate, reference, output):
    """Display matched coronal slices. Only the comparison process reads references."""
    orange, cyan = "#ffb054", "#4ce3e3"
    fig, axes = plt.subplots(3, 3, figsize=(11.8, 11.1), facecolor="#101b29")
    fig.subplots_adjust(left=.045, right=.988, top=.875, bottom=.07, wspace=.03, hspace=.225)
    fig.text(.045, .96, "Cortical reconstruction  /  Matched T1w comparisons",
             color="white", size=18, weight="bold")
    fig.text(.045, .929, "OpenNeuro  ds000114   •   ses-test   /   Identical field of view within each row",
             color="#b7cce3", size=11)
    for col, name in enumerate(("FreeSurfer 8.2", "FNIT " + baseline.name, "FNIT " + candidate.name)):
        axes[0, col].set_title(name, color="white", pad=13, size=12, weight="bold")
    rows = (("08", "aseg", "White matter hypointensities  /  label 77", 77),
            ("06", "surface.defects", "Topology defects  /  nonzero mask", None),
            ("07", "aparc.a2009s+aseg", "Destrieux  /  cortical parcels", None))
    for i, (case, key, title, code) in enumerate(rows):
        folders = [reference / ("holdout08" if case == "08" else "subjects/ds000114_sub-"+case),
                   baseline / ("sub-"+case), candidate / ("sub-"+case)]
        images = [nib.load(folder / "mri" / (key+".mgz")) for folder in folders]
        t1 = nib.load(folders[0] / "mri/orig.mgz")
        if any(im.shape != t1.shape or not np.allclose(im.affine, t1.affine, rtol=0, atol=1e-4)
               for im in images) or nib.aff2axcodes(t1.affine) != ("L", "I", "A"):
            raise ValueError("Expected paired conformed LIA volumes")
        data = [np.asarray(im.dataobj) for im in images]
        mask = [d == code if code else d > (11000 if i == 2 else 0) for d in data]
        if i == 2:
            k = 128
            center = (128, 116)
            half = 87
        else:
            k = int(mask[0].sum(axis=(0, 1)).argmax())
            ij = np.argwhere(mask[0][:, :, k])
            center = np.round(np.median(ij, axis=0)).astype(int)
            half = 21 if i == 0 else 48
        x, y = center
        sl = np.s_[max(0, x-half):x+half, max(0, y-round(.7*half)):y+round(.7*half), k]
        bottom = axes[i, 0].get_position().y0
        fig.text(.045, bottom-.026, f"sub-{case}     {title}     •     coronal index {k}",
                 color="#e0ecfc", size=10.4)
        for col, ax in enumerate(axes[i]):
            ax.axis("off")
            ax.imshow(np.asarray(t1.dataobj)[sl].T, cmap="gray", vmin=0, vmax=154,
                      interpolation="nearest", origin="upper")
            area = mask[col][sl].T
            if i == 2:
                colors = (data[col][sl].T % 100 * 17) % 74
                ax.imshow(np.ma.masked_where(~area, colors), cmap="turbo", alpha=.84,
                          vmin=0, vmax=73, interpolation="nearest", origin="upper")
            else:
                overlay = np.zeros((*area.shape, 4))
                overlay[area] = matplotlib.colors.to_rgba(orange if i == 0 else cyan, .92)
                ax.imshow(overlay, interpolation="nearest", origin="upper")
    if output.exists():
        raise FileExistsError(output)
    fig.savefig(output, dpi=155)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("baseline", "candidate", "reference", "output"):
        parser.add_argument(name, type=Path)
    plot(**vars(parser.parse_args()))
