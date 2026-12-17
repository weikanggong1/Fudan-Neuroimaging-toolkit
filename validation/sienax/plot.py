"""Create a local quality-control page from two aligned skull masks."""
import argparse
from pathlib import Path

import nibabel as nb
import numpy as np


def draw(anat, native, reference, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    images = [nb.load(anat / "T1_brain_pre.nii.gz"),
              nb.load(native / "brain_skull.nii.gz"),
              nb.load(reference / "brain_skull.nii.gz")]
    base = images[0]
    for image in images[1:]:
        if image.shape != base.shape or not np.allclose(image.affine, base.affine, atol=.001, rtol=0):
            raise ValueError("All images must be in the same T1 grid")
    intensity = np.asarray(base.dataobj, dtype=np.float32)
    left, right = [np.asarray(im.dataobj) > 0 for im in images[1:]]
    if not (left.any() and right.any() and (intensity > 0).any()):
        raise ValueError("Empty image or skull mask")
    levels = np.flatnonzero((intensity > 0).sum(axis=(0,1)) > 0)
    cuts = levels[np.rint(np.linspace(.2,.8,4)*(len(levels)-1)).astype(int)]
    overlap = 2*int((left & right).sum())/int(left.sum()+right.sum())
    vmax = max(np.percentile(intensity[intensity > 0], 99), 1e-8)
    fig, axes = plt.subplots(1,4,figsize=(12,4),facecolor="#162235")
    colors = {"Shared":"#ffffff", "FNIT only":"#29c9fd", "Reference only":"#ff9632"}
    from matplotlib.colors import to_rgb
    for ax, z in zip(axes, cuts):
        gray = np.clip(intensity[:,:,z]/vmax, 0, 1)*.53
        rgb = np.repeat(gray[...,None],3,axis=2)
        a,b = left[:,:,z],right[:,:,z]
        for mask, color in zip((a & b, a & ~b, b & ~a), colors.values()):
            rgb[mask] = to_rgb(color)
        ax.imshow(rgb.transpose(1,0,2)[::-1], interpolation="nearest")
        ax.set_axis_off()
        ax.set_title(f"z = {z}", color="white")
    fig.suptitle(f"Skull masks on the native grid    /    Dice {overlap:.4f}", color="white")
    fig.legend(handles=[Patch(label=k,color=v) for k,v in colors.items()], ncol=3,
               labelcolor="white", frameon=False, loc="lower center")
    fig.subplots_adjust(top=.78, bottom=.17, left=.025, right=.975, wspace=.04)
    out.parent.mkdir(exist_ok=True, parents=True)
    fig.savefig(out, dpi=160, facecolor=fig.get_facecolor())
    plt.close(fig)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for arg in ("anat","native","reference","out"):
        cli.add_argument("--"+arg, required=True, type=Path)
    draw(**vars(cli.parse_args()))
