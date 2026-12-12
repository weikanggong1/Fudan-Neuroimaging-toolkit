"""Plot masked central sections of the independent real diffusion acquisition."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np

from .anatomy import digest


def _slice(image):
    z = image.shape[2] // 2
    return np.asarray(image.dataobj[:, :, z], dtype=np.float64)


def _read(receipt, key, mask):
    record = json.loads(receipt.read_text())
    if record["status"] != "paired":
        raise ValueError("A completed pair is required")
    item = record["metrics"][key]
    region = nib.as_closest_canonical(nib.load(mask))
    foreground = _slice(region) > 0
    planes = []
    for role in ("reference", "candidate"):
        path = receipt.parent / item[role + "_file"]
        if digest(path) != item[role + "_sha256"]:
            raise ValueError("Result changed since scoring")
        image = nib.as_closest_canonical(nib.load(path))
        if (image.shape[:3] != region.shape
                or not np.allclose(image.affine, region.affine, rtol=0, atol=1e-3)):
            raise ValueError("Image and mask grids differ")
        planes.append(_slice(image))
    original, candidate = planes
    difference = np.abs(original - candidate)
    if original.ndim == 3:
        # The third panel averages absolute differences, not signed residuals.
        planes = [p.mean(axis=-1) for p in planes]
        difference = difference.mean(axis=-1)
    dx, dy = region.header.get_zooms()[:2]
    return [np.ma.masked_where(~foreground, p).T for p in [*planes, difference]], dy / dx


def eddy_boundary(receipt, mask):
    """Describe all samples in the outer x/z planes and their complement."""
    item = json.loads(receipt.read_text())["metrics"]["corrected_dwi"]
    # render() has already checked the result hashes and the common mask grid.
    a, b = [nib.load(receipt.parent / item[role + "_file"]).get_fdata()
            for role in ("reference", "candidate")]
    if a.shape != (48, 120, 24, 22) or b.shape != a.shape:
        raise ValueError("Expected the reduced EDDY acquisition")
    foreground = np.asarray(nib.load(mask).dataobj) > 0
    edge = np.zeros_like(foreground)
    edge[[0, -1]] = True
    edge[:, :, [0, -1]] = True
    total = np.abs(a[foreground] - b[foreground]).sum()
    output = {}
    for label, keep in (("outer", edge & foreground), ("inner", ~edge & foreground)):
        ref, fnit = a[keep].ravel(), b[keep].ravel()
        difference = np.abs(ref - fnit)
        data = dict(n=ref.size, reference_nonzero=np.count_nonzero(ref),
                    fnit_nonzero=np.count_nonzero(fnit), mae=float(difference.mean()),
                    share=float(difference.sum()/total) if total > 0 else None)
        if ref.std() and fnit.std():
            data["r"] = float(np.corrcoef(ref, fnit)[0, 1])
        output[label] = data
    return output


def _ticks(bar, upper, lower):
    values = [lower, (lower + upper)/2, upper]
    bar.set_ticks(values, labels=[f"{x:.3g}" for x in values])
    bar.ax.tick_params(length=2, labelsize=9, colors="#274c60")
    bar.outline.set_visible(False)


def render(full, eddy, case_dir, eddy_dir, output):
    fig = plt.figure(figsize=(10.8, 9.6), facecolor="white")
    fig.text(.045, .943, "FNIT  /  Diffusion comparisons", fontsize=21,
             weight="bold", color="#15344a")
    fig.text(.045, .905, "OpenNeuro ds003138    •    one acquisition    •    masked central axial slices in RAS orientation",
             color="#426277", fontsize=11)
    for x, title in zip([.26, .485, .795], ["Original software", "FNIT", "Absolute difference"]):
        fig.text(x, .86, title, ha="center", color="#15344a", fontsize=12, weight="bold")
    rows = [
        ("TOPUP", "Field (Hz)", full/"FNIT_topup/1/record.json", "field_hz", case_dir, "RdBu_r"),
        ("EDDY", "22-frame mean", eddy/"FNIT_eddy/1/record.json", "corrected_dwi", eddy_dir, "gray"),
        ("NODDI", "ODI", full/"FNIT_noddi/1/record.json", "ODI", case_dir, "viridis"),
    ]
    for index, (label, subtitle, receipt, key, folder, cmap) in enumerate(rows):
        planes, aspect = _read(receipt, key, folder / "mask.nii")
        lower = min(0., *(float(x.min()) for x in planes[:2]))
        upper = max(float(x.max()) for x in planes[:2])
        if key == "field_hz":
            upper = max(abs(lower), upper)
            lower = -upper
        bottom = .603 - .256*index
        fig.text(.045, bottom+.124, label, fontsize=12, weight="bold", color="#15344a")
        fig.text(.045, bottom+.096, subtitle, fontsize=9, color="#426277")
        for j, (x, plane) in enumerate(zip([.16, .385, .695], planes)):
            axis = fig.add_axes([x, bottom, .20, .230])
            axis.axis("off")
            delta = j == 2
            lo, hi = (0., float(plane.max())) if delta else (lower, upper)
            cm = plt.get_cmap("magma" if delta else cmap).copy()
            cm.set_bad("#f1f4f6")
            shown = axis.imshow(plane, interpolation="nearest", origin="lower",
                                vmin=lo, vmax=hi or 1., cmap=cm, aspect=aspect)
            if j > 0 and hi > lo:
                scale = fig.add_axes([x+.207, bottom+.026, .009, .177])
                _ticks(fig.colorbar(shown, cax=scale), hi, lo)
            elif delta and hi == 0:
                axis.text(.5, .5, "All zero", transform=axis.transAxes, ha="center",
                          color="white", fontsize=10, weight="bold")
    fig.text(.045, .045, "Left and middle share one scale per row. EDDY differences are averaged after taking the absolute value.",
             color="#426277", fontsize=10)
    fig.savefig(output, dpi=165)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full", type=Path, required=True, help="TOPUP and NODDI result root")
    parser.add_argument("--eddy", type=Path, required=True, help="Cropped EDDY result root")
    parser.add_argument("--case-dir", type=Path, required=True, help="Full subject input folder")
    parser.add_argument("--eddy-dir", type=Path, required=True, help="Reduced subject input folder")
    parser.add_argument("--out", type=Path, required=True, help="Target figure")
    options = parser.parse_args()
    if options.case_dir.name != options.eddy_dir.name:
        parser.error("Both selections must refer to the same subject")
    for root, folder in ((options.full, options.case_dir), (options.eddy, options.eddy_dir)):
        expected = json.loads((root / "extra_inputs.json").read_text())
        if expected["mask.nii"] != digest(folder / "mask.nii"):
            raise ValueError("Input mask changed since evaluation")
    render(options.full / options.case_dir.name, options.eddy / options.eddy_dir.name,
           options.case_dir, options.eddy_dir, options.out)
    receipt = options.eddy / options.eddy_dir.name / "FNIT_eddy/1/record.json"
    print(json.dumps(eddy_boundary(receipt, options.eddy_dir/"mask.nii"), indent=2))
