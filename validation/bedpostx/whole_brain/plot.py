"""Plot same-rank BEDPOSTX fractions and axial errors on the original voxel grid."""
import argparse
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
from matplotlib import colors, pyplot as plt
import nibabel as nib
import numpy as np


INK, MUTED, TEAL = "#143349", "#496376", "#00675e"
OUTSIDE, LOW, INVALID = "#060e16", "#a7b5c1", "#ff624f"
THRESHOLD = 0.1


def maps(folder, reference, mask, *, native=False):
    """Collect masked values in native order so both dyads use the same basis."""
    def read(stem, tail=(), optional=False):
        paths = [folder / (stem + ext) for ext in (".nii", ".nii.gz")]
        found = [path for path in paths if path.is_file()]
        if not found and optional:
            return None
        if len(found) != 1:
            raise ValueError(f"Expected one {stem} in {folder}")
        image = nib.load(found[0])
        if (image.shape != mask.shape + tail or
                not np.allclose(image.affine, reference.affine, rtol=0, atol=1e-3)):
            raise ValueError(f"Grid mismatch: {found[0]}")
        return np.asarray(image.dataobj)[mask].astype(np.float64)

    result = []
    for rank in (1, 2, 3):
        f = read(f"mean_f{rank}samples", optional=rank == 3)
        v = read(f"dyads{rank}", (3,), optional=rank == 3)
        if f is None and v is None:
            break
        if f is None or v is None:
            raise ValueError(f"Incomplete fibre {rank} in {folder}")
        if not np.isfinite(f).all() or np.any(f < 0):
            raise ValueError(f"Invalid fraction for fibre {rank} in {folder}")
        result.append((f, v))
    if not native and np.any(sum(f for f, _ in result) > 1.00001):
        raise ValueError(f"Fractions exceed unity in {folder}")
    return result


def compare(left, right):
    f, a = left
    g, b = right
    supported = (f >= THRESHOLD) & (g >= THRESHOLD)
    na, nb = np.linalg.norm(a, axis=1), np.linalg.norm(b, axis=1)
    valid = supported & np.isfinite(na) & np.isfinite(nb) & (na > 1e-8) & (nb > 1e-8)
    dot = np.einsum("ij,ij->i", a[valid] / na[valid, None], b[valid] / nb[valid, None])
    degrees = np.degrees(np.arccos(np.clip(np.abs(dot), 0, 1)))
    # Negative and over-range sentinel values have distinct colours on the angle map.
    angle = np.where(supported, 91., -1.)
    angle[valid] = degrees
    diff = np.abs(f - g)
    stats = (("Fraction MAE", f"{diff.mean():.4f}"),
             ("Median angle", f"{np.median(degrees):.2f}°" if degrees.size else "n/a"),
             ("Valid pairs", f"{degrees.size:,}"),
             ("Low fraction", f"{(~supported).sum():,}"),
             ("Invalid axes", f"{(supported & ~valid).sum():,}"))
    return (g, f, diff, angle), stats


def render(fnit, fsl, mask_path, out):
    image = nib.load(mask_path)
    data = np.asarray(image.dataobj)
    if data.ndim != 3 or not np.isfinite(data).all() or np.any(data < 0) or not np.any(data > 0):
        raise ValueError("Expected a nonempty 3D brain mask")
    mask = data > 0
    ref, fit = maps(fsl, image, mask, native=True), maps(fnit, image, mask)
    if len(ref) != len(fit):
        raise ValueError("Different numbers of fibres")

    orientation = nib.orientations.io_orientation(image.affine)
    dx, dy, dz = nib.as_closest_canonical(image).header.get_zooms()[:3]

    def ras(values):
        volume = np.full(mask.shape, np.nan)
        volume[mask] = values
        return nib.orientations.apply_orientation(volume, orientation)

    # The box and central axial plane depend only on the mask, never on fit quality.
    m = ras(1)
    coords = np.argwhere(np.isfinite(m))
    low, high = coords.min(0), coords.max(0)
    x, _, k = (low + high) // 2
    i, j, z = [slice(max(0, a - 4), b + 5) for a, b in zip(low, high)]
    nx, ny = m[i, j, k].shape
    width, gap = 2.32, .095
    height = width * ny * dy / (nx * dx)
    left, top = .30, 1.50
    side = left + 4 * (width + gap) + .12
    w, h = side + 2.60, top + len(ref) * (height + gap) + 1.08
    fig = plt.figure(figsize=(w, h), facecolor="white")

    def text(x, y, label, size=10, colour=INK, bold=False, align="left"):
        fig.text(x/w, 1-y/h, label, size=size, color=colour, ha=align, va="center",
                 weight="bold" if bold else "normal")

    def axes(x, y, a, b):
        return fig.add_axes([x/w, 1-(y+b)/h, a/w, b/h])

    def picture(x, y, a, b, array, aspect, cmap, norm):
        ax = axes(x, y, a, b)
        ax.set_axis_off()
        im = ax.imshow(array.T, cmap=cmap, norm=norm, interpolation="nearest",
                       origin="lower", aspect=aspect)
        return ax, im

    text(left, .375, "BEDPOSTX   /   Fibre fractions and directions", 20, bold=True)
    text(left, .815, f"Same-rank comparison     •     {mask.sum():,} brain voxels     •     "
         f"Axial slice k = {k} (RAS, k = 0–{m.shape[2]-1})", 11, MUTED)
    grey = plt.get_cmap("gray").with_extremes(bad=OUTSIDE)
    heat = plt.get_cmap("magma").with_extremes(bad=OUTSIDE)
    axes_cmap = plt.get_cmap("viridis").with_extremes(bad=OUTSIDE, under=LOW, over=INVALID)
    fraction = colors.PowerNorm(.5, 0, 1)
    scales = [(grey, fraction), (grey, fraction), (heat, colors.Normalize(0, .2)),
              (axes_cmap, colors.Normalize(0, 90))]
    locator, _ = picture(side, .10, 2.30, 1.02, ras(ref[0][0])[x, j, z], dz/dy, grey, fraction)
    locator.axhline(k-z.start, color="#27f2d6", lw=1.35)
    for col, title in enumerate(("FSL xfibres", "FNIT", "Absolute error", "Axis angle")):
        text(left + col*(width+gap) + width/2, top-.21, title, 11, bold=True, align="center")
    text(side, top-.21, "Whole-mask scores", 11, bold=True)

    for row, (candidate, reference) in enumerate(zip(fit, ref)):
        arrays, stats = compare(candidate, reference)
        y = top + row * (height + gap)
        bars = []
        for col, (array, scale) in enumerate(zip(arrays, scales)):
            pos = left + col * (width + gap)
            _, bar = picture(pos, y, width, height, ras(array)[i, j, k], dy/dx, *scale)
            bars.append(bar)
            if col == 0:
                text(pos+.09, y+.15, "L", 9, "white", True)
                text(pos+width-.09, y+.15, "R", 9, "white", True, "right")
        centre = y + height/2
        text(side, centre-.94, f"Fibre {row+1}", 14, TEAL, True)
        for n, (name, value) in enumerate(stats):
            line = centre - .50 + n*.33 + (.16 if n >= 2 else 0)
            text(side, line, name, colour=MUTED)
            text(w-.30, line, value, bold=True, align="right")

    y = h - .98
    for col, length, ticks, title in [
        (0, 2*width+gap, [0, .05, .1, .25, .5, .75, 1], "Mean fraction   •   square-root scale"),
        (2, width, [0, .05, .1, .15, .2], "|Δf|   •   capped at 0.20"),
        (3, width, [0, 15, 30, 45, 60, 75, 90], "Acute angle (degrees)"),
    ]:
        pos = left + col*(width+gap)
        cb = fig.colorbar(bars[col], cax=axes(pos+.09, y, length-.18, .105),
                          orientation="horizontal", ticks=ticks, format="%g")
        cb.outline.set_visible(False)
        cb.ax.tick_params(labelsize=8, colors=INK, length=2)
        text(pos + length/2, y+.49, title, 9.5, MUTED, align="center")
    for n, (colour, label) in enumerate(((OUTSIDE, "Outside mask"), (LOW, "Either f < 0.10"),
                                        (INVALID, "Invalid axis pair"))):
        text(side, y+.06+.24*n, "■", 11, colour)
        text(side+.21, y+.06+.24*n, label, 9, MUTED)
    text(left, h-.17, "Angles require both fractions ≥ 0.10 and two finite axes of norm > 10⁻⁸. "
         "Fraction errors include all brain voxels.", 9, MUTED)
    fig.savefig(out, dpi=175, format="png")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fnit", type=Path, required=True, help="FNIT output directory")
    parser.add_argument("--fsl", type=Path, required=True, help="Merged xfibres directory")
    parser.add_argument("--mask", type=Path, required=True, help="Shared input brain mask")
    parser.add_argument("--out", type=Path, required=True, help="PNG path or - for stdout")
    args = parser.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    render(args.fnit, args.fsl, args.mask, sys.stdout.buffer if str(args.out) == "-" else args.out)
