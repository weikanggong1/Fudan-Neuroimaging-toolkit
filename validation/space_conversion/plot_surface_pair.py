"""Render the Schaefer fsLR32k -> fsaverage5 comparison on FreeSurfer inflated surfaces."""

import argparse
from pathlib import Path
import subprocess
import tempfile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection
import nibabel as nib
import numpy as np

from benchmark_surface_pairs import HEMIS, atlas_files, resample
from fnit import FNIT_convert_space


def plot_labels(axis, hemisphere, surface, labels):
    points, faces = nib.freesurfer.read_geometry(surface)
    vertex_ids = labels.darrays[0].data
    # Pick the common label at each triangle where possible. When all three
    # differ, use the first vertex only for this static visualization.
    a, b, c = vertex_ids[faces].T
    face_id = np.where(b == c, b, a)
    palette = {key.key: key.rgba[:3] for key in labels.labeltable.labels}
    palette[0] = (.64, .65, .67)
    colors = np.asarray([palette[int(index)] for index in face_id])
    triangles = points[faces]
    normal = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-12)
    side = -1 if hemisphere == "L" else 1
    light = np.clip(normal @ np.array([side * .82, .18, .54]), 0, 1)
    colors *= (.62 + .38 * light[:, None])
    # Orthographic lateral views; paint distant triangles first.
    order = np.argsort(side * triangles.mean(axis=1)[:, 0])
    projected = points[:, [1, 2]].copy()
    projected[:, 0] *= side
    axis.add_collection(PolyCollection(projected[faces[order]], facecolors=colors[order],
                                       edgecolors="none", antialiased=False))
    axis.autoscale_view()
    axis.set_aspect("equal")
    axis.axis("off")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", required=True, type=Path)
    parser.add_argument("--freesurfer-subjects", required=True, type=Path)
    parser.add_argument("--schaefer-dlabel", required=True, type=Path)
    parser.add_argument("--wb", default="wb_command")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as folder:
        scratch = Path(folder)
        sources = [scratch / f"{hemi}.fsLR.label.gii" for hemi in HEMIS]
        subprocess.run([args.wb, "-cifti-separate", args.schaefer_dlabel, "COLUMN", "-label",
                        "CORTEX_LEFT", sources[0], "-label", "CORTEX_RIGHT", sources[1]], check=True)
        fnit = FNIT_convert_space(source=tuple(sources), source_space="fsLR", source_density="32k",
                                 target_space="fsaverage5", output_dir=scratch,
                                 assets_dir=args.assets, label=True, device="cpu", wb_command=args.wb)
        fig, axes = plt.subplots(2, 2, figsize=(7.6, 5.4))
        fig.subplots_adjust(top=.84, bottom=.09, left=.16, right=.98, wspace=.03, hspace=.03)
        fig.suptitle("Schaefer 100 parcels  |  fsLR 32k → fsaverage5", fontsize=15,
                     y=.98, fontweight="bold")
        for index, hemi in enumerate(HEMIS):
            src = atlas_files(args.assets, "fsLR", "32k", hemi)
            dst = atlas_files(args.assets, "fsaverage", "10k", hemi)
            reference = scratch / f"{hemi}.original.label.gii"
            resample(args.wb, True, sources[index], reference, src[0], dst[0], src[1], dst[1])
            computed, original = nib.load(fnit[index]), nib.load(reference)
            if not np.array_equal(computed.darrays[0].data, original.darrays[0].data):
                raise ValueError(f"Label difference in hemisphere {hemi}")
            side = ("lh", "rh")[index]
            surface = args.freesurfer_subjects / "fsaverage5" / "surf" / f"{side}.inflated"
            plot_labels(axes[0, index], hemi, surface, computed)
            plot_labels(axes[1, index], hemi, surface, original)
            axes[0, index].set_title(("Left hemisphere", "Right hemisphere")[index], fontsize=11)
        fig.text(.085, .66, "FNIT", ha="center", va="center", fontsize=11)
        fig.text(.085, .28, "Workbench", ha="center", va="center", fontsize=11)
        fig.text(.55, .033, "Mismatched labels: 0 / 10,242 vertices in each hemisphere",
                 ha="center", va="center", fontsize=10)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(args.output, dpi=180, facecolor="white")
        plt.close(fig)


if __name__ == "__main__":
    main()
