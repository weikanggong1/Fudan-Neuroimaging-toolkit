"""Plot the public fsaverage5 mean vertex area projected onto the 2-mm MNI grid."""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np


def render(result_dir, output):
    paths = [result_dir / 'reference/reference.nii.gz',
             result_dir / 'baseline/space-MNI152_cortex.nii.gz',
             result_dir / 'candidate/space-MNI152_cortex.nii.gz']
    original, baseline, candidate = [nib.as_closest_canonical(nib.load(p)) for p in paths]
    a, b, c = [img.get_fdata(dtype=np.float32) for img in (original, baseline, candidate)]
    if not np.array_equal(original.affine, candidate.affine) or not np.array_equal(original.affine, baseline.affine):
        raise ValueError('Comparison images do not share a grid')
    upper = np.percentile(a[a > 0], 99)
    scale = np.abs(b - a)
    upper_diff = np.percentile(scale[scale > 0], 99)
    # World coordinates intersect the middle of the cerebral cortex in each plane.
    centre = np.rint(nib.affines.apply_affine(np.linalg.inv(original.affine), [-28, -28, 30])).astype(int)
    titles = ('Sagittal', 'Coronal', 'Axial')
    fig, axes = plt.subplots(3, 3, figsize=(9.2, 7.6), layout='constrained')
    for row, (label, data, vmax) in enumerate([
        ('CBIG reference', a, upper),
        ('Published FNIT\nabsolute error', scale, upper_diff),
        ('Updated FNIT\nabsolute error', np.abs(c - a), upper_diff),
    ]):
        for col, name in enumerate(titles):
            ax = axes[row, col]
            section = np.take(data, centre[col], axis=col).T
            plot = ax.imshow(section, origin='lower', interpolation='nearest',
                             cmap='viridis' if row == 0 else 'inferno', vmin=0, vmax=vmax)
            # Outline the full projected cortex so a zero difference still has anatomical context.
            mask = np.take(a > 0, centre[col], axis=col).T
            if row:
                ax.contour(mask, [0.5], linewidths=0.35, colors='white', alpha=0.55)
            if row == 0:
                ax.set_title(f'{name}  {("x","y","z")[col]} = {(-28,-28,30)[col]} mm', fontsize=10)
            if col == 0:
                ax.set_ylabel(label, fontsize=10, weight='bold')
            ax.set_xticks([])
            ax.set_yticks([])
        fig.colorbar(plot, ax=list(axes[row]), shrink=0.78, label='mm²')
    fig.suptitle('fsaverage5 mean vertex area projected to MNI152', fontsize=15, weight='bold')
    fig.savefig(output, dpi=160, facecolor='white')
    plt.close(fig)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('results', type=Path, help='Root comparison output directory')
    parser.add_argument('output', type=Path, help='Output PNG or SVG')
    args = parser.parse_args()
    render(args.results / 'fsaverage10k_mni2mm', args.output)
