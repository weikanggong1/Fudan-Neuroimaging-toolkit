"""Rebuild the two CBIG neighbor selections from public mesh geometry.

Run export_mesh_indices.m with the original CBIG and FreeSurfer dependencies.
Pass the resulting directory and the verified FNIT space asset directory below.
No image, atlas label or subject data is used.
"""

import argparse
from pathlib import Path

import numpy as np
from scipy.io import loadmat

from fnit._space_conversion_mesh import hcp_nearest_candidates


def rebuild(assets: Path, originals: Path, output: Path) -> None:
    packed = {}
    for density, mesh in (("10k", "fsaverage5"), ("41k", "fsaverage6")):
        hemispheres = []
        for side, hemisphere in (("lh", "L"), ("rh", "R")):
            native = loadmat(originals / f"{mesh}_{side}.mat")["ids"].ravel() - 1
            candidates = hcp_nearest_candidates(assets, density, hemisphere)
            use_second = candidates[:, 1] == native
            crossing = np.where(use_second, candidates[:, 1], candidates[:, 0])
            np.testing.assert_array_equal(crossing, native)
            hemispheres.append(np.packbits(use_second))
        np.testing.assert_array_equal(*hemispheres)
        packed[density] = hemispheres[0]
    np.savez_compressed(output, **packed)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("assets", type=Path)
    parser.add_argument("originals", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    rebuild(args.assets, args.originals, args.output)
