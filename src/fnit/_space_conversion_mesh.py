"""CBIG nearest-neighbor transfer from fsaverage5/6 to the native fsaverage mesh."""

from pathlib import Path

import nibabel as nib
import numpy as np
from scipy.spatial import cKDTree


def hcp_nearest_candidates(assets: Path, density: str, hemisphere: str) -> np.ndarray:
    """Sort nearest HCP vertices by distance, breaking exact ties by vertex ID."""
    atlas = assets / "hcp_2017" / "resample_fsaverage"
    prefix = {"10k": "fsaverage5", "41k": "fsaverage6"}[density]
    def coordinates(mesh: str, size: str) -> np.ndarray:
        name = f"{mesh}_std_sphere.{hemisphere}.{size}_fsavg_{hemisphere}.surf.gii"
        return nib.load(atlas / name).agg_data("pointset").astype(np.float64)
    source = coordinates(prefix, density)
    target = coordinates("fsaverage", "164k")
    distances, indices = cKDTree(source).query(target, k=4)
    order = np.lexsort((indices, distances), axis=1)
    return np.take_along_axis(indices, order[:, :2], axis=1)


def cbig_fsaverage_vertices(assets: Path, density: str, hemisphere: str) -> np.ndarray:
    """Return native fsaverage's nearest vertex in the original CBIG geometry."""
    candidates = hcp_nearest_candidates(assets, density, hemisphere)
    # The HCP high-density sphere has been normalized per vertex. The bit selects
    # which HCP neighbor CBIG selects on its original, area-normalized sphere.
    with np.load(Path(__file__).with_name("_space_cbig_neighbors.npz"), allow_pickle=False) as archive:
        rank = np.unpackbits(archive[density], count=len(candidates))
    return candidates[np.arange(len(candidates)), rank]
