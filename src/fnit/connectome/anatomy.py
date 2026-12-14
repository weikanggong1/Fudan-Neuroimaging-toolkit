"""FreeSurfer parcellation to MRtrix 5TT and GM/WM interface on a torch device.

The numeric LUT follows MRtrix3 3.0.3 ``5ttgen freesurfer -nocrop
-sgm_amyg_hipp`` without its older ``-first`` extension. This module uses a
precomputed FreeSurfer 8.2 name-to-ID match; it does not produce aparc+aseg.
"""

from functools import lru_cache
from importlib.resources import files

import torch


@lru_cache(maxsize=1)
def _tissue_lut():
    # A CPU tuple is safe to reuse across devices and inference contexts.
    entries = {}
    for line in files(__package__).joinpath("FreeSurfer2ACT_sgm_amyg_hipp_ids.tsv").read_text().splitlines():
        if line and not line.startswith("#"):
            label, tissue = map(int, line.split())
            entries[label] = tissue
    return tuple(entries.get(i, 0) for i in range(max(entries) + 1)) + (0,)


def freesurfer_five_tissue(segmentation: torch.Tensor) -> torch.Tensor:
    """Return float32 [X,Y,Z,5] in cortical GM, subcortical GM, WM, CSF, path order."""
    if segmentation.ndim != 3:
        raise ValueError("segmentation must be a 3D FreeSurfer label image")
    if not bool(torch.isfinite(segmentation).all()) or not bool(
        torch.equal(segmentation, segmentation.round())
    ) or bool((segmentation < 0).any()):
        raise ValueError("segmentation must contain finite non-negative integer labels")
    # Clamp to a dedicated background row before casting large floating labels.
    lookup = _tissue_lut()
    mapping = torch.tensor(lookup, device=segmentation.device, dtype=torch.int8)
    bound = len(lookup) - 1
    if segmentation.is_floating_point():
        indices = segmentation.clamp_max(bound).long()
    else:
        indices = segmentation.long().clamp_max(bound)
    tissue = mapping[indices]
    channels = torch.arange(1, 6, device=segmentation.device, dtype=tissue.dtype)
    return (tissue[..., None] == channels).to(torch.float32)


def gmwmi_from_five_tissue(five_tissue: torch.Tensor) -> torch.Tensor:
    """Port the MRtrix 5tt2gmwmi central-difference tissue-gradient rule."""
    if five_tissue.ndim != 4 or five_tissue.shape[-1] != 5:
        raise ValueError("five_tissue must have shape [X,Y,Z,5]")
    gm = five_tissue[..., 0] + five_tissue[..., 1]
    wm = five_tissue[..., 2]
    gradient_squared = torch.zeros_like(gm)
    # A view of each stencil avoids twelve full-volume roll copies. Use the
    # same central difference and the original one-sided boundary arithmetic.
    for axis, size in enumerate(gm.shape):
        if size == 0:
            continue
        def accumulate(dst, left, right, boundary):
            diff = torch.minimum((gm[right] - gm[left]).abs(),
                                 (wm[right] - wm[left]).abs()) * 0.5
            if boundary:
                diff = diff * 2
            gradient_squared[dst].add_(diff.square())

        def at(key):
            return (slice(None),) * axis + (key,)

        if size > 2:
            accumulate(at(slice(1, -1)), at(slice(None, -2)), at(slice(2, None)), False)
        accumulate(at(0), at(0), at(min(1, size - 1)), True)
        if size > 1:
            accumulate(at(-1), at(-2), at(-1), True)
    return gradient_squared.sqrt()


def resample_labels_nearest(
    labels: torch.Tensor,
    source_affine: torch.Tensor,
    target_shape: tuple[int, int, int],
    target_affine: torch.Tensor,
    target_to_source_world: torch.Tensor,
) -> torch.Tensor:
    """Sample an integer atlas on a target grid using a target-to-source RAS transform."""
    if labels.ndim != 3 or any(size < 1 for size in target_shape):
        raise ValueError("labels and target_shape must be three-dimensional")
    device = labels.device
    source_affine = torch.as_tensor(source_affine, dtype=torch.float64, device=device)
    target_affine = torch.as_tensor(target_affine, dtype=torch.float64, device=device)
    target_to_source_world = torch.as_tensor(
        target_to_source_world, dtype=torch.float64, device=device
    )
    if any(matrix.shape != (4, 4) for matrix in
           (source_affine, target_affine, target_to_source_world)):
        raise ValueError("affines and transform must be 4x4")
    axes = [torch.arange(size, device=device, dtype=torch.float64)
            for size in target_shape]
    voxel = torch.stack(torch.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 3)
    target_world = voxel @ target_affine[:3, :3].T + target_affine[:3, 3]
    source_world = target_world @ target_to_source_world[:3, :3].T + target_to_source_world[:3, 3]
    inverse = torch.linalg.inv(source_affine)
    source_voxel = source_world @ inverse[:3, :3].T + inverse[:3, 3]
    nearest = source_voxel.round().long()
    inside = torch.ones(len(nearest), dtype=torch.bool, device=device)
    for axis, size in enumerate(labels.shape):
        inside &= (nearest[:, axis] >= 0) & (nearest[:, axis] < size)
    safe = torch.stack([nearest[:, axis].clamp(0, size - 1)
                        for axis, size in enumerate(labels.shape)], -1)
    sampled = labels[safe[:, 0], safe[:, 1], safe[:, 2]]
    return torch.where(inside, sampled, 0).reshape(target_shape)


def combine_cortical_subcortical(
    cortical: torch.Tensor, subcortical: torch.Tensor, cortical_max_label: int
) -> torch.Tensor:
    """Match UKB-connectomics precedence and subcortical label shift."""
    if cortical.shape != subcortical.shape or cortical.ndim != 3:
        raise ValueError("cortical and subcortical atlas grids must match")
    if cortical_max_label < int(cortical.max()):
        raise ValueError("cortical_max_label must cover every cortical label")
    return torch.where(cortical > 0, cortical,
                       torch.where(subcortical > 0,
                                   subcortical + cortical_max_label, 0))
