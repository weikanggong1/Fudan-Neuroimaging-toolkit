"""White-surface hypointensity relabeling on the 1 mm, 256³ LIA CUDA grid."""

from __future__ import annotations

import torch

from .mesh_wm_labels_gpu import closest, voxel_tkr
from .surface_thickness_gpu import _normals


def _check_presurf(presurf: torch.Tensor) -> None:
    if not presurf.is_cuda or presurf.dtype != torch.int32 or presurf.shape != (256, 256, 256):
        raise ValueError("expected a CUDA int32 presurf on the 256³ 1-mm LIA grid")


def _cortical_sheet(presurf: torch.Tensor, points: torch.Tensor) -> torch.Tensor:
    """Identify broad cortical folds enclosed by the fitted white surface.

    The geometric rule is sensitive to a mesh bridging the banks of a sulcus.
    Estimate local cortical support independently from the original segmentation.
    Use integer counts and moments for deterministic decisions on the 1 mm grid.
    """
    axis = torch.arange(-6, 7, device=points.device)
    offsets = torch.cartesian_prod(axis, axis, axis)
    offsets = offsets[offsets.square().sum(1) <= 36]
    inner = offsets.square().sum(1) <= 9
    rejected = []
    for batch in points.split(1024):
        ijk = batch[:, None, :] + offsets
        valid = ((ijk >= 0) & (ijk < 256)).all(2)
        labels = presurf[tuple(ijk.clamp_(0, 255).unbind(2))]
        cortex = valid & ((labels == 3) | (labels == 42))
        count = cortex.sum(1)
        near = (cortex & inner).sum(1)
        near_size = (valid & inner).sum(1)
        # Retain sparse islands. Reject a sheet occupying both scales, or a
        # broad patch whose centre of mass lies within 1.5 mm of the voxel.
        moment = (cortex[:, :, None] * offsets).sum(1)
        centred = 4 * moment.square().sum(1) < 9 * count.square()
        dense = (3 * near > near_size) & (3 * count > valid.sum(1))
        rejected.append((4 * near > near_size) & (centred | dense))
    return torch.cat(rejected)


@torch.no_grad()
def relabel_hypos(presurf: torch.Tensor, white: torch.Tensor, faces: torch.Tensor) -> torch.Tensor:
    """Return aseg.presurf.hypos for two white surfaces in tkReg RAS mm.

    The topology and vertex order must be shared by the left and right surfaces.
    All label changes are made on a new tensor.
    """
    _check_presurf(presurf)
    if (white.device != presurf.device or white.dtype != torch.float32 or white.ndim != 3
            or white.shape[0] != 2 or white.shape[2] != 3 or not white.shape[1]):
        raise ValueError("expected left/right white coordinates [2,V,3] in CUDA float32")
    if (faces.device != presurf.device or faces.dtype != torch.long or faces.ndim != 2
            or faces.shape[1] != 3 or not faces.shape[0]):
        raise ValueError("expected shared triangular faces [F,3] in CUDA int64")

    out = torch.where((presurf == 78) | (presurf == 79), 77, presurf)
    for hemi, cortex in enumerate((3, 42)):
        points = torch.nonzero(out == cortex)
        if not len(points):
            continue
        ras = voxel_tkr(points)
        vertices = white[hemi]
        # Find the closest vertex first, then test its normal. Constraining
        # the nearest search by orientation changes the result in sulci.
        _, nearest = closest(ras, vertices)
        if (nearest < 0).any():
            raise ValueError("white surface outside the supported tkReg search range")
        normals = _normals(vertices, faces)
        delta = ras.double() - vertices[nearest].double()
        inside = (delta.float() * normals[nearest]).sum(1) < 0
        mark = inside & (delta.square().sum(1) > 1.0)
        out[tuple(points[mark].T)] = 77

    # Each pass observes the previous labels, including left-before-right ties.
    offsets = out.new_tensor(((-1, 0, 0), (1, 0, 0), (0, -1, 0),
                              (0, 1, 0), (0, 0, -1), (0, 0, 1)), dtype=torch.long)
    for _ in range(2):
        points = torch.nonzero(out == 77)
        if not len(points):
            break
        # Clamping an out-of-grid neighbor to the center returns 77.
        ijk = (points[:, None, :] + offsets).clamp_(0, 255)
        neighbors = out[tuple(ijk.unbind(-1))]
        left = (neighbors == 3).any(1)
        right = (neighbors == 42).any(1)
        recovered = torch.where(right, 42, 77)
        out[tuple(points.T)] = torch.where(left, 3, recovered).int()
    # Screen newly proposed labels only. Preserve pre-existing 77/78/79.
    candidates = torch.nonzero((out == 77) & ((presurf == 3) | (presurf == 42)))
    if len(candidates):
        rejected = candidates[_cortical_sheet(presurf, candidates)]
        out[tuple(rejected.T)] = presurf[tuple(rejected.T)]
    return out


@torch.no_grad()
def correct_hypos(tissue: torch.Tensor, presurf: torch.Tensor, ribbon: torch.Tensor) -> torch.Tensor:
    """Apply the ribbon correction to hypointensities after tissue fusion.

    Pass the output of relabel_hypos as presurf, and the joint ribbon (0,
    2, 3, 41, 42). Call before assigning cortical and white matter parcels.
    """
    _check_presurf(presurf)
    if tissue.device != presurf.device or tissue.shape != presurf.shape or tissue.dtype != torch.int32:
        raise ValueError("expected CUDA int32 tissue on the presurf grid")
    if (ribbon.device != presurf.device or ribbon.shape != presurf.shape
            or ribbon.dtype not in (torch.uint8, torch.int16, torch.int32, torch.long)):
        raise ValueError("expected the integer joint ribbon on the presurf grid")
    hypo = ((presurf >= 77) & (presurf <= 79)) | ((presurf >= 87) & (presurf <= 89))
    replace = (ribbon == 0) | (ribbon == 3) | (ribbon == 42)
    return torch.where(hypo, torch.where(replace, ribbon.int(), presurf), tissue)
