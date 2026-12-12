"""Intermediate neural surfaces and subvoxel T1 intensity refinement on CUDA."""
from pathlib import Path

import nibabel as nib
import nibabel.freesurfer.io as fs
import numpy as np
import torch
from torch.nn import functional as F

from .defects_label_volume_torch import project_defects
from .mesh_deform_gpu import normals
from .mesh_folding_gpu import _Context


def _geometry(root, filename, vertices, faces, header):
    info = dict(head=np.array([2, 0, 20], dtype=np.int32), valid="1", filename="orig.mgz",
                volume=np.array([256]*3), voxelsize=np.ones(3),
                xras=header["Mdc"][0], yras=header["Mdc"][1], zras=header["Mdc"][2],
                cras=header["Pxyz_c"])
    fs.write_geometry(root/"surf"/filename, vertices.cpu().numpy(), faces.cpu().numpy(),
                      create_stamp="FNIT CUDA T1 mesh", volume_info=info)


def _component_labels(mask, graph):
    """Number connected patches of intersecting vertices before surface repair."""
    ids = torch.where(mask)[0]
    result = torch.zeros(len(mask), dtype=torch.long, device=mask.device)
    if not len(ids):
        return result
    adjacency, degree = graph.neighbors[7]
    neighbors = adjacency[ids].clone()
    neighbors[:, -1] = torch.where(degree[ids] == 6, neighbors[:, -1], ids)
    root = torch.full_like(result, len(mask))
    root[ids] = ids
    for _ in range(len(ids)):
        new = torch.minimum(root[ids], root[neighbors].amin(1))
        if torch.equal(root[ids], new):
            break
        root[ids] = new
    result[ids] = torch.unique(root[ids], sorted=True, return_inverse=True)[1] + 1
    return result


def _sample(volume, positions):
    x, y, z = positions.unbind(-1)
    # grid_sample indexes the last spatial axis first, on the LIA grid.
    grid = torch.stack((128+y, 128-z, 128-x), dim=-1) * (2/255) - 1
    return F.grid_sample(volume.float()[None, None], grid[None],
                         mode="bilinear", padding_mode="border", align_corners=True)[0, 0]


def _refine(white, pial, volume, solver):
    graph = solver.graph
    output, summary = [], {}
    distance = (pial-white).norm(dim=-1)
    cortex = ((distance - .7) / .6).clamp(0, 1)
    for xyz, name in ((white, "white"), (pial, "pial")):
        direction = normals(xyz, graph)
        offsets = xyz.new_tensor([-.5, 0., .5])
        sample = _sample(volume, xyz[:, :, None] + direction[:, :, None] * offsets[:, None])
        inner, value, outer = sample.unbind(-1)
        gradient = inner - outer
        # Require usable profiles on both sides before estimating the
        # full surface median separately per subject and hemisphere.
        ok = ((gradient > 8) & (distance > 1.2) & (value > 8) & (value < 110))
        if not bool(ok.any(dim=1).all()):
            raise ValueError("no usable T1 intensity profiles on a hemisphere")
        # median(dim=...) also computes a nondeterministic index on CUDA.
        # We need only the lower median of the intensities.
        anchor = torch.stack([side.median() for side in value])
        confidence = (gradient / 18).clamp(0, 1) * cortex
        if name == "white":
            delta = .12 + .014 * (value - anchor[:, None])
        else:
            # Fixed grey/CSF target on the WM-normalized T1 grid.
            delta = .011 * (value - 32.)
        move = (delta.clamp(-.18, .28) * confidence)[..., None]
        for _ in range(3):
            move = torch.lerp(move, graph.mean(move, 7), .55)
        output.append(xyz + direction*move)
        summary[name] = {"median_signal": anchor.tolist(), "mean_step_mm": move.mean(1).flatten().tolist()}
    corrected, qc = solver.finish((white, pial), output)
    return corrected, summary, qc


def refine_subject(root, image, solver, orig, white, pial, volume):
    """All coordinates here are tkReg RAS in millimeters; volumes are LIA."""
    root = Path(root)
    graph = solver.graph
    ctx = _Context(graph.faces, len(white[0]))
    defects = torch.zeros((256, 256, 256), device=white.device, dtype=torch.int32)
    world = white.new_tensor([[-1,0,0,128],[0,0,-1,128],[0,1,0,128],[0,0,0,1]])
    report = {}
    corrected, details, qc = _refine(white, pial, volume, solver)
    for i, h in enumerate(("lh", "rh")):
        x = orig[i]
        bad = solver.intersections(x)
        ids = _component_labels(bad, graph)
        defects = project_defects(x, graph.faces, ids, defects, world,
                                  offset=1000*(i+1), voxel_size_x=1., merge=bool(i))
        # The displacement network already has genus-zero connectivity.
        # Only the geometry of locally crossing triangles needs repair.
        for _ in range(24):
            if not bad.any():
                break
            x = solver._smooth(x, bad)
            bad = solver.intersections(x)
        if bad.any():
            raise ValueError(f"Unresolved intersections in {h}.orig")
        _geometry(root, h+".orig", x, graph.faces, image.header)
        _geometry(root, h+".white.preaparc", white[i], graph.faces, image.header)
        for key, value in ctx.continuous(white[i]).items():
            fs.write_morph_data(root/"surf"/f"{h}.white.preaparc.{key}",
                                value.cpu().numpy(), fnum=len(graph.faces))
        _geometry(root, h+".pial.T1", corrected[1][i], graph.faces, image.header)
        report[h] = dict(initial_defect_vertices=int((ids > 0).sum()), patches=int(ids.max()))
    nib.save(nib.MGHImage(defects.cpu().numpy(), image.affine), root/"mri/surface.defects.mgz")
    report.update(profiles=details, defect_voxels=int((defects > 0).sum()),
                  defect_type="geometric intersections of initial neural mesh; not volumetric handles")
    return corrected, report, qc
