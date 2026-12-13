"""Intermediate neural surfaces and subvoxel T1 intensity refinement on CUDA."""
from pathlib import Path

import nibabel as nib
import nibabel.freesurfer.io as fs
import numpy as np
import torch
from torch.nn import functional as F

from .mesh_deform_gpu import normals
from .mesh_folding_gpu import _Context


def _geometry(root, filename, vertices, faces, header):
    info = dict(head=np.array([2, 0, 20], dtype=np.int32), valid="1", filename="orig.mgz",
                volume=np.array([256]*3), voxelsize=np.ones(3),
                xras=header["Mdc"][0], yras=header["Mdc"][1], zras=header["Mdc"][2],
                cras=header["Pxyz_c"])
    fs.write_geometry(root/"surf"/filename, vertices.cpu().numpy(), faces.cpu().numpy(),
                      create_stamp="FNIT CUDA T1 mesh", volume_info=info)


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
    # Re-evaluate the T1 column on the first corrected surface. A centered
    # second difference detects asymmetry around the white/grey transition.
    first, first_qc = solver.finish((white, pial), output, refinement=True)
    summary["first_screen"] = first_qc
    gate = ((first[1]-first[0]).norm(dim=-1) - .75).div(.6).clamp(0, 1)
    refined = []
    for xyz, name in zip(first, ("white", "pial")):
        axis = normals(xyz, graph)
        pos = xyz.new_tensor([-1., -.5, 0., .5, 1.])
        a, b, c, d, e = _sample(volume, xyz[:, :, None] + axis[:, :, None]*pos[:, None]).unbind(-1)
        def center(signal):
            return signal - torch.stack([side.median() for side in signal])[:, None]
        if name == "white":
            delta = .010 * center(2*c-a-e) - .006 * center(b-d)
            support = ((b-d-2)/10).clamp(0, 1)
        else:
            residual = center(c)
            delta = .012 * residual + .006 * (c - residual - 35) + .02
            support = ((b-d+3)/12).clamp(0, 1)
        step = (delta.clamp(-.22, .24) * gate * support)[..., None]
        for _ in range(3):
            step = torch.lerp(step, graph.mean(step, 7), .55)
        summary[name]["second_step_mm"] = step.mean(1).flatten().tolist()
        refined.append(xyz + step*axis)
    corrected, qc = solver.finish(first, refined, refinement=True)
    return corrected, summary, qc


def refine_subject(root, image, solver, orig, white, pial, volume):
    """All coordinates here are tkReg RAS in millimeters; volumes are LIA."""
    root = Path(root)
    graph = solver.graph
    ctx = _Context(graph.faces, len(white[0]))
    report = {}
    corrected, details, qc = _refine(white, pial, volume, solver)
    for i, h in enumerate(("lh", "rh")):
        x = orig[i]
        bad = solver.intersections(x)
        initial_hits = int(bad.sum())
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
        report[h] = {"initial_intersection_vertices": initial_hits}
    report["profiles"] = details
    return corrected, report, qc
