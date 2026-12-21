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
    if volume.ndim == 4:
        if volume.shape[0] != positions.shape[0]:
            raise ValueError("placement images and surface batches must match")
        return F.grid_sample(volume.float()[:, None], grid[:, None],
                             mode="bilinear", padding_mode="border", align_corners=True)[:, 0, 0]
    return F.grid_sample(volume.float()[None, None], grid[None],
                         mode="bilinear", padding_mode="border", align_corners=True)[0, 0]


def _refine(white, pial, volume, solver, *, pial_volumes):
    graph = solver.graph
    output, summary = [], {}
    distance = (pial-white).norm(dim=-1)
    cortex = ((distance - .7) / .6).clamp(0, 1)
    for xyz, name, image in ((white, "white", volume), (pial, "pial", pial_volumes)):
        direction = normals(xyz, graph)
        offsets = xyz.new_tensor([-.5, 0., .5])
        sample = _sample(image, xyz[:, :, None] + direction[:, :, None] * offsets[:, None])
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
    for xyz, name, image in zip(first, ("white", "pial"), (volume, pial_volumes)):
        axis = normals(xyz, graph)
        pos = xyz.new_tensor([-1., -.5, 0., .5, 1.])
        a, b, c, d, e = _sample(image, xyz[:, :, None] + axis[:, :, None]*pos[:, None]).unbind(-1)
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


def prepare_surfaces(root, image, solver, orig, white):
    """All coordinates here are tkReg RAS in millimeters; volumes are LIA."""
    root = Path(root)
    graph = solver.graph
    ctx = _Context(graph.faces, len(white[0]))
    report = {}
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
        residual = int(bad.sum()) if getattr(solver, "local_mesh_repair", False) else 0
        if residual:
            # A crossing can stagnate with a one-ring Jacobi update if
            # the surrounding patch remains pinched. Hold a small fixed
            # patch around the initial defects. Check the full surface,
            # including patch boundaries, and bound displacement in mm.
            baseline = x.clone()
            affected = bad.clone()
            for rings in (2, 4, 6):
                x = baseline.clone()
                repaired = affected.clone()
                for _ring in range(rings):
                    repaired |= graph.mean(repaired[None, :, None].float(), 7)[0, :, 0] > 0
                if int(repaired.sum()) > len(x) // 50:
                    raise ValueError(f"Non-local fold in {h}.orig")
                for step in range(20):
                    for _iteration in range(5):
                        x = solver._smooth(x, repaired)
                        # Keep each update inside the original displacement
                        # budget. Leave headroom for rounding in tkReg RAS.
                        offset = x - baseline
                        radius = offset.norm(dim=1, keepdim=True)
                        x = torch.where(radius > 1.45,
                                        baseline + offset * (1.45 / radius.clamp_min(1.e-6)), x)
                    bad = solver.intersections(x)
                    excursion = float((x-baseline).norm(dim=1).max())
                    if not torch.isfinite(x).all() or excursion > 1.5:
                        raise ValueError(f"Unsafe displacement in {h}.orig")
                    if not bad.any():
                        break
                if not bad.any():
                    break
        if bad.any():
            raise ValueError(f"Unresolved intersections in {h}.orig")
        _geometry(root, h+".orig", x, graph.faces, image.header)
        _geometry(root, h+".white.preaparc", white[i], graph.faces, image.header)
        for key, value in ctx.continuous(white[i]).items():
            fs.write_morph_data(root/"surf"/f"{h}.white.preaparc.{key}",
                                value.cpu().numpy(), fnum=len(graph.faces))
        report[h] = {"initial_intersection_vertices": initial_hits}
        if residual:
            report[h].update(residual_before_repair=residual,
                             local_vertices=int(repaired.sum()), max_shift_mm=excursion, neighborhood_rings=rings,
                             residual_after_repair=int(bad.sum()))
    return report


def _pial_profile_step(inner, value, outer, distance, graph):
    """Damped intensity update along an outward unit normal, in mm per vertex."""
    slope = (inner - outer).clamp_min(0)  # samples are 1 mm apart
    valid = (slope > 8) & (distance > 1.2) & (value > 8) & (value < 110)
    if not bool(valid.any(dim=1).all()):
        raise ValueError("no usable pial intensity profiles on a hemisphere")
    # Use each subject's own transition and typical slope for regularization.
    # Solve min (I - target - slope * step)^2 + (scale * step)^2.
    target, scale = (torch.stack([side[keep].median() for side, keep in zip(data, valid)])[:, None]
                     for data in (value, slope))
    delta = (value - target) * slope / (slope.square() + scale.square())
    # Average a bounded physical displacement, retaining the thin-ribbon gate.
    smoothed = graph.mean(delta.clamp(-.18, .18)[..., None], 7)
    return smoothed * ((distance - .75) / .6).clamp(0, 1)[..., None]


def _refit_pial(surfaces, volumes, solver):
    white, pial = surfaces
    axis = normals(pial, solver.graph)
    offsets = pial.new_tensor([-.5, 0., .5])
    profiles = _sample(volumes, pial[:, :, None] + axis[:, :, None] * offsets[:, None])
    step = _pial_profile_step(*profiles.unbind(-1), (pial-white).norm(dim=-1), solver.graph)
    return solver.finish(surfaces, (white, pial + step*axis), refinement=True)


def _local_target_step(inner, value, outer, distance, graph):
    """Estimate T1 transition residuals against nearby reliable profiles (mm)."""
    slope = (inner - outer).clamp_min(0)
    valid = (slope > 8) & (distance > 1.2) & (value > 8) & (value < 110)
    if not bool(valid.any(dim=1).all()):
        raise ValueError("no usable local T1 intensity profiles on a hemisphere")
    scale = torch.stack([side[keep].median() for side, keep in zip(slope, valid)])[:, None]

    def average(signal):
        return .5 * (signal + graph.mean(signal[..., None], 7)[..., 0])

    # Approximate the five marked-target averages of mris_place_surface
    # (d932c45) on ico7. Normalize by local support so missing profiles
    # contribute no artificial intensity, including on the medial wall.
    signal = torch.where(valid, value, 0.)
    support = valid.float()
    for _ in range(5):
        signal, support = average(signal), average(support)
    target = signal / support.clamp_min(1.e-6)
    delta = (value - target) * slope / (slope.square() + scale.square())
    bounded = torch.where(valid, delta.clamp(-.18, .18), 0.)
    gate = ((distance - .75) / .6).clamp(0, 1)
    return gate * average(bounded)


def _refit_local_targets(surfaces, volume, pial_volumes, solver):
    """Correct local profile differences before final geometry export."""
    white, pial = surfaces
    distance = (pial - white).norm(dim=-1)
    offsets = white.new_tensor([-.5, 0., .5])
    proposed = []
    for xyz, image in zip(surfaces, (volume, pial_volumes)):
        axis = normals(xyz, solver.graph)
        profiles = _sample(image, xyz[:, :, None] + axis[:, :, None] * offsets[:, None])
        step = _local_target_step(*profiles.unbind(-1), distance, solver.graph)
        proposed.append(xyz + step[..., None] * axis)
    return solver.finish(surfaces, tuple(proposed), refinement=True)


def refine_subject(root, image, solver, orig, white, pial, volume, *, pial_volumes, prepared=None):
    """Apply T1 refinement. A prepared subject has its own fresh defect map."""
    from .mesh_defect_repair_gpu import repair_embedded
    root = Path(root)
    report = prepare_surfaces(root, image, solver, orig, white) if prepared is None else prepared
    corrected, details, qc = _refine(white, pial, volume, solver, pial_volumes=pial_volumes)
    report["profiles"] = details
    if prepared is not None:
        def volume_data(key):
            img = nib.load(root / "mri" / (key + ".mgz"))
            if img.shape != image.shape or not np.allclose(img.affine, image.affine, atol=1e-4, rtol=0):
                raise ValueError("inconsistent defect grid")
            return torch.as_tensor(np.array(img.dataobj, dtype=np.int32, order="C"), device=white.device)
        corrected, repair, screen = repair_embedded(
            *corrected, solver, volume_data("surface.defects"), volume_data("filled"), volume=volume)
        report["embedded_repair"] = repair
        if screen is not None:
            report["before_repair"] = qc
            qc = screen
    report["before_pial_refit"] = qc
    corrected, qc = _refit_pial(corrected, pial_volumes, solver)
    report["before_local_refit"] = qc
    corrected, qc = _refit_local_targets(corrected, volume, pial_volumes, solver)
    for i, h in enumerate(("lh", "rh")):
        _geometry(root, h+".pial.T1", corrected[1][i], solver.graph.faces, image.header)
    return corrected, report, qc
