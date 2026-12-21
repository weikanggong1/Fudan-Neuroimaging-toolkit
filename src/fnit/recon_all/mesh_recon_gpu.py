"""Single-T1 CUDA reconstruction with 261 checked outputs."""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import nibabel as nib
import numpy as np
import torch

from .input_chain import run_input_chain
from .mesh_assets import verify_assets
from .mesh_deform_gpu import Ico, deform, ras
from .mesh_metrics_gpu import measure_surfaces, metrics
from .mesh_volume_gpu import predict_volume


def _annotation(white, pial, seg, graph, hemi):
    # Sample the subject's own ribbon. A fixed outward normal often crosses
    # the medial wall and can assign a parcel on the opposing sulcal bank.
    fractions = white.new_tensor([.15, .30, .45, .60, .75, .90])
    locations = torch.lerp(white[:, None], pial[:, None], fractions[:, None])
    ids = seg[tuple(locations.round().long().clamp_(0, 255).unbind(-1))].long()
    ids -= 1000 if hemi == "lh" else 2000
    valid = (ids > 0) & (ids < 36) & (ids != 4)
    counts = white.new_zeros(len(white), 36)
    counts.scatter_add_(1, ids.clamp(0, 35), valid.float())
    # Near the medial wall the two surfaces can be nearly coincident.
    distance = (pial-white).norm(dim=1)
    support = (distance > 0.8) & (valid.sum(1) >= 2)
    labels = torch.where(support, counts.argmax(1), 0)
    adj, degree = graph.neighbors[7]
    for _ in range(8):
        nearby = labels[adj]
        nearby[:, -1] *= degree == 6
        votes = torch.zeros_like(counts).scatter_add_(1, nearby, (nearby != 0).float())
        strong = (votes.sum(1) >= 3) & (distance > .65)
        labels = torch.where(strong, (votes + 0.5 * counts).argmax(1), labels)
    return labels


def _write_geometry(root, hemi, graph, white, pial, header):
    info = dict(head=np.array([2, 0, 20], dtype=np.int32), valid="1", filename="orig.mgz",
                volume=np.array([256]*3), voxelsize=np.ones(3),
                xras=header["Mdc"][0], yras=header["Mdc"][1], zras=header["Mdc"][2],
                cras=header["Pxyz_c"])
    faces = graph.faces.cpu().numpy()
    for name, tensor in [("white", white), ("pial", pial)]:
        nib.freesurfer.write_geometry(str(root / "surf" / f"{hemi}.{name}"),
                                      tensor.cpu().numpy(), faces,
                                      create_stamp="FNIT CUDA research mesh", volume_info=info)


def _write_annotation(root, hemi, graph, white, labels):
    prefix = root / "label" / hemi
    nib.freesurfer.write_annot(str(prefix) + ".aparc.annot", labels.cpu().numpy(),
                              graph.colors, graph.names)
    cortex = torch.where(labels > 0)[0]
    rows = torch.cat([cortex[:, None], white[cortex], white.new_zeros(len(cortex), 1)], 1)
    np.savetxt(str(prefix) + ".cortex.label", rows.cpu().numpy(), fmt="%d %.6f %.6f %.6f %.6f",
               header=f"#!ascii label, from FNIT CUDA cortex, vox2ras=TkReg\n{len(rows)}", comments="")


@torch.inference_mode()
def run_mesh_recon(t1, subject_dir, assets_dir, *, weights_dir, device="cuda:0",
                   pial_refinement=None, local_mesh_repair=False):
    """Generate the 261-path profile in an empty directory.

    Set local_mesh_repair to retry residual mesh intersections. A supplied
    pial_refinement callback runs after T1 refinement, before morphometry.
    Omitting both options preserves the standard reconstruction.
    """
    if not isinstance(local_mesh_repair, bool):
        raise TypeError("local_mesh_repair must be a bool")
    if pial_refinement is not None and not callable(pial_refinement):
        raise TypeError("pial_refinement must be callable")
    target = torch.device(device)
    if target.type != "cuda" or target.index is None or not torch.cuda.is_available():
        raise ValueError("A CUDA device with explicit ordinal is required")
    begin = time.perf_counter()
    root, assets = Path(subject_dir), Path(assets_dir)
    if root.exists() and (not root.is_dir() or any(root.iterdir())):
        raise ValueError("Refusing to reuse a nonempty output directory")
    from safetensors.torch import load_file
    from .mesh_collisions_gpu import Solver
    from .mesh_synthseg_gpu import synthseg
    from .mesh_folding_gpu import folding
    from .mesh_ribbon_gpu import ribbon
    from .mesh_fusion_gpu import finish_labels
    from .mesh_wm_labels_gpu import label_wm
    from fnit.weights import WEIGHT_FILES, verify_file
    report = dict(profile="experimental-mesh-extended", complete_recon_all=False,
                  input_sha256=hashlib.sha256(Path(t1).read_bytes()).hexdigest(),
                  verified_assets=verify_assets(assets), torch=str(torch.__version__),
                  precision="FP32/TF32, FP64 centroid fit", seconds={}, metrics={})
    weights = Path(weights_dir)
    from .mesh_extended_gpu import extended_assets, run_auxiliary
    from .mesh_anatomy_gpu import _run_anatomy
    from .mesh_wm_gpu import run_wm
    from .mesh_placement_gpu import _prepare_placement_images, _pial_volumes
    from .mesh_refinement_gpu import prepare_surfaces, refine_subject
    from .mesh_hypos_gpu import relabel_hypos
    from .mesh_sphere_gpu import register_spheres
    from .mesh_dk_gpu import classify_subject
    from .mesh_atlas_gpu import run_atlases
    from .mesh_stats_gpu import run_stats
    from .mesh_more_metrics_gpu import run_more_metrics
    from .mesh_transforms_gpu import run_transforms
    from .mesh_topology_gpu import run_topology
    from .mesh_labels_gpu import run_labels, write_ctabs
    from .mesh_outputs import extended_paths, validate_outputs, write_run_log
    report["limitations"] = [
        "Approximate GCA registration, control selection and bias smoothing",
        "Volume-derived Euler counts and approximate defect masks",
        "Approximate spherical fit and atlas probabilities",
        "Intersection screen is per hemisphere only",
    ]
    report["verified_assets"].update(extended_assets(weights))
    for filename in ("synthseg_2.0.h5", "synthseg_segmentation_labels_2.0.npy",
                     "synthseg_segmentation_names_2.0.npy", "synthseg_topological_classes_2.0.npy"):
        _, size, sha = WEIGHT_FILES[filename]
        if not verify_file(weights / filename, size, sha):
            raise ValueError(f"Missing or incorrect FNIT SynthSeg asset: {filename}")
        report["verified_assets"][filename] = sha
    previous = torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32
    ordered = torch.are_deterministic_algorithms_enabled()
    warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    with torch.cuda.device(target), torch.autocast("cuda", enabled=False):
        try:
            torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True
            torch.cuda.reset_peak_memory_stats(target)
            report["gpu"] = torch.cuda.get_device_name(target)
            last = begin

            def stage(name):
                nonlocal last
                torch.cuda.synchronize(target)
                current = time.perf_counter()
                report["seconds"][name] = current - last
                last = current

            stage("preflight")
            run_input_chain(t1, root, device=device)
            for folder in ("stats", "label", "surf"):
                (root / folder).mkdir()
            image = nib.load(root / "mri/orig.mgz")
            t = torch.as_tensor(np.asarray(image.dataobj), device=target)
            stage("import_conform")
            tissue, report["synthseg"] = synthseg(t, weights, root)
            stage("synthseg")
            torch.cuda.empty_cache()
            nib.save(nib.MGHImage(tissue.cpu().numpy(), image.affine), root/"mri/aseg.auto_noCCseg.mgz")
            report["anatomy"], presurf = _run_anatomy(
                root, weights, device, use_gca=True, create_presurf=True)
            report["callosum"] = report["anatomy"].pop("callosum")
            stage("anatomy")
            report["seconds"]["callosum"] = report["anatomy"]["seconds"].pop("callosum")
            report["seconds"]["anatomy"] -= report["seconds"]["callosum"]
            report["auxiliary"] = run_auxiliary(root, weights, target)
            stage("auxiliary")
            torch.cuda.empty_cache()
            segmentation = predict_volume(t, load_file(str(assets / "transunet3d.safetensors"),
                                                       device=str(target)))
            # Keep the volume network's raw IDs for template placement and DK votes.
            stage("aparc_aseg")
            graph = Ico(assets, target)
            state = load_file(str(assets / "meshnet.safetensors"), device=str(target))
            if not all(weight.dtype == torch.float32 for weight in state.values()):
                raise ValueError("Expected FP32 mesh parameters")
            labels = ras(segmentation)
            solver = Solver(graph, local_mesh_repair=local_mesh_repair)
            white, pial, qc = deform(ras(t), labels, assets, graph, state, solver)
            if not (torch.isfinite(white).all() and torch.isfinite(pial).all()):
                raise ValueError("Nonfinite mesh coordinates")
            stage("deformation_and_intersections")
            offset = t.new_tensor([-127, -128, -127], dtype=torch.float32)
            preaparc = white + offset
            report["preaparc_screen"] = qc
            report["preliminary_ribbon"], _ = ribbon(
                preaparc, pial+offset, graph.faces, presurf, root, return_tensor=True)
            report["white_matter"] = run_wm(root, target)
            report["placement"], volume, bright, clipped = _prepare_placement_images(root, target)
            stage("white_matter")
            report["transforms"] = run_transforms(
                root, target, weights_dir=weights, callosum=report["callosum"],
                white_matter=report["white_matter"], gca_report=report["anatomy"]["gca_fit"])
            stage("transforms")
            # Index accumulation in normals and sphere gradients can
            # otherwise move atlas boundaries even for identical T1w.
            torch.use_deterministic_algorithms(True)
            report["ordered_surface_reductions"] = True
            orig = solver.initial[0] + solver.crop_origin + offset
            prepared = prepare_surfaces(root, image, solver, orig, preaparc)
            stage("initial_surfaces")
            torch.use_deterministic_algorithms(ordered, warn_only=warn_only)
            report["topology"] = run_topology(root, target, defer_sphere_alias=True)
            stage("topology")
            torch.use_deterministic_algorithms(True)
            pial_volumes = _pial_volumes(root, clipped, bright)
            del clipped, bright
            surfaces, report["refinement"], qc = refine_subject(
                root, image, solver, orig, preaparc, pial+offset, volume,
                pial_volumes=pial_volumes, prepared=prepared)
            if pial_refinement is not None:
                stage("surface_refinement")
                white0, pial0 = surfaces
                cortex = torch.stack([
                    _annotation(white0[i]-offset, pial0[i]-offset, labels, graph, hemi) > 0
                    for i, hemi in enumerate(("lh", "rh"))])
                report["intersection_screen_T1"] = qc
                pial1, details, qc = pial_refinement(root, image, solver, surfaces, cortex)
                surfaces = white0, pial1
                report["flair_pial"] = details
                report["limitations"].append(
                    "FLAIR-assisted pial fit uses registered contrast and local tissue profiles")
            white, pial = (surface - offset for surface in surfaces)
            del pial_volumes
            stage("surface_refinement" if pial_refinement is None else "flair_pial")
            # Keep the exact screened surface RAS coordinates for all exports.
            white_tkr, pial_tkr = surfaces
            report["intersection_screen"] = qc
            report["screen_pass"] = all(not any(qc[h + ".between"]["final"]) for h in ("lh", "rh"))
            report["folding"] = {}
            annotations, measured = [], []
            for i, hemi in enumerate(("lh", "rh")):
                annotations.append(_annotation(white[i], pial[i], labels, graph, hemi))
                w, p = white_tkr[i], pial_tkr[i]
                _write_geometry(root, hemi, graph, w, p, image.header)
                stage(hemi + "_annotation_and_surfaces")
                measured.append(measure_surfaces(
                    w, p, graph.faces, white_volume=volume if pial_refinement is None else None))
                stage(hemi + "_morphometry")
                report["folding"][hemi] = folding(preaparc[i], graph.faces, root, hemi)
                report["folding"][hemi]["smoothwm"] = "three passes on white.preaparc"
                stage(hemi + "_folding")
            del volume
            report["registration"] = register_spheres(
                root, assets, weights, target, initial_labels=annotations,
                curvatures=[m["curv"] for m in measured])
            for hemi in ("lh", "rh"):
                alias = root / "surf" / f"{hemi}.fsaverage.sphere.reg"
                alias.symlink_to(f"{hemi}.sphere.reg")
                report["topology"]["outputs"].append(str(alias.relative_to(root)))
            stage("registration")
            annotations, report["dk"] = classify_subject(
                root, weights, annotations, measured, graph.names)
            stage("dk_parcellation")
            for i, hemi in enumerate(("lh", "rh")):
                w, p = white_tkr[i], pial_tkr[i]
                _write_annotation(root, hemi, graph, w, annotations[i])
                report["metrics"][hemi] = metrics(
                    w, p, graph.faces, annotations[i], graph.names, root, hemi, measured=measured[i])
            del measured
            stage("dk_export")
            report["ribbon"], tissue = ribbon(white_tkr, pial_tkr, graph.faces, presurf,
                                               root, return_tensor=True)
            presurf = relabel_hypos(presurf, white_tkr, graph.faces)
            nib.save(nib.MGHImage(presurf.cpu().numpy(), image.affine), root/"mri/aseg.presurf.hypos.mgz")
            report["fusion"], combined = finish_labels(
                root, image, presurf, tissue, white_tkr, pial_tkr, graph.faces, annotations,
                with_hypos=True)
            stage("ribbon_aseg")
            wmparc = label_wm(combined, white_tkr, graph.faces, annotations)
            nib.save(nib.MGHImage(wmparc.cpu().numpy(), image.affine), root / "mri/wmparc.mgz")
            stage("wmparc")
            torch.use_deterministic_algorithms(ordered, warn_only=warn_only)
            report["labels"] = run_labels(root, weights, target)
            stage("label_projection")
            torch.use_deterministic_algorithms(True)
            report["atlases"] = run_atlases(root, weights, target)
            report["labels"]["ctabs"] = write_ctabs(root)
            stage("atlases")
            torch.use_deterministic_algorithms(ordered, warn_only=warn_only)
            report["morphometry_extra"] = run_more_metrics(root, target)
            stage("morphometry_extra")
            report["stats"] = run_stats(root, target, weights_dir=weights)
            stage("volume_statistics")
            report["peak_allocated_bytes"] = torch.cuda.max_memory_allocated(target)
            report["peak_reserved_bytes"] = torch.cuda.max_memory_reserved(target)
        finally:
            torch.use_deterministic_algorithms(ordered, warn_only=warn_only)
            torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = previous
    expected = extended_paths()
    report["generated"] = [s for s in expected if (root / s).is_file() and (root / s).stat().st_size]
    report["missing"] = [s for s in expected if s not in report["generated"]]
    report["all_paths_present"] = not report["missing"]
    if report["missing"]:
        raise RuntimeError(f"Missing extended outputs: {report['missing']}")
    validate_outputs(root, report)
    write_run_log(root, report)
    report["total_seconds"] = time.perf_counter() - begin
    (root / "mesh_report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    return report
