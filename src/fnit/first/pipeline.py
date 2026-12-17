"""Pure FNIT FIRST on a bias-corrected, brain-extracted T1w on a 1 mm grid."""
from __future__ import annotations
import csv
import json
import math
from pathlib import Path
from time import perf_counter

import nibabel as nb
import numpy as np
import torch

from .registration import configure, registration, digest
from .model import Shape, LABELS, DEVICE, local_mode, model_spec
from fnit.fast import TorchFAST
from fnit.flirt.core import _robust_limits


def _mask_fast(brain, region, inside, surface, spacing):
    # FIRST uses the hard FAST segmentation of the mesh bounding box, padded
    # two voxels on each side. Input is already radiological, x increases left.
    x = brain[region]
    affine = np.diag([-spacing[0],spacing[1],spacing[2],1.])
    roi = nb.Nifti1Image(x.cpu().numpy(),affine)
    result = TorchFAST(device=DEVICE)(roi)
    seg = torch.as_tensor(np.asarray(result.hard_segmentation.dataobj), device=DEVICE)
    nonzero = (inside | surface) & (seg>0)
    if not nonzero.any():
        raise ValueError("Empty local FAST tissue classification")
    tissue = int(torch.floor(seg[nonzero].float().mean()+.5))
    return inside | (surface & (seg==tissue)), tissue


def _merge(brain, labels, scores, region, inside, keep, label):
    """Rank overlapping voxels by interior precedence and intensity centrality."""
    values = brain[region]
    ordered = values[inside].sort().values
    cdf = torch.searchsorted(ordered,values.contiguous()).float()/ordered.numel()
    confidence = torch.minimum(cdf,1-cdf)+inside
    choose = keep & (confidence>scores[region])
    labels[region][choose] = label
    scores[region][choose] = confidence[choose]


def _vtk(path, vertices, faces):
    """ASCII polydata in FIRST scaled-mm coordinates."""
    points = vertices.cpu().numpy()
    triangles = faces.cpu().numpy()
    with path.open("w", encoding="ascii") as f:
        f.write("# vtk DataFile Version 3.0\nFNIT FIRST, FSL scaled mm\nASCII\nDATASET POLYDATA\n")
        f.write(f"POINTS {len(points)} float\n")
        np.savetxt(f, points, fmt="%.8g")
        f.write(f"POLYGONS {len(triangles)} {4*len(triangles)}\n")
        np.savetxt(f, triangles, fmt="3 %d %d %d")


def _sync():
    torch.cuda.synchronize()
    return perf_counter()


def _json(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False)+"\n")
    tmp.replace(path)


@torch.inference_mode()
def run_first(input_path, output_dir, *, resources, reuse_registration=False):
    """Fit 15 subcortical structures using the first visible CUDA device.

    input_path is a brain-extracted, bias-corrected 1 mm T1w NIfTI.
    resources is a read-only Oxford data directory containing first/ and
    standard/. Files are written to output_dir. Return the per-label volume
    records keyed by anatomical label strings. Only a matching registration
    in that output directory may be reused if reuse_registration is enabled.
    """
    image, out, resources = (Path(p).expanduser().resolve() for p in
                             (input_path, output_dir, resources))
    if out == resources or resources in out.parents:
        raise ValueError("Choose a separate output directory outside the resource tree")
    if not image.is_file() or not image.name.endswith((".nii", ".nii.gz")):
        raise ValueError("Expected a T1w NIfTI input")
    if image == out/"T1_first_all_fast_firstseg.nii.gz":
        raise ValueError("The output segmentation would overwrite the input")
    configure()
    started = _sync()
    t1 = nb.load(image)
    spacing = tuple(map(float,t1.header.get_zooms()[:3]))
    if t1.ndim!=3 or not np.allclose(spacing,1.,atol=1e-4):
        raise ValueError("Expected a 1 mm isotropic 3D brain-extracted T1w")
    affine, reg = registration(image, out, resources, reuse=reuse_registration)
    torch.cuda.empty_cache()
    registered = _sync()
    print(f"FIRST registration {reg['seconds']:.3f} s",flush=True)
    data = torch.as_tensor(np.ascontiguousarray(t1.dataobj,dtype=np.float32), device=DEVICE)
    flip = np.linalg.det(t1.affine[:3,:3])>0
    if flip:
        data = data.flip(0)
    lo, hi = map(float,_robust_limits(data))
    if not (math.isfinite(lo+hi) and hi>lo):
        raise ValueError("Invalid robust T1 intensity range")
    scaled = (data-lo)*255./(hi-lo)
    scores = torch.full_like(data,-1.)
    labels = torch.zeros_like(data,dtype=torch.int32)
    reference_modes, records = {}, {}
    for name, label in LABELS.items():
        begin = _sync()
        relative, nmodes, reference, use_fast = model_spec(name)
        if reference and reference not in reference_modes:
            anchor = Shape(resources, reference, affine)
            _, anchor_roi, diagnostics = anchor.fit(scaled, spacing, ref_fit=True)
            reference_modes[reference] = (local_mode(scaled,anchor_roi),diagnostics["last_step"])
            del anchor,anchor_roi
        model = Shape(resources, name, affine)
        points, (region,inside,surface), fit = model.fit(scaled,spacing,reference_modes.get(reference))
        fitted = _sync()
        if use_fast:
            selected, tissue = _mask_fast(data,region,inside,surface,spacing)
        else:
            selected, tissue = inside|surface, None
        corrected = _sync()
        _merge(data,labels,scores,region,inside,selected,label)
        _vtk(out/f"T1_first-{name}_first.vtk",points,model.faces)
        records[name] = dict(label=label, model=relative, nmodes=nmodes, reference=reference, fit=fit,
                             tissue=tissue, interior=int(inside.sum()), boundary=int(surface.sum()),
                             corrected=int(selected.sum()), fit_seconds=fitted-begin,
                             boundary_seconds=corrected-fitted, seconds=_sync()-begin)
        print(f"{name} cost {fit['initial_cost']:.2f} -> {fit['cost']:.2f}, "
              f"n={records[name]['corrected']}, {records[name]['seconds']:.3f} s", flush=True)
        del model,points,selected,inside,surface
    counts = torch.bincount(labels.flatten().long(), minlength=59).tolist()
    if any(counts[j]==0 for j in LABELS.values()):
        raise ValueError("A FIRST label was absent after overlap resolution")
    voxel_mm3 = math.prod(spacing)
    volumes = {str(j): dict(label=j, structure=name, voxels=counts[j],
                            volume_mm3=counts[j]*voxel_mm3)
               for name,j in sorted(LABELS.items(),key=lambda item:item[1])}
    if flip:
        labels = labels.flip(0)
    header = t1.header.copy()
    header.set_data_dtype(np.int16)
    header.set_slope_inter(1.,0.)
    header["cal_min"],header["cal_max"] = 0,58
    seg = nb.Nifti1Image(labels.short().cpu().numpy(),t1.affine,header)
    nb.save(seg,out/"T1_first_all_fast_firstseg.nii.gz")
    _json(out/"volumes.json",volumes)
    with (out/"volumes.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=("label","structure","voxels","volume_mm3"))
        writer.writeheader()
        writer.writerows(volumes.values())
    end = _sync()
    qc = dict(source=reg["source"], model_code=digest(Path(__file__).with_name("model.py")),
              driver_code=digest(Path(__file__)), fnit_only=True,
              device=torch.cuda.get_device_name(), tf32=True, flip_x_for_fsl=bool(flip),
              robust_limits=[lo,hi], label_counts={name:counts[j] for name,j in LABELS.items()},
              structures=records, registration=reg, elapsed_seconds=end-started,
              seconds_after_registration=end-registered,
              registration_reuse_requested=bool(reuse_registration),
              peak_bytes=max(reg["peak_bytes"],torch.cuda.max_memory_allocated()))
    _json(out/"first_qc.json",qc)
    print(f"Completed 15 structures, wall={qc['elapsed_seconds']:.3f} s, peak={qc['peak_bytes']/1e9:.3f} GB",flush=True)
    return volumes
