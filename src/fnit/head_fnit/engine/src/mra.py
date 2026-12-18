"""Native 3D TOF registration, segmentation and single-pass mapping."""
import argparse
import csv
import json
import time
from pathlib import Path

import nibabel as nb
import numpy as np
import torch

from fnit._world_resampling import resample_world_image
from fnit.flirt.coordinates import flirt_to_world_affine
from fnit.flirt.core import TorchFLIRT
from vessels import segment_tof
from export import write
from mni import digest


def target_mask(mask, img, world):
    brain=np.empty(img.shape, dtype=np.uint8)
    depth=max(1, min(32, 8000000//int(np.prod(img.shape[:2]))))
    for k in range(0,img.shape[2],depth):
        sl=np.s_[:,:,k:k+depth]
        affine=img.affine.copy()
        affine[:3,3]+=affine[:3,2]*k
        slab=nb.Nifti1Image(np.zeros(brain[sl].shape,dtype=np.uint8),affine)
        result=resample_world_image(mask,slab,world,device='cuda:0',interpolation='nearest')
        brain[sl]=np.asarray(result.dataobj)>.5
    return brain



def image(data, ref, standard=False):
    if data.shape != ref.shape or not np.isfinite(data).all():
        raise ValueError("Invalid output geometry or intensities")
    img = nb.Nifti1Image(data, ref.affine)
    code = 4 if standard else int(ref.header["sform_code"] or ref.header["qform_code"] or 1)
    img.set_sform(ref.affine, code)
    img.set_qform(ref.affine, code)
    img.header.set_xyzt_units("mm", "sec")
    return img


def process(source, anat, template, work, prefix):
    start = time.monotonic()
    torch.cuda.set_per_process_memory_fraction(min(.95, 18e9 / torch.cuda.get_device_properties(0).total_memory))
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.set_num_threads(2)
    paths = dict(tof=source, t1=anat/"T1.nii.gz", mask=anat/"T1_mask.nii.gz",
                 field=anat/"T1_to_MNI_pullras.nii.gz", template=template)
    binding = {k: digest(p) for k, p in paths.items()}
    mov, ref, mask, pull, std = [nb.load(p) for p in paths.values()]
    if ref.shape != mask.shape or not np.allclose(ref.affine, mask.affine, atol=1e-4):
        raise ValueError("T1 mask should match the anatomical image")
    if std.shape != (182, 218, 182) or not np.allclose(
            std.affine, [[-1,0,0,90],[0,1,0,-126],[0,0,1,-72],[0,0,0,1]], atol=1e-4):
        raise ValueError("Expected the 1 mm MNI152 template")
    native = work / "mra"
    standard = work / "mni/mra"
    for folder in (native, standard):
        folder.mkdir(exist_ok=True, parents=True)
    stamps = {"read_headers_and_hash": time.monotonic() - start}

    def clock(key, t):
        torch.cuda.synchronize()
        stamps[key] = time.monotonic() - t
        print(key, stamps[key], flush=True)

    t = time.monotonic()
    result = TorchFLIRT(device="cuda:0", execution="cuda_fast", memory_budget_gb=8,
                        dof=6, cost="corratio", angular_search=True)(mov, ref)
    matrix = result.matrix
    world = flirt_to_world_affine(matrix, mov.affine, ref.affine, mov.shape, ref.shape,
                                  mov.header.get_zooms()[:3], ref.header.get_zooms()[:3])
    if not np.allclose(world[:3, :3].T @ world[:3, :3], np.eye(3), atol=1e-3) or np.linalg.det(world) < 0:
        raise ValueError("TOF to T1 must be a proper rigid transform")
    np.savetxt(native / "tof_to_T1.mat", matrix)
    np.savetxt(native / "tof_to_T1_ras.txt", world)
    del result
    clock("rigid_fit", t)
    t = time.monotonic()
    brain = target_mask(mask, mov, world)
    nb.save(image(brain, mov), native / "desc-brain_mask.nii.gz")
    clock("inverse_brain_mask", t)
    t = time.monotonic()
    raw = mov.get_fdata(dtype=np.float32)
    fit = time.monotonic()
    score, vessels, measures = segment_tof(raw, brain, mov.header.get_zooms()[:3], device="cuda:0")
    clock("segmentation_compute", fit)
    features = {"desc-vesselness_map": score, "desc-vessels_mask": vessels}
    for label, values in features.items():
        nb.save(image(values, mov), native / (label + ".nii.gz"))
    clock("segmentation_including_io", t)
    with (native / "metrics.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["measurement", "value", "unit"])
        for key, unit in (("brain_positive_voxels", "voxels"), ("vessel_voxels", "voxels"),
                          ("vessel_mm3", "mm3"), ("fraction_of_positive_brain", "fraction"),
                          ("retained_components", "components")):
            writer.writerow([key, measures[key], unit])

    layers = {"desc-coverage_mask": np.ones(raw.shape, dtype=np.uint8), "angio": raw, **features}
    t1_brain = np.asarray(mask.dataobj) > 0.5
    rows = []
    for space, reference, field in (("T1w", ref, None), ("MNI152", std, pull)):
        t = time.monotonic()
        for label, data in layers.items():
            method = "nearest" if label == "desc-vessels_mask" else "linear"
            mapped = resample_world_image(image(data, mov), reference, np.linalg.inv(world),
                                          pre_affine_pull_ras=field, interpolation=method, device="cuda:0")
            values = np.asarray(mapped.dataobj, dtype=np.float32)
            if label == "desc-coverage_mask":
                coverage = values >= 1 - 1e-5
                values = coverage.astype(np.uint8)
                method = "linear support >= 0.99999"
                if field is None:
                    measures["brain_coverage"] = float(coverage[t1_brain].mean())
                    if not measures["brain_coverage"] > 0:
                        raise ValueError("No coverage of the T1 brain")
            else:
                values = np.where(coverage, values, 0)
                if label.endswith("_mask"):
                    values = (values > 0.5).astype(np.uint8)
            obj = image(values, reference, field is not None)
            if field is None:
                nb.save(obj, native / f"space-{space}_{label}.nii.gz")
            else:
                path = standard / f"{prefix}_space-{space}_res-1_{label}.nii.gz"
                nb.save(obj, path)
                source_name = {"angio": source.name, "desc-coverage_mask": "TOF acquisition support"}.get(
                    label, "mra/" + label + ".nii.gz")
                rows.append(dict(group="mra", label=label, resolution_mm=1,
                                 shape="x".join(map(str, obj.shape)), voxel_count_nonzero=int(np.count_nonzero(values)),
                                 interpolation=method, source=source_name,
                                 file=str(path.relative_to(work)), sha256=digest(path)))
        clock("map_" + space, t)

    write(standard / "manifest.json", dict(files=rows, inputs=binding))
    qc = dict(status="complete", inputs=binding, source=source.name, shape=mov.shape,
              spacing_mm=list(map(float, mov.header.get_zooms()[:3])), measurements=measures,
              gpu=torch.cuda.get_device_name(), peak_allocated_gb=torch.cuda.max_memory_allocated()/1e9,
              seconds=stamps, elapsed_seconds=time.monotonic() - start,
              interpretation="Bright tubular candidates within the observed brain. Review registration, coverage and mask.")
    write(native / "qc.json", qc)
    print(json.dumps(qc), flush=True)
    return qc


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for key in ("source", "anat", "template", "work"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--prefix", required=True)
    process(**vars(parser.parse_args()))

