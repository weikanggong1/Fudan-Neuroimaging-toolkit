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
from fnit.head_fnit.engine.src.tof_lee import skeletonize
from tof_registration import register, brain_support
from tof_panels import native_mips, slices
from vessels import segment_tof, WEIGHT_SHA256, WEIGHT_URL
from export import write
from mni import digest


def target_mask(mask, img, world, *, support_rule="nearest"):
    """Use the original voxel centre, or include half-supported boundary points for QC."""
    if support_rule not in ("nearest","boundary"):
        raise ValueError("Unknown TOF support rule")
    brain=np.empty(img.shape, dtype=np.uint8)
    depth=max(1, min(32, 8000000//int(np.prod(img.shape[:2]))))
    for k in range(0,img.shape[2],depth):
        sl=np.s_[:,:,k:k+depth]
        affine=img.affine.copy()
        affine[:3,3]+=affine[:3,2]*k
        slab=nb.Nifti1Image(np.zeros(brain[sl].shape,dtype=np.uint8),affine)
        result=resample_world_image(mask,slab,world,device='cuda:0',interpolation='nearest-center')
        brain[sl]=np.asarray(result.dataobj)>.5
        if support_rule=="boundary":
            # Keep only measured candidates. Never fill a gap in the vessel map.
            weight=resample_world_image(mask,slab,world,device="cuda:0",interpolation="linear")
            brain[sl] |= np.asarray(weight.dataobj)>=.5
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


def process(source, anat, template, work, prefix, *, support_rule="nearest"):
    """Process one selected TOF volume on the paired FNIT anatomy."""
    start = time.monotonic()
    torch.cuda.set_per_process_memory_fraction(min(.95,18e9/torch.cuda.get_device_properties(0).total_memory))
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.set_num_threads(2)
    paths = dict(tof=source, t1=anat/"T1.nii.gz", mask=anat/"T1_mask.nii.gz",
                 field=anat/"T1_to_MNI_pullras.nii.gz", template=template,
                 template_mask=template.with_name("MNI152_T1_1mm_brain_mask.nii.gz"))
    binding = {key:digest(path) for key,path in paths.items()}
    binding["weight"] = WEIGHT_SHA256
    mov, ref, mask, pull, std, stdmask = [nb.load(p) for p in paths.values()]
    for a,b in ((ref,mask),(std,stdmask)):
        if a.shape!=b.shape or not np.allclose(a.affine,b.affine,atol=1e-4):
            raise ValueError("Anatomical mask grid mismatch")
    if std.shape!=(182,218,182) or not np.allclose(
            std.affine,[[-1,0,0,90],[0,1,0,-126],[0,0,1,-72],[0,0,0,1]],atol=1e-4):
        raise ValueError("Expected 1 mm MNI152")
    native, standard = work/"mra", work/"mni/mra"
    for folder in (native,standard):
        folder.mkdir(exist_ok=True,parents=True)
    stamps = {}

    def clock(name, t):
        torch.cuda.synchronize()
        stamps[name] = time.monotonic()-t
        print(name, round(stamps[name],3), flush=True)

    matrix, world, registration = register(mov,ref,mask)
    np.savetxt(native/"tof_to_T1.mat",matrix,fmt="%.15g")
    np.savetxt(native/"t1_to_mra.mat",np.linalg.inv(matrix),fmt="%.15g")
    np.savetxt(native/"tof_to_T1_ras.txt",world,fmt="%.15g")
    clock("registration_s",start)
    t = time.monotonic()
    brain = target_mask(brain_support(mask),mov,world,support_rule=support_rule)
    raw = mov.get_fdata(dtype=np.float32)
    coverage = np.ones(mov.shape,dtype=np.uint8)
    # Preserve scanner intensity values after applying NIfTI scaling. Research
    # metadata and checksums in qc.json refer to the selected BIDS source.
    original = np.asanyarray(mov.dataobj)
    if original.dtype == np.dtype("int64") or original.dtype == np.dtype("uint64"):
        original = raw
    nb.save(image(original,mov),native/"angio.nii.gz")
    del original
    nb.save(image(coverage,mov),native/"coverage.nii.gz")
    nb.save(image(brain,mov),native/"desc-brain_mask.nii.gz")
    tic = time.monotonic()
    # Float32 convolution matches the published CPU checkpoint decisions at 0.1.
    # Leave all other stages at FNIT's usual TF32 setting.
    with torch.backends.cudnn.flags(enabled=True, benchmark=False, deterministic=False, allow_tf32=False):
        score, vessels, measures = segment_tof(raw,brain,mov.affine,template.parent,timings=stamps)
    clock("segmentation_compute",tic)
    clock("prediction_and_masking_s",t)
    t = time.monotonic()
    skeleton = skeletonize(np.ascontiguousarray(vessels,dtype=bool))
    if not skeleton.any() or np.any(skeleton & (vessels==0)):
        raise ValueError("Invalid TOF skeleton")
    measures["skeleton_voxels"] = int(skeleton.sum())
    clock("lee_s",t)
    nb.save(image(skeleton.astype(np.uint8),mov),native/"vessel_skeleton.nii.gz")
    nb.save(image(score,mov),native/"desc-vesselness_map.nii.gz")
    nb.save(image(vessels,mov),native/"desc-vessels_mask.nii.gz")
    layers = {"desc-coverage_mask":coverage,"angio":raw,"desc-vessels_mask":vessels,
              "desc-vesselness_map":score}

    def project(reference, field=None):
        mapped = {}
        for key, values in layers.items():
            nearest = key=="desc-vessels_mask"
            out = resample_world_image(image(values,mov),reference,np.linalg.inv(world),
                                       pre_affine_pull_ras=field,device="cuda:0",
                                       interpolation="nearest-center" if nearest else "linear")
            data = np.asarray(out.dataobj,dtype=np.float32)
            if key=="desc-coverage_mask":
                valid = data>=.99999
                data = valid.astype(np.uint8)
            else:
                data = np.where(valid,data,0)
                if nearest:
                    data = (data>.5).astype(np.uint8)
            mapped[key] = data
        return mapped

    aligned = project(ref)
    for key,data in aligned.items():
        nb.save(image(data,ref),native/f"space-T1w_{key}.nii.gz")
    measures["brain_coverage"] = float(aligned["desc-coverage_mask"][np.asarray(mask.dataobj)>0].mean())
    with (native/"metrics.csv").open("w",newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["measurement","value","unit"])
        for key,unit in (("brain_positive_voxels","voxels"),("vessel_voxels","voxels"),
                         ("vessel_mm3","mm3"),("fraction_of_positive_brain","fraction"),
                         ("retained_components","components")):
            writer.writerow([key,measures[key],unit])
    write(native/"metrics.json",measures)
    native_mips(native,mov,raw,brain,vessels)
    slices(native/"mra_qc.png",ref,mask,aligned,False)
    clock("postprocess_qc_s",t)
    stamps["total_s"] = time.monotonic()-start
    t = time.monotonic()
    mapped = project(std,pull)
    stdbrain = np.asarray(stdmask.dataobj)>0
    seg = mapped["desc-vessels_mask"]>0
    covered = mapped["desc-coverage_mask"]>0
    if not seg.any() or np.any(seg & ~covered) or not stdbrain.any():
        raise ValueError("Invalid vessel mask or MNI coverage")
    inside = float(stdbrain[seg].mean())
    overlap = float(covered[stdbrain].mean())
    if inside<.65 or overlap<.12:
        raise ValueError("Check TOF to MNI alignment")
    rows = []
    for key,data in mapped.items():
        obj = image(data,std,True)
        dest = standard/f"{prefix}_space-MNI152_res-1_{key}.nii.gz"
        nb.save(obj,dest)
        method = {"desc-vessels_mask":"nn","desc-coverage_mask":"linear support >= 0.99999"}.get(
            key,"trilinear")
        source_name = "TOF acquisition support" if key=="desc-coverage_mask" else "mra/"+key+".nii.gz"
        row = dict(group="mra",label=key,resolution_mm=1,shape="x".join(map(str,obj.shape)),
                   voxel_count_nonzero=int(np.count_nonzero(data)),interpolation=method,
                   source=source_name,file=str(dest.relative_to(work)),sha256=digest(dest))
        write(dest.with_suffix("").with_suffix(".json"),dict(row=row,sha256=row["sha256"],
              description=method,affine=obj.affine.tolist()))
        rows.append(row)
    slices(standard/"mni_mra_qc.png",std,stdmask,mapped,True)
    clock("mni_s",t)
    stats = dict(vessel_inside_template_fraction=inside,brain_coverage=overlap,
                 support_voxels=int(covered.sum()),vessel_voxels=int(seg.sum()),seconds=stamps["mni_s"])
    write(standard/"manifest.json",dict(files=rows,inputs=binding,seconds=stamps["mni_s"],
          method="FNIT single-pass TOF to 1 mm MNI152",qc=stats))
    if any(digest(path)!=binding[k] for k,path in paths.items()):
        raise ValueError("MRA inputs changed during processing")
    result = dict(status="complete", support_rule=support_rule, inputs=binding, source=source.name, shape=mov.shape,
                  spacing_mm=list(map(float,mov.header.get_zooms()[:3])), measurements=measures,
                  gpu=torch.cuda.get_device_name(), peak_allocated_gb=torch.cuda.max_memory_allocated()/1e9,
                  registration=registration, model="VesselBoost manual_0429", model_sha256=WEIGHT_SHA256,
                  url=WEIGHT_URL, threshold=.1, minimum_component_voxels=10, connectivity=26,
                  dilate_mm=4, erode_mm=3, device="cuda", convolution="float32",
                  seconds=stamps, elapsed_seconds=stamps["total_s"], branch_seconds=time.monotonic()-start,
                  source_sha256=binding["tof"], t1_sha256=binding["t1"], t1_mask_sha256=binding["mask"],
                  scope="TOF vessel candidates in the acquired slab. Response is not a calibrated probability.")
    result["pass"] = True
    write(native/"qc.json",result)
    print(json.dumps(result),flush=True)
    return result



if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for key in ("source", "anat", "template", "work"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--prefix", required=True)
    parser.add_argument("--support-rule", choices=("nearest","boundary"), default="nearest")
    process(**vars(parser.parse_args()))

