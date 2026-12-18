"""Standard 1 mm T1 nonlinear fit, inverse field, extraction and registration QC."""
from __future__ import annotations
import hashlib
import json
import time
from pathlib import Path

import nibabel as nb
import numpy as np
import torch
from fnit.applywarp import TorchApplyWarp
from fnit.convertwarp import convertwarp
from t1_inverse import invert_t1
from fnit.fnirt.standalone import run_fnirt
from fnit.fnirt.registration import T1FNIRTConfig
from fnit._world_resampling import resample_world_image

DEVICE="cuda:0"
STD={"MNI152_T1_1mm.nii.gz":"d1f03e160c2548592a01d98d44d7e0ffa8a8ef58bc9b07d26369e214ba170edb",
     "MNI152_T1_1mm_brain.nii.gz":"32d5be33460f995a5d305507053c8862c823d9ca6bfb543381308df14590f212",
     "MNI152_T1_1mm_brain_mask.nii.gz":"274b41c4cf787ada4ce683524301ee052d1ef64b208569c05ce7e9c00717404e"}
OXFORD={"bb_fnirt.cnf":"41e2f1b068e4841c8f6d7934375651fbe2cf2e66ac40da3d21f3fbb9b9576e37",
        "MNI152_T1_1mm_brain_mask.nii.gz":"4e599d7d0bd843251bb24391b0ddc636b73216f12a9ccc017a34cb0d17e287e4",
        "MNI152_T1_1mm_brain_mask_dil_GD7.nii.gz":"1365d6747d6878501f97551ce44f143f1662b9dce3ab3f362243e5a456c5725d"}


def ensure(valid,message):
    if not valid:
        raise ValueError(message)


def sha(path):
    h=hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda:stream.read(2**20),b""):
            h.update(block)
    return h.hexdigest()


def write(path,values):
    temp=path.with_suffix(".json.tmp")
    temp.write_text(json.dumps(values,indent=2,allow_nan=False,default=str)+"\n")
    temp.replace(path)


def arr(im):
    return torch.as_tensor(np.ascontiguousarray(im.dataobj,dtype=np.float32),device=DEVICE)


def templates(assets):
    assets=Path(assets)
    custom=assets/"oxford_t1"
    for base,table in ((assets,STD),(custom,OXFORD)):
        for name,expected in table.items():
            ensure(sha(base/name)==expected,"1 mm template or configuration mismatch: "+name)
    full,brain,weights=[nb.load(assets/key) for key in STD]
    mask=nb.load(custom/"MNI152_T1_1mm_brain_mask.nii.gz")
    dil=nb.load(custom/"MNI152_T1_1mm_brain_mask_dil_GD7.nii.gz")
    for im in (full,brain,weights,mask,dil):
        ensure(im.shape==(182,218,182) and np.allclose(im.affine,full.affine,atol=1e-4),
               "Wrong MNI 1 mm grid")
    return full,brain,weights,mask,dil


def preset():
    config=T1FNIRTConfig(image_interpolation="spline")
    expected=dict(subsampling=(4,4,2,2,1,1),maximum_iterations=(5,5,5,5,5,10),
                  input_fwhm_mm=(8,6,5,4.5,3,2),reference_fwhm_mm=(8,6,5,4,2,0),
                  regularization=(300,150,100,50,40,30),estimate_intensity=(1,1,1,1,1,0),
                  apply_reference_mask=(1,)*6,warp_resolution_mm=(10,10,10),
                  intensity_model="global_non_linear_with_bias",intensity_order=5,
                  bias_resolution_mm=(50,50,50),bias_regularization=10000,
                  implicit_input_mask=True,implicit_reference_mask=True,ssd_weighted_lambda=True)
    for key,value in expected.items():
        ensure(getattr(config,key)==value,"T1 deformation preset changed: "+key)
    return config


def spline(source,reference,pull,mask=None):
    return resample_world_image(source,reference,np.eye(4),device=DEVICE,
                     pre_affine_pull_ras=pull,interpolation="spline",
                     boundary="periodic",output_mask=mask)


def save_bold_pull(pull,assets,dest):
    grid=nb.load(assets/"MNI152_T1_2mm.nii.gz")
    ensure(grid.shape==(91,109,91) and
           np.allclose(pull.affine@np.diag([2.,2.,2.,1.]), grid.affine,rtol=0,atol=.001),
           "2 mm EPI grid does not coincide with 1 mm T1 points")
    data=np.array(pull.dataobj[::2,::2,::2,:],dtype=np.float32,copy=True)
    ensure(data.shape==grid.shape+(3,) and np.isfinite(data).all(),"Bad EPI field")
    img=nb.Nifti1Image(data,grid.affine)
    img.set_qform(grid.affine,4)
    img.set_sform(grid.affine,4)
    img.header.set_xyzt_units("mm","sec")
    nb.save(img,dest)


@torch.no_grad()
def fit_t1(image,affine,out,assets,*,verified=None):
    assets,out=Path(assets),Path(out)
    out.mkdir(parents=True,exist_ok=True)
    def path(k):
        return out/(k+".nii.gz")
    full,_,weights,extract,gd7=verified or templates(assets)
    affine=np.asarray(affine,dtype=float)
    ensure(affine.shape==(4,4) and np.isfinite(affine).all() and np.linalg.det(affine[:3,:3])>0,
           "Invalid T1 affine")
    qc=dict(resolution_mm=1,parameters=OXFORD,standard=STD,steps_s={},
            input_grid=list(image.shape),reference_grid=list(full.shape),
            estimator="FNIT T1 six-stage, 1 mm MNI, cubic displacement and cubic intensity",
            resampling="cubic spline, pre-bias whole T1, Oxford extraction mask",
            affine_sha256=hashlib.sha256(affine.tobytes()).hexdigest())
    start=previous=time.monotonic()
    def mark(stage):
        nonlocal previous
        torch.cuda.synchronize()
        now=time.monotonic()
        qc["steps_s"][stage]=now-previous
        previous=now
        qc.update(seconds=now-start,peak_bytes=torch.cuda.max_memory_allocated())
        write(out/"fit_progress.json",qc)
        print("T1-1mm",stage,round(qc["steps_s"][stage],3),round(qc["peak_bytes"]/1e9,3),"GB",flush=True)
    result=run_fnirt(image,full,affine=affine,refmask=gd7,config=preset(),device=DEVICE,
                     cout=path("T1_to_MNI_coeff"),jout=path("T1_to_MNI_jac"),overwrite=True)
    pull=result.pull_transform
    nb.save(pull,path("T1_to_MNI_pullras"))
    save_bold_pull(pull,assets,path("T1_to_MNI_pullras_2mm"))
    # The scalar cost uses the standard mask. The topology check uses the
    # Oxford extraction mask, which includes some additional edge voxels.
    values=arr(result.nonlinear_jacobian)
    jac=values[arr(extract)>.5]
    standard=values[arr(weights)>.5]
    ensure(jac.isfinite().all() and standard.isfinite().all(),"Nonfinite Jacobian inside 1 mm mask")
    ensure((jac>0).all(),"Nonpositive T1 Jacobian within MNI brain")
    qc.update(jac_mse=float((standard.double()-1).square().mean()),
              jac_min=float(jac.min()),jac_max=float(jac.max()),jac_nonpositive=int((jac<=0).sum()),
              jac_qc_voxels=jac.numel(),jac_mse_voxels=standard.numel(),fnirt=result.qc)
    del values,standard
    del result,jac
    mark("fnirt")
    forward=convertwarp(full,path("T1_to_MNI_coeff"),device=DEVICE,output_convention="relative")
    forward.save(path("T1_to_MNI_warp"))
    mark("convertwarp")
    inverse=invert_t1(image,forward.image,affine,extract,device=DEVICE)
    inverse.save(path("MNI_to_T1_warp"))
    qc["inverse_warp"]=inverse.qc
    native=TorchApplyWarp(device=DEVICE)(extract,image,warp=inverse.image,warp_convention="relative",
                                         interpolation="trilinear",output_dtype="float")
    mask=arr(native.image)>=.5
    ensure(mask.any() and not mask.all(),"Empty inverse-warped T1 mask")
    mark("invwarp")
    mapped=spline(image,full,pull)
    nb.save(mapped,path("T1_to_MNI"))
    vox=arr(mapped)*(arr(extract)>.5)
    ensure(vox.isfinite().all() and (vox>0).any(),"Invalid pre-bias T1 in MNI")
    masked=nb.Nifti1Image(vox.cpu().numpy(),full.affine)
    masked.header.set_xyzt_units("mm","sec")
    nb.save(masked,path("T1_brain_pre_to_MNI"))
    mark("resample")
    write(out/"fit_1mm.json",qc)
    return forward,inverse,mask,pull,qc

