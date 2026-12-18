"""Pair-preserving ASL movement correction and native-to-structural registration."""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from time import monotonic

import nibabel as nb
import numpy as np
import torch

from fnit.applywarp import TorchApplyWarp
from fnit.flirt import TorchFLIRT
from fnit.flirt.coordinates import world_to_flirt_affine, flirt_to_world_affine
from fnit.mcflirt import TorchMCFLIRT


def _check(condition,message):
    if not condition:
        raise ValueError(message)


def _image(source,*,series=False):
    im = source if isinstance(source,nb.spatialimages.SpatialImage) else nb.load(source)
    if not series and im.ndim == 4 and im.shape[-1] == 1:
        im = nb.funcs.squeeze_image(im)
    _check(im.ndim == (4 if series else 3) and min(im.shape[:3])>=3,"Invalid spatial or time dimensions")
    _check(im.get_data_dtype().kind in "iuf","Expected scalar NIfTI, including no RGB")
    _check(np.isfinite(im.affine).all() and abs(np.linalg.det(im.affine[:3,:3]))>1e-6
           and (im.header["qform_code"] or im.header["sform_code"]),"Invalid NIfTI geometry")
    return im


def _grid(im):
    return dict(shape=list(im.shape),affine=im.affine.tolist(),
                spacing_mm=[float(v) for v in im.header.get_zooms()[:3]])


def _tensor(im,device):
    arr = torch.as_tensor(np.ascontiguousarray(im.dataobj,dtype=np.float32),device=device)
    _check(torch.isfinite(arr).all(),"Nonfinite image values")
    return arr


def _volume(data,ref,path=None,binary=False):
    _check(data.is_cuda and torch.isfinite(data).all(),"Expected finite CUDA data")
    hdr=ref.header.copy()
    hdr.set_data_dtype(np.uint8 if binary else np.float32)
    hdr.set_slope_inter(1.,0.)
    hdr.set_intent("none")
    x = data.byte() if binary else data.float()
    image = nb.Nifti1Image(x.contiguous().cpu().numpy(),ref.affine,header=hdr)
    for form in ("qform","sform"):
        mat,code=getattr(ref,"get_"+form)(coded=True)
        getattr(image,"set_"+form)(mat,int(code))
    if path is not None:
        nb.save(image,path)
    return image


def _geometry(a,b):
    return (a.affine,b.affine,a.shape[:3],b.shape[:3],
            a.header.get_zooms()[:3],b.header.get_zooms()[:3])


def _header(a,b):
    return world_to_flirt_affine(np.eye(4),*_geometry(a,b))


def _world(mat,a,b):
    return flirt_to_world_affine(mat,*_geometry(a,b))


def _rigid_summary(mat,source,target):
    world = _world(mat,source,target)
    centre = source.affine @ np.r_[(np.array(source.shape[:3])-1.)/2.,1.]
    rot = world[:3,:3]
    _check(np.isfinite(world).all() and np.linalg.det(rot)>0 and
           np.allclose(rot.T@rot,np.eye(3),rtol=0,atol=.005),"Non-rigid world transform")
    return dict(centre_shift_mm=float(np.linalg.norm((world @ centre-centre)[:3])),
                rotation_deg=float(np.degrees(np.arccos(np.clip((rot.trace()-1.)*.5,-1.,1.)))),
                determinant=float(np.linalg.det(rot)))


def _ncc(a,b,mask):
    x,y=a[mask].double(),b[mask].double()
    x-=x.mean()
    y-=y.mean()
    den=x.norm()*y.norm()
    _check(den>0,"Constant image in registration support")
    return float(torch.dot(x,y)/den)


def _nmi(a,b,mask,bins=64):
    # Same anatomical support before and after fitting. This is an independent
    # binned image QC measurement, not the FLIRT objective at an internal scale.
    def ids(x):
        v=x[mask]
        lo,hi=torch.quantile(v,v.new_tensor([.005,.995]))
        _check(hi>lo,"Insufficient intensity variation for registration QC")
        return ((v-lo)*(bins/(hi-lo))).long().clamp_(0,bins-1)
    p=torch.bincount(ids(a)*bins+ids(b),minlength=bins*bins).reshape(bins,bins).double()
    p=p/p.sum()
    def entropy(q):
        q=q[q>0]
        return -(q*q.log()).sum()
    return float((entropy(p.sum(0))+entropy(p.sum(1)))/entropy(p))


def _summary(values):
    t=torch.stack(values).double() if isinstance(values,list) else values.double()
    return dict(mean=float(t.mean()),p95=float(t.quantile(.95)),maximum=float(t.max()))


def _pair_motion(im,pairs,out,device,engine):
    pairs=np.asarray(pairs)
    _check(pairs.ndim==2 and pairs.shape[1]==2 and pairs.dtype.kind in "iu" and len(pairs)>=2,
           "Supply integer (control, label) pairs indexed from zero")
    _check(np.array_equal(np.sort(pairs.ravel()),np.arange(im.shape[-1])),
           "All raw frames must occur exactly once")
    # Consecutive MCFLIRT initializations follow acquisition order, irrespective
    # of the caller's grouping by PLD. The corrected raw volumes stay in place.
    order=np.argsort(pairs.min(axis=1))
    pairs=pairs[order].astype(np.int64)
    raw=_tensor(im,device)
    controls=torch.as_tensor(pairs[:,0].copy(),device=device)
    labels=torch.as_tensor(pairs[:,1].copy(),device=device)
    means=(raw.index_select(-1,controls)+raw.index_select(-1,labels))*.5
    gains=means.square().mean((0,1,2)).sqrt()
    _check((gains>0).all(),"Blank pair mean")
    norm=means*(gains.median()/gains)
    fit=TorchMCFLIRT(device=device).run(_volume(norm,im),stages=3,meanvol=True,resample=False)
    motion=np.asarray(fit.matrices,dtype=np.float64)
    _check(motion.shape==(len(pairs),4,4) and np.isfinite(motion).all(),"Invalid motion matrices")
    _check(np.allclose(np.linalg.det(motion[:,:3,:3]),1.,atol=.002),"Motion estimate includes scaling")
    matdir=out/"motion_mats"
    matdir.mkdir(exist_ok=True)
    np.save(out/"pair_matrices.npy",motion)
    corrected=torch.empty_like(raw)
    common=torch.ones(im.shape[:3],dtype=torch.bool,device=device)
    for index,(control,label) in enumerate(pairs):
        # A single sampling plan per pair uses exactly the same coordinates
        # on the two original signal volumes, with no intensity normalization.
        pair=_volume(raw[..., [int(control),int(label)]],im)
        result=engine(pair,fit.reference,premat=motion[index],
                      interpolation="trilinear",output_dtype="float")
        common &= torch.as_tensor(result.valid_mask,device=device,dtype=torch.bool)
        corrected[..., [int(control),int(label)]]=_tensor(result.image,device)
        np.savetxt(matdir/f"MAT_{index:04d}",motion[index],fmt="%.14g")
    _check(common.any(),"Motion correction has no overlap")
    _volume(corrected,im,out/"asl_mc.nii.gz")
    _volume(common,im,out/"motion_common_mask.nii.gz",binary=True)
    first=corrected.index_select(-1,controls)
    second=corrected.index_select(-1,labels)
    _volume(first.mean(-1),im,out/"mean_control.nii.gz")
    _volume(second.mean(-1),im,out/"mean_label.nii.gz")
    corrected_pairs=(first+second)*.5
    target=_volume((corrected_pairs*(gains.median()/gains)).mean(-1),im,out/"ASL_ref.nii.gz")

    transform=torch.as_tensor(motion,device=device,dtype=torch.float64)
    centre=transform.new_tensor((np.array(im.shape[:3])-1)*np.asarray(im.header.get_zooms()[:3])*.5)
    def rms(delta):
        diff=delta-torch.eye(4,dtype=delta.dtype,device=device)
        spatial=diff[:,:3,:3]
        shift=(spatial@centre)+diff[:,:3,3]
        return (shift.square().sum(1)+(80.**2/5.)*spatial.square().sum((1,2))).sqrt()
    absolute=rms(transform)
    relative=rms(transform[1:]@torch.linalg.inv(transform[:-1]))
    reg_target=_tensor(fit.reference,device)
    indices=common & (reg_target>.15*torch.quantile(reg_target[common],.98))
    _check(indices.any(),"Empty pair QC support")
    before=[]
    after=[]
    with (out/"pair_motion.tsv").open("w",encoding="utf-8",newline="") as fp:
        writer=csv.writer(fp,delimiter="\t")
        writer.writerow(["chronological_index0","input_pair_index0","control_index0","label_index0",
                         "rx_rad","ry_rad","rz_rad","tx_mm","ty_mm","tz_mm",
                         "absolute_rms_mm","relative_rms_mm","ncc_before","ncc_after"])
        for i,(control,label) in enumerate(pairs):
            before.append(_ncc(means[...,i],reg_target,indices))
            after.append(_ncc(corrected_pairs[...,i],reg_target,indices))
            writer.writerow([i,int(order[i]),int(control),int(label),*fit.parameters[i].tolist(),
                             float(absolute[i]),float(relative[i-1]) if i else "n/a",before[-1],after[-1]])
    qc=dict(method="FNIT MCFLIRT 8/4/4 mm, meanvol, common matrix for control and label",
            interpolation="trilinear",pairs=len(pairs),frames=im.shape[3],
            cost_evaluations=int(fit.cost_evaluations),radius_mm=80,
            abs_rms_mm=_summary(absolute),rel_rms_mm=_summary(relative),
            common_grid_fraction=float(common.float().mean()),
            ncc_before=float(sum(before)/len(before)),ncc_after=float(sum(after)/len(after)),
            ncc_voxels=int(indices.sum()))
    return target,common,qc

def _figure(m0,t1,brain,target,path,paired):
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    fig=Figure(figsize=(11,8),layout="constrained")
    FigureCanvasAgg(fig)
    axes=fig.subplots(3,4)
    slices=torch.where(brain)[2].float()
    zvals=slices.quantile(slices.new_tensor([.15,.38,.61,.84])).round().int().tolist()
    for row,(name,v) in enumerate([("M0 aligned",m0),("T1 in ASL",t1),
                                    ("Pair mean" if paired else "M0 / T1 edges",target)]):
        limits=v[brain].quantile(v.new_tensor([.01,.99])).tolist()
        for column,z in enumerate(zvals):
            ax=axes[row,column]
            ax.imshow(v[:,:,z].T.flip(0).cpu().numpy(),cmap="gray",vmin=limits[0],vmax=limits[1],
                      interpolation="nearest")
            if row!=1:
                mask=brain[:,:,z].T.flip(0).cpu().numpy()
                ax.contour(mask,levels=[.5],colors=["#e7b553"],linewidths=.7)
            if row==2 and not paired:
                tissue=t1[:,:,z].T.flip(0).cpu().numpy()
                ax.contour(tissue,levels=[float(t1[brain].median())],colors=["#48cdd5"],linewidths=.5)
            if not column:
                ax.set_ylabel(name)
            if not row:
                ax.set_title(f"z = {z}")
            ax.set_xticks([])
            ax.set_yticks([])
    fig.suptitle("ASL native grid    /    orange contour = T1 brain mask")
    fig.savefig(path,dpi=145)
    fig.clear()


@torch.no_grad()
def register_asl(m0,anat,out,*,asl=None,pairs=None,native=None,assets=None,device="cuda:0"):
    """Register ASL for one scan. Paths refer to the same subject and visit.

    m0 is a single calibration volume. Supply asl with all raw control/label
    pairs (zero-based indices), or native as the grid of an already computed
    scalar subtraction. The latter case has no recoverable 4D motion data.
    assets is accepted for compatibility. FLIRT needs no external weights.
    The returned dictionary is identical to registration_qc.json.
    """
    del assets
    device=torch.device(device)
    _check(device.type=="cuda" and torch.cuda.is_available(),"ASL registration requires CUDA")
    _check((asl is None)==(pairs is None),"Raw ASL and pairs must be provided together")
    _check(asl is None or native is None,"Only one native ASL grid may be supplied")
    torch.cuda.set_device(0 if device.index is None else device.index)
    torch.backends.cuda.matmul.allow_tf32=True
    torch.backends.cudnn.allow_tf32=True
    start=monotonic()
    anat,out=Path(anat),Path(out)
    out.mkdir(parents=True,exist_ok=True)
    paired=asl is not None
    if not paired:
        _check(not (out/"asl_mc.nii.gz").exists(),"Use a fresh directory for static ASL")
    calibration=_image(m0)
    raw_m0=_tensor(calibration,device)
    _check(bool(raw_m0.max()>0 and raw_m0.std()>0),"Empty M0 calibration")
    calibration=_volume(raw_m0,calibration)
    t1=_image(anat/"T1_brain.nii.gz")
    mask_image=_image(anat/"T1_mask.nii.gz")
    _check(t1.shape==mask_image.shape and np.allclose(t1.affine,mask_image.affine,atol=1e-4),
           "T1 mask must be on the T1 grid")
    mask_t1=_tensor(mask_image,device)>.5
    _check(mask_t1.any(),"Empty T1 mask")
    engine=TorchApplyWarp(device=device)
    rigid=TorchFLIRT(device=device,dof=6,cost="normmi",execution="cuda_fast",
                     angular_search=False,candidate_batch_size=64,memory_budget_gb=6)
    marks={}
    def mark(label):
        nonlocal tick
        torch.cuda.synchronize(device)
        now=monotonic()
        marks[label]=now-tick
        tick=now
    tick=start
    if paired:
        raw=_image(asl,series=True)
        target,common,motion=_pair_motion(raw,pairs,out,device,engine)
    else:
        target=_image(native) if native is not None else calibration
        common=torch.ones(target.shape,dtype=torch.bool,device=device)
        motion=dict(method="unavailable",reason="Only derived images and a single M0 were provided")
    mark("pair_motion")

    initial_asl=_header(calibration,target)
    if paired:
        m0_to_asl=rigid(calibration,target,init=initial_asl).matrix
        method="FNIT rigid NMI to motion-corrected pair mean"
    else:
        # A subtraction or vendor CBF map cannot recover the control time course.
        # Only the acquisition header relates a separately reconstructed grid to M0.
        m0_to_asl=initial_asl
        method="Scanner geometry only. No raw paired series."
    asl_motion=_rigid_summary(m0_to_asl,calibration,target)
    aligned=engine(calibration,target,premat=m0_to_asl,interpolation="trilinear",output_dtype="float")
    m0_data=_tensor(aligned.image,device)
    valid_m0=torch.as_tensor(aligned.valid_mask,dtype=torch.bool,device=device)
    _volume(m0_data,target,out/"M0_aligned.nii.gz")
    if not paired:
        target=_volume(m0_data,target,out/"ASL_ref.nii.gz")
    mark("m0_to_asl")

    # Register high-SNR M0 only once in its own native acquisition grid.
    # The ASL transform is composed analytically to avoid cascaded reslicing.
    header_t1=_header(calibration,t1)
    fit=rigid(calibration,t1,init=header_t1)
    m0_to_t1=fit.matrix
    t1_motion=_rigid_summary(m0_to_t1,calibration,t1)
    asl_to_t1=m0_to_t1 @ np.linalg.inv(m0_to_asl)
    t1_to_asl=np.linalg.inv(asl_to_t1)
    _check(np.allclose(asl_to_t1 @ m0_to_asl,m0_to_t1,rtol=0,atol=1e-7),"Transform mismatch")
    world=_world(asl_to_t1,target,t1)
    for name,mat in (("ASL_to_T1",asl_to_t1),("T1_to_ASL",t1_to_asl),
                     ("M0_to_ASL",m0_to_asl),("M0_to_T1",m0_to_t1),
                     ("ASL_to_T1_world",world)):
        np.savetxt(out/(name+".mat"),mat,fmt="%.14g")
    mark("m0_to_t1")

    t1_asl=engine(t1,target,premat=t1_to_asl,interpolation="trilinear",output_dtype="float")
    t1_native=_tensor(t1_asl.image,device)
    _volume(t1_native,target,out/"T1_in_ASL.nii.gz")
    projected=engine(mask_image,target,premat=t1_to_asl,interpolation="nearest",output_dtype="char")
    brain=_tensor(projected.image,device)>.5
    _check(brain.any(),"T1 brain mask does not overlap ASL")
    support=brain & common & valid_m0 & (m0_data>0)
    _check(support.any(),"No valid M0 signal in the mapped brain")
    _volume(brain,target,out/"brain_mask.nii.gz",binary=True)
    _volume(support,target,out/"registration_valid_mask.nii.gz",binary=True)
    target_data=_tensor(target,device)
    if paired:
        h=engine(calibration,target,premat=initial_asl,interpolation="trilinear",output_dtype="float")
        before=_tensor(h.image,device)
        both=support & torch.as_tensor(h.valid_mask,dtype=torch.bool,device=device)
        asl_motion.update(nmi_before=_nmi(before,target_data,both),nmi_after=_nmi(m0_data,target_data,both),
                          ncc_before=_ncc(before,target_data,both),ncc_after=_ncc(m0_data,target_data,both),
                          nmi_voxels=int(both.sum()))
    t1_data=_tensor(t1,device)
    m0_final=engine(calibration,t1,premat=m0_to_t1,interpolation="trilinear",output_dtype="float")
    m0_initial=engine(calibration,t1,premat=header_t1,interpolation="trilinear",output_dtype="float")
    mapped=_tensor(m0_final.image,device)
    _volume(mapped,t1,out/"M0_in_T1.nii.gz")
    final_support=mask_t1 & torch.as_tensor(m0_final.valid_mask,dtype=torch.bool,device=device)
    both=final_support & torch.as_tensor(m0_initial.valid_mask,dtype=torch.bool,device=device)
    _check(both.any(),"M0 and T1 fields of view do not intersect")
    t1_motion.update(nmi_before=_nmi(_tensor(m0_initial.image,device),t1_data,both),
                     nmi_after=_nmi(mapped,t1_data,both),nmi_voxels=int(both.sum()),
                     t1_mask_coverage=float(final_support.sum()/mask_t1.sum()))
    mark("resampling_and_qc")
    _figure(m0_data,t1_native,brain,target_data,out/"registration_qc.png",paired)
    mark("plot")
    review=[]
    for name,stats in (("M0_to_ASL",asl_motion),("M0_to_T1",t1_motion)):
        if "nmi_before" in stats and stats["nmi_after"] < stats["nmi_before"]:
            review.append(name+" binned NMI decreased")
    if paired and motion["ncc_after"] < motion["ncc_before"]:
        review.append("Mean pair correlation decreased")
    files={k:str(out/k) for k in ["ASL_ref.nii.gz","M0_aligned.nii.gz","ASL_to_T1.mat",
        "T1_to_ASL.mat","M0_to_ASL.mat","M0_to_T1.mat","ASL_to_T1_world.mat",
        "brain_mask.nii.gz","registration_valid_mask.nii.gz","registration_qc.png",
        "T1_in_ASL.nii.gz","M0_in_T1.nii.gz"]}
    if paired:
        for f in ("asl_mc.nii.gz","pair_motion.tsv","pair_matrices.npy","motion_common_mask.nii.gz"):
            files[f]=str(out/f)
    qc=dict(device=str(device),tf32=True,motion=motion,asl_grid=_grid(target),m0_grid=_grid(calibration),
            registration="FNIT FLIRT rigid six DOF normalized mutual information, header initial",
            m0_to_asl=dict(method=method,**asl_motion),m0_to_t1=t1_motion,
            asl_to_t1=_rigid_summary(asl_to_t1,target,t1),
            matrix_convention="FSL scaled-mm, source to target. *_world.mat is forward RAS millimetres.",
            brain_voxels=int(brain.sum()),usable_voxels=int(support.sum()),
            usable_fraction=float(support.sum()/brain.sum()),review=review,files=files,
            timings_s=marks,elapsed_s=monotonic()-start)
    tmp=out/"registration_qc.json.part"
    tmp.write_text(json.dumps(qc,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    tmp.replace(out/"registration_qc.json")
    return qc


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("m0","anat","out","asl","pairs","native","assets"):
        p.add_argument("--"+name,type=Path,required=name in ("m0","anat","out"))
    p.add_argument("--device",default="cuda:0")
    args=vars(p.parse_args())
    if args["pairs"] is not None:
        args["pairs"]=np.loadtxt(args["pairs"],dtype=np.int64,ndmin=2)
    device=torch.device(args["device"])
    _check(device.type=="cuda" and torch.cuda.is_available(),"CUDA required")
    torch.cuda.set_per_process_memory_fraction(
        min(1.,18e9/torch.cuda.get_device_properties(device).total_memory),device)
    report=register_asl(**args)
    print(json.dumps(report,indent=2,allow_nan=False))


if __name__=="__main__":
    main()

