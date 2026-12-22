"""HEAD single-shell DTI using the pinned FNIT CUDA implementation.

Only a BIDS acq-DTI or acq-DTI64 series and its associated reverse-PE EPI are accepted.
No NODDI fit or substitute is produced. Standard scalar outputs use the
native fit and a common FA warp. Separate 1 mm maps serve the JHU and tract
summaries. Use mni.py in the single-shell profile for 2 mm voxel exports.
"""
from pathlib import Path
import argparse
import os
import gc
import hashlib
import json
import re
import time
from time import monotonic

import nibabel as nb
import numpy as np
import torch

from dwi import D, alignment, bindings, ensure, estimate_topup, fit_eddy, fit_native, save, tensor, write
from dwi_tracts import protocols, map_protocols, track, weighted_means

PARAMS = ("FA","MD","MO","L1","L2","L3")


def _selected_inputs(session):
    """Restrict both BIDS searches before evaluating EPI readout metadata.

    The general FNIT reverse-PE search also reads every other DWI sidecar.
    An unrelated conventional MSH scan may have no echo-spacing metadata.
    """
    from fnit.dmri_pipeline.bids import (BIDSDWIInputs, _applicable, _linked,
                                         _metadata, _same_run, _sidecar)
    root=session.parents[1]
    desc=json.loads((root/"dataset_description.json").read_text(encoding="utf-8"))
    ensure(desc.get("Name") and desc.get("BIDSVersion") and desc.get("DatasetType","raw")=="raw",
           "Expected a raw BIDS dataset")
    def candidates(modality,suffix):
        return [p for p in sorted((session/modality).glob("*_"+suffix+".nii.gz"))
                if p.is_file() and re.search(r"_acq-DTI(?:64)?_",p.name)
                and _same_run(p,session.parent.name[4:],session.name[4:])]
    scans=candidates("dwi","dwi")
    ensure(len(scans)==1,"Expected one acq-DTI or acq-DTI64 acquisition")
    image=scans[0]
    primary=_metadata(root,image)
    options=[]
    reverse_scans=candidates("fmap","epi")
    if not reverse_scans:
        return BIDSDWIInputs(root,image,_sidecar(root,image,"bval"),_sidecar(root,image,"bvec"),
                             primary,None,None,None,None)
    for candidate in reverse_scans:
        metadata=_metadata(root,candidate)
        if (primary["PhaseEncodingDirection"],metadata["PhaseEncodingDirection"]) in (
                ("j","j-"),("j-","j")):
            options.append((candidate,metadata))
    links=[pair for pair in options if _linked(pair[1],image,primary,root)]
    if links or primary.get("B0FieldSource") or any(x.get("IntendedFor") for _,x in options):
        options=links
    ensure(len(options)==1,"Missing or ambiguous intended reverse-PE DTI EPI")
    reverse,reverse_metadata=options[0]
    bvals=_applicable(root,reverse,"bval")
    return BIDSDWIInputs(root,image,_sidecar(root,image,"bval"),_sidecar(root,image,"bvec"),
                          primary,reverse,bvals[-1] if bvals else None,reverse_metadata,None)


def inputs(session):
    x = _selected_inputs(session)
    a,b = nb.load(x.image),nb.load(x.reverse) if x.reverse else None
    ensure(a.ndim==4,"Expected a 4D DWI")
    ap,pa = x.metadata,x.reverse_metadata
    ensure(ap["PhaseEncodingDirection"] in ("j","j-"),"Expected phase encoding along j")
    if b is not None:
        ensure(b.ndim in (3,4) and b.shape[:3]==a.shape[:3] and
               np.allclose(a.affine,b.affine,atol=.0005,rtol=0),"Reverse-PE grid mismatch")
        ensure((ap["PhaseEncodingDirection"],pa["PhaseEncodingDirection"]) in
               (("j","j-"),("j-","j")),"Expected opposite phase encoding along j")
        ensure(np.isclose(ap["TotalReadoutTime"],pa["TotalReadoutTime"],rtol=.005),
               "AP/PA readout times differ")
    for meta in (ap,pa) if pa else (ap,):
        readout = float(meta["TotalReadoutTime"])
        ensure(0 < readout < 1,"Invalid readout time")
        if "EffectiveEchoSpacing" in meta:
            ensure(np.isclose(float(meta["EffectiveEchoSpacing"])*(a.shape[1]-1),readout,rtol=.005),
                   "Echo spacing and readout time differ")
    bv = np.loadtxt(x.bval).reshape(-1)
    vec = np.loadtxt(x.bvec)
    b0 = bv<=50
    ensure(len(bv)==a.shape[3] and np.all(bv>=0) and b0.any() and
           (~b0).sum()>=6 and np.all(np.abs(bv[~b0]-1000)<100),"Expected b0 and one b1000 shell")
    ensure(vec.shape==(3,len(bv)) and np.allclose(np.linalg.norm(vec,axis=0),~b0,atol=.01),
           "Invalid b-vectors")
    from bids_dwi_select import _check_rank
    _check_rank(vec[:,~b0],"b1000")
    info = dict(shape=list(a.shape),reverse_shape=list(b.shape) if b is not None else None,b0_count=int(b0.sum()),
                gradients=int((~b0).sum()),readout_seconds=float(ap["TotalReadoutTime"]),
                noddi="unavailable: single shell",bedpost_model=1)
    return x,info


def tbss_six(out,assets):
    """Use the six actual DTI maps through the same FNIT TBSS primitives.

    The multishell TorchTBSS entry requires three extra NODDI maps. Single
    shell processing uses the individual public operators without dummy maps.
    """
    from fnit.applywarp import TorchApplyWarp
    from fnit.flirt import TorchFLIRT
    from fnit.fnirt import TorchFNIRT
    from fnit.dmri_pipeline.tbss import TBSSConfig, TBSSResult, preprocess_fa
    reference = nb.load(assets/"FMRIB58_FA_1mm.nii.gz")
    skeleton = nb.load(assets/"FMRIB58_FA-skeleton_1mm.nii.gz")
    ensure(skeleton.shape==reference.shape and np.allclose(skeleton.affine,reference.affine,atol=1e-5),
           "Inconsistent FA reference and skeleton")
    cfg = TBSSConfig(cuda_masks=True,oxford_roi=True)
    raw_maps = {k:nb.load(out/"native"/f"dti_{k}.nii.gz") for k in PARAMS}
    fa,weight = preprocess_fa(raw_maps["FA"],cuda_masks_device=D,oxford_roi=True)
    reference = write(tensor(reference),reference)
    weight_float = write(tensor(weight),weight)
    linear = TorchFLIRT(device=D)(fa,reference,inweight=weight_float)
    nonlinear = TorchFNIRT(device=D,config=cfg.fnirt)(
        fa,reference,np.asarray(linear.moving_to_fixed_world,dtype=np.float64))
    plan = TorchApplyWarp(device=D).prepare(fa,reference,warp=nonlinear.coefficient_image,
                                            interpolation="trilinear",warp_convention="relative")
    standard,projected = {},{}
    for name,img in raw_maps.items():
        source = fa if name=="FA" else img
        warped = plan.apply(source,reference=reference,output_dtype="float").image
        x = tensor(warped)
        if x.ndim==4 and x.shape[-1]==1:
            x = x[...,0]
        ensure(x.shape==reference.shape and torch.isfinite(x).all(),f"Invalid {name} in MNI")
        if name=="FA":
            valid = (x!=0) & (tensor(reference)!=0)
            x = x * valid
            mask = (tensor(skeleton)>=cfg.skeleton_threshold) & valid
            ensure(mask.any(),"Empty skeleton")
        standard[name] = write(x,reference)
        projected[name] = write(x*mask,reference)
    report = dict(device=D,tf32=True,protocol="single-shell DTI",maps=list(PARAMS),
                  skeleton_threshold=cfg.skeleton_threshold,skeleton_voxels=int(mask.sum()),
                  flirt=linear.qc,fnirt=nonlinear.qc,noddi=False)
    r = TBSSResult(standard,projected,linear.matrix,nonlinear.coefficient_image,
                   nonlinear.nonlinear_jacobian,fa,weight,report)
    r.save(out/"registration",overwrite=True)
    write(mask.float(),reference,out/"registration/skeleton_mask.nii.gz")
    return r


def register(out,assets):
    r=tbss_six(out,assets)
    ref=assets/'FMRIB58_FA_1mm.nii.gz'
    labels=nb.load(assets/'JHU-ICBM-labels-1mm.nii.gz')
    ensure(np.allclose(labels.affine,nb.load(ref).affine,atol=.001),'JHU grid mismatch')
    source=tensor(labels)
    region=source.long()
    ensure(torch.equal(region,source),'non-integer JHU labels')
    if region.max()==50:
        # Match the 48 Oxford labels verified against the BIP 1.9.2 voxel payload.
        region[region==45]=33
        region[region==46]=34
        region[region>46]-=2
    ensure(region.max()==48 and region.min()==0,'unexpected JHU labels')
    atlas_hash=hashlib.sha256(region.byte().cpu().numpy().tobytes()).hexdigest()
    ensure(atlas_hash=='99ba6fe3839e9ab63edb883f8454393c83e7e259cfd568caae54a61b105a3ef9','Oxford JHU-48 voxel hash mismatch')
    mapping=bindings(assets);idps={};counts={}
    for k in PARAMS:
        y=tensor(r.skeleton_maps[k])
        ensure(torch.isfinite(y).all() and (y!=0).any(),'invalid skeleton map '+k)
        ok=(y!=0)&(region>0)
        ids=region[ok]
        n=torch.bincount(ids,minlength=49)
        sums=torch.bincount(ids,weights=y[ok].double(),minlength=49)
        means=(sums/n.clamp_min(1)).tolist();counts[k]=n.tolist()
        for j in range(1,49):
            if counts[k][j]:idps[mapping[k,str(j)]]=means[j]
    save(out/'jhu_voxel_counts.json',counts)
    return dict(idps=idps,finite_jhu=len(idps))

def bedpost(out):
    """Fit three fibre populations per voxel using the single-shell model."""
    from fnit.bedpostx import FNIT_bedpostx
    folder = out / 'bedpost_input'
    folder.mkdir(exist_ok=True)
    for target, source in {
        'data.nii.gz': out / 'eddy/data.nii.gz',
        'nodif_brain_mask.nii.gz': out / 'eddy/nodif_brain_mask.nii.gz',
        'bvals': out / 'bids_input/AP.bval',
        'bvecs': out / 'bids_input/AP.bvec',
    }.items():
        path = folder / target
        if not path.exists():
            path.symlink_to(source)
        ensure(source.is_file() and path.samefile(source), f'wrong input {path}')
    config = dict(nfibres=3, model=1, burnin=3000, njumps=1250, sample_every=25,
                  ard_weight=1., chunk_size=8192, seed=8665904, cuda_summary=True)
    result = FNIT_bedpostx(device=D, threads=2, **config)(
        subject_dir=folder, output_dir=out/'bedpostX', overwrite=True)
    ensure(result.nsamples == 50 and result.nvoxels > 0, 'invalid BEDPOSTX samples')
    return dict(config=config, nvoxels=result.nvoxels, nsamples=result.nsamples)


@torch.no_grad()
def tracts(out, assets, ids):
    """Use all original UKB AutoPtx volume protocols on FNIT diffusion posteriors."""
    from fnit.probtrackx import FNIT_probtrackx2
    from fnit.applywarp import TorchApplyWarp
    ensure((out/'bedpost.done.json').is_file(), 'missing BEDPOSTX receipt')
    folder = out/'autoPtx'
    folder.mkdir(exist_ok=True)
    mapping = bindings(assets)
    items = protocols(assets, mapping)
    lookup = map_protocols(out, folder, items)
    tracker = FNIT_probtrackx2(device=D, nsteps=2000, steplength=.5, sampvox=.5, batch_size=16384)
    tracker._load_samples(out/'bedpostX')
    reference = nb.load(assets/'FMRIB58_FA_1mm.nii.gz')
    warp = nb.load(out/'registration/dti_FA_to_MNI_warp.nii.gz')
    plan = TorchApplyWarp(device=D).prepare(
        tracker._reference, reference, warp=warp, interpolation='trilinear',
        warp_convention='relative')
    maps = {k:tensor(out/'registration/standard'/(k+'.nii.gz')) for k in PARAMS}
    ensure(all(torch.isfinite(x).all() for x in maps.values()), 'nonfinite MNI maps')
    fields, missing = {}, []
    # Fix each seed by protocol order and write a receipt after each run.
    for ix, (name, (nsamples, invert, files)) in enumerate(items.items()):
        dest = folder/name
        dest.mkdir(exist_ok=True)
        receipt = dest/'track.done.json'
        if receipt.is_file():
            record = json.loads(receipt.read_text())
        else:
            started = monotonic()
            print('TRACK', name, nsamples, invert, flush=True)
            masks = {k:lookup[v] for k,v in files.items()}
            totals = []
            for repeat in range(1+int(invert)):
                density, data = track(tracker, masks, nsamples, bool(repeat), 1977+2*ix+repeat)
                combined = density if not repeat else combined+density
                totals.append(data)
            n = sum(x['waytotal'] for x in totals)
            record = dict(tract=name, runs=totals, waytotal=n, idps={})
            if n:
                native = write(combined.float()/n, tracker._reference, dest/'tractsNorm_dwi.nii.gz')
                warped = plan.apply(native, reference=reference).image
                nb.save(warped, dest/'tractsNorm.nii.gz')
                record['idps'], record['p99'] = weighted_means(name, tensor(warped), reference, maps, mapping)
            record['seconds'] = monotonic()-started
            save(receipt, record)
            print('TRACKED', name, n, len(record['idps']), record['seconds'], flush=True)
        fields.update(record['idps'])
        if not record['idps']:
            missing.append(name)
        save(out/'idps.json', dict(ids, **fields))
    return dict(idps=fields, no_density=missing, tract_count=len(items),
                protocol='FNIT CUDA native diffusion grid + TBSS warp to 1 mm',
                loopcheck=False)



def main():
    from fnit.dmri_pipeline.bids import stage_bids_dwi
    import fnit
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("session","out","assets"):
        p.add_argument("--"+key,type=Path,required=True)
    p.add_argument("--anat",type=Path)
    p.add_argument("--stage",choices=("check","core","alignment","extended","bedpost","tracts"),default="core")
    args=p.parse_args()
    session,out,assets=args.session.resolve(),args.out.resolve(),args.assets.resolve()
    ensure(session!=out and session not in out.parents,"Output must be outside the BIDS session")
    ensure(torch.cuda.is_available(),"CUDA required")
    torch.cuda.set_device(0)
    torch.cuda.set_per_process_memory_fraction(min(1.,min(18_000_000_000,int(os.environ.get('FNIT_DWI_MAX_BYTES','18000000000')))/torch.cuda.get_device_properties(0).total_memory))
    torch.backends.cuda.matmul.allow_tf32=True
    torch.backends.cudnn.allow_tf32=True
    torch.manual_seed(12345)
    torch.set_num_threads(2)
    x,details=inputs(session)
    bindings(assets)
    source=dict(profile='v11-bip8-raw3-oxford-roi',session=str(session),fnit_path=str(fnit.__file__),subject=session.parent.name,
                gpu=torch.cuda.get_device_name(0),
                acquisition=re.search(r"_acq-(DTI(?:64)?)_",x.image.name).group(1),**details,
                source=[[str(f),f.stat().st_size,f.stat().st_mtime_ns] for f in [x.image,x.bval,x.bvec,x.reverse] if f],
                source_json=[x.metadata,x.reverse_metadata],max_memory_bytes=18000000000)
    out.mkdir(exist_ok=True,parents=True)
    marker=out/"source.json"
    if marker.exists():
        ensure(json.loads(marker.read_text())==source,"Input, software, device or protocol changed")
    else:
        ensure(not (out/"idps.json").exists() and not list(out.glob("*.done.json")),"Output already in use")
        save(marker,source)
    raw=out/"bids_input"
    stage_bids_dwi(x,raw,overwrite=True)
    print("FNIT single-shell DTI",details,flush=True)
    if args.stage=="check":
        return

    def step(name,run):
        target=out/(name+".done.json")
        if target.exists():
            return json.loads(target.read_text())["data"]
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        start=time.monotonic()
        print("BEGIN",name,flush=True)
        data=run()
        torch.cuda.synchronize()
        record=dict(step=name,seconds=time.monotonic()-start,peak_bytes=torch.cuda.max_memory_allocated(),budget_bytes=min(18000000000,int(os.environ.get('FNIT_DWI_MAX_BYTES','18000000000'))),
                    device=D,data=data)
        save(target,record)
        print("END",name,record["seconds"],record["peak_bytes"],flush=True)
        return data

    path=out/"idps.json"
    ids=json.loads(path.read_text()) if path.exists() else {}
    if args.stage=="core":
        idx=step("topup",lambda:estimate_topup(raw,out))["AP"]["selected"] if x.reverse else None
        ids.update(step("eddy",lambda:fit_eddy(raw,out,assets,idx,single_shell=True))["motion"])
        save(path,ids)
        step("dtifit",lambda:fit_native(raw,out,False))
        ids.update(step("tbss",lambda:register(out,assets))["idps"])
    elif args.stage=="alignment":
        ensure((out/"topup.done.json").is_file() and args.anat,"Complete TOPUP and supply --anat")
        record=step("alignment",lambda:alignment(out,args.anat.resolve()))
        ensure(record["anat"]==str(args.anat.resolve()),"Anatomical input changed")
        ids.update(record["idps"])
    else:
        ensure((out/"tbss.done.json").is_file(),"Run --stage core first")
        if args.stage!="tracts":
            step("bedpost",lambda:bedpost(out))
        if args.stage!="bedpost":
            ids.update(step("autoptx",lambda:tracts(out,assets,ids))["idps"])
    save(path,ids)
    print("DTI FINISHED",args.stage,len(ids),flush=True)


if __name__=="__main__":
    main()

