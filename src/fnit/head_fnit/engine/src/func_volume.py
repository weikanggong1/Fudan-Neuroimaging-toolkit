"""GRE SDC, FNIT BBR, motion composition, ICA-AROMA, MNI projection and networks."""
import measurement_schema as ms
import math
import time
import nibabel as nb
import numpy as np
import torch
import torch.nn.functional as F
from fnit.fmri.bbr import register_bbr
from fnit._world_resampling import resample_world_image
from func import D, put, check, grid, imginfo, one, reads
from func_idps import series_scores,voxel_motion,networks,confounds
from func_ica import aroma, denoise, highpass, pica

def ntensor(image):
    return torch.as_tensor(image.get_fdata(dtype=np.float32,caching='unchanged'),device=D)

def save(data,ref,path):
    a=data.detach().cpu().numpy()
    header=ref.header.copy()
    header.set_data_dtype(a.dtype)
    header.set_slope_inter(1.,0.)
    image=nb.Nifti1Image(a,ref.affine,header)
    nb.save(image,path)
    return image

def sample(source,ref,pull,**kw):
    return resample_world_image(source,ref,pull,device=D,batch_size=6,**kw)

def smooth(data,sigma):
    """Separable masked-image Gaussian, sigma in voxels. Last axis represents frames."""
    filters=[]
    for i,s in enumerate(sigma):
        r=math.ceil(3*s)
        w=torch.arange(-r,r+1,dtype=data.dtype,device=D)
        w=torch.exp(-.5*(w/s).square())
        dims=[1,1,1,1,1]
        dims[2+i]=-1
        filters.append((w/w.sum()).reshape(dims))
    sm=torch.empty_like(data)
    for start in range(0,data.shape[-1],12):
        x=data[...,start:start+12].movedim(-1,0).unsqueeze(1).contiguous()
        for kernel in filters:
            x=F.conv3d(x,kernel,padding='same')
        sm[...,start:start+12]=x[:,0].movedim(0,-1)
    return sm

def topup_proxy(args,fb,sb,meta):
    """Use calibrated opposite-PE b0 field. No unverified scanner phase conversion."""
    from fnit.flirt.core import TorchFLIRT
    from fnit.applywarp import TorchApplyWarp
    from gre_regions import axes
    d=args.out.parent/'dwi/topup'
    if not (d.parent/'topup.done.json').is_file():raise ValueError('Need valid GRE in Hz or completed matching FNIT TOPUP')
    field=nb.load(d/'fieldmap_fout.nii.gz')
    b0=nb.load(d/'topup_ref.nii.gz')
    check(grid(field,b0) and b0.ndim==field.ndim==3,'Invalid TOPUP grids')
    header=axes(sb)@np.linalg.inv(sb.affine)@b0.affine@np.linalg.inv(axes(b0))
    reg=TorchFLIRT(device='cuda:0',execution='cuda_fast',dof=6,cost='normmi',angular_search=False,memory_budget_gb=5)
    fit=reg(b0,sb,init=header)
    correction=fit.matrix@np.linalg.inv(header)
    center=axes(sb)@np.r_[(np.array(sb.shape)-1)/2,1]
    displacement=float(np.linalg.norm(((correction-np.eye(4))@center)[:3]))
    angle=float(np.degrees(np.arccos(np.clip((np.trace(correction[:3,:3])-1)/2,-1.,1.))))
    print('b0 alignment',displacement,angle,flush=True)
    check(displacement<15 and angle<12,'Implausible b0 to BOLD alignment')
    np.savetxt(args.out/'b0_to_bold.mat',fit.matrix)
    sampler=TorchApplyWarp(device='cuda:0')
    def transfer(im):return ntensor(sampler(im,sb,premat=fit.matrix,interpolation='trilinear').image)
    hz=transfer(field)
    m=transfer(b0)
    j=imginfo(fb)
    pe=j['PhaseEncodingDirection']
    axis='ijk'.index(pe[0]);readout=float(j['TotalReadoutTime'])
    check(0<readout<1 and abs(float(j['EffectiveEchoSpacing'])*(sb.shape[axis]-1)-readout)<1e-5,'BOLD readout mismatch')
    check(torch.isfinite(hz).all() and hz.std()>0 and m.max()>0,'TOPUP field')
    shift=hz*readout*(-1 if pe.endswith('-') else 1)
    p95=float(shift[m>.15*m.quantile(.98)].abs().quantile(.95))
    check(p95<10,'Check field sign, units, alignment')
    delta=shift[...,None]*torch.as_tensor(sb.affine[:3,axis],device=D,dtype=torch.float32)
    save(shift,sb,args.out/'topup_shift_vox.nii.gz')
    save(hz,sb,args.out/'b0_Hz_to_bold.nii.gz')
    save(m,sb,args.out/'b0_to_bold.nii.gz')
    meta.update(sdc='FNIT opposite-PE b0 TOPUP field in Hz with 6-DOF transfer',pe=pe,readout_s=readout,
                center_shift_mm=displacement,rotation_deg=angle,topup_p95=p95,reference='motion-corrected 20-frame mean when no acquired SBRef',
                sdc_review='Review transferred field and scan-to-scan head motion.')
    return nb.Nifti1Image(delta.cpu().numpy(),sb.affine),shift


def gre(args,fb,sb,meta):
    if not any((args.session/'fmap').glob('*_acq-bold_fieldmap.nii.gz')):
        return topup_proxy(args,fb,sb,meta)
    hz=one(args.session/'fmap','*_acq-bold_fieldmap.nii.gz')
    mag=one(args.session/'fmap','*_acq-bold_magnitude.nii.gz')
    info=imginfo(hz)
    targets=info.get('IntendedFor',[])
    targets=[targets] if isinstance(targets,str) else targets
    check(info['Units']=='Hz' and (not targets or any(t.endswith(fb.name) for t in targets)), 'GRE field units or IntendedFor')
    check(grid(nb.load(hz),nb.load(mag)), 'Field/magnitude mismatch')
    f,m=reads(hz),reads(mag)
    check(f.ndim==m.ndim==3 and torch.isfinite(f).all() and torch.isfinite(m).all(),'Invalid GRE data')
    # Magnitude-weighted local field averaging suppresses phase noise in dropout regions.
    peak=m.quantile(.98)
    check(peak>0,'Empty GRE magnitude')
    w=(m/peak).clamp(0,1)*(m>.12*peak)
    numden=smooth(torch.stack((f*w,w),dim=-1),(.8,.8,.8))
    filtered=torch.where(numden[...,1]>.04,numden[...,0]/numden[...,1].clamp_min(.04),0.)
    fmap=nb.Nifti1Image(filtered.cpu().numpy(),nb.load(hz).affine)
    if not grid(fmap,sb):
        filtered=ntensor(sample(fmap,sb,np.eye(4)))
    j=imginfo(fb)
    pe=j['PhaseEncodingDirection']
    check(pe in ['i','j','k','i-','j-','k-'],'PE direction')
    axis='ijk'.index(pe[0])
    ees=float(j['EffectiveEchoSpacing'])
    check(ees>0 and np.isclose(ees*(sb.shape[axis]-1),j['TotalReadoutTime'],rtol=.01),'Inconsistent BIDS readout')
    shift=filtered*ees*sb.shape[axis]*(-1 if pe.endswith('-') else 1)
    delta=shift[...,None]*torch.as_tensor(sb.affine[:3,axis],device=D,dtype=torch.float32)
    save(shift,sb,args.out/'gre_shift_vox.nii.gz')
    meta.update(sdc='GRE Hz, magnitude-weighted smoothing, scanner geometry, PE pull before BBR',
                pe=pe,ees_s=ees,readout_s=float(j['TotalReadoutTime']),fieldmap=hz.name,
                sdc_review='Verify field scaling, polarity and residual displacement visually. No joint BBR/fieldmap fit.')
    return nb.Nifti1Image(delta.cpu().numpy(),sb.affine),shift

def motion_pull(sb,path):
    zoom=sb.header.get_zooms()[:3]
    v=np.diag([*zoom,1.]).astype(float)
    if np.linalg.det(sb.affine[:3,:3])>0:
        v[0,0]*=-1
        v[0,3]=(sb.shape[0]-1)*zoom[0]
    v=torch.as_tensor(v,device=D)
    aff=torch.as_tensor(sb.affine,device=D,dtype=torch.float64)
    mats=torch.as_tensor(np.load(path),device=D,dtype=torch.float64)
    vox=torch.linalg.inv(v)@torch.linalg.inv(mats)@v
    return vox,(aff@vox@torch.linalg.inv(aff)).cpu().numpy()

def remove_nuisance(out,anat,sb,world,mask,clean):
    """Estimate WM and CSF signals on the unwarped native EPI grid after ICA and HP."""
    from fnit.head_regress import regress, save_design
    from func_nuisance import digest
    paths=[anat/'T1_brain_pve_2.nii.gz',anat/'T1_brain_pve_0.nii.gz']
    brain=nb.load(anat/'T1_brain.nii.gz')
    probabilities=[]
    for path in paths:
        tissue=nb.load(path)
        check(tissue.ndim==3 and grid(tissue,brain),'Tissue probability map differs from T1 grid')
        # BBR maps an output EPI world point to its input T1 world point.
        probability=ntensor(sample(tissue,sb,world,interpolation='linear'))
        probabilities.append(probability[mask])
    adjusted,design,report=regress(clean,None,*probabilities,np.loadtxt(out/'motion.par'))
    report.update(stage='After non-aggressive ICA-AROMA and highpass, before spatial projection',
                  tissue_projection='T1 to unwarped EPI, linear interpolation with BBR',
                  sources={p.name:digest(p) for p in paths+[out/'motion.par',out/'func2t1_world.mat',
                                                           out/'func_mask.nii.gz']})
    save_design(out,design,report)
    return adjusted


def volume(args,fb,fs,nbold,sb,tr):
    out,anat,assets=args.out,args.anat,args.assets
    meta=dict(n_volumes=nbold.shape[3],tr_s=tr,seconds_per_step={})
    last=time.perf_counter()
    def mark(name):
        nonlocal last
        torch.cuda.synchronize(D)
        now=time.perf_counter()
        meta['seconds_per_step'][name]=round(now-last,3)
        last=now
        print(name,meta['seconds_per_step'][name],flush=True)
    ref=assets/'MNI152_T1_2mm_brain.nii.gz'
    pull=anat/'T1_to_MNI_pullras_2mm.nii.gz'
    skip_sdc=(args.session/'func/omit_sdc.json').is_file()
    if skip_sdc:
        warp=None;shift=None;meta['sdc']='Not applied. No reliable field map.'
    else:warp,shift=gre(args,fb,sb,meta)
    unwarped=sample(sb,sb,np.eye(4),pre_affine_pull_ras=warp,interpolation='spline')
    epi=out/'sbref_unwarped.nii.gz'
    nb.save(unwarped,epi)
    mark('no_SDC' if skip_sdc else 'TOPUP_SDC' if 'TOPUP' in meta.get('sdc','') else 'GRE_SDC')
    reg=register_bbr(str(epi),str(anat/'T1_brain.nii.gz'),str(anat/'wmseg.nii.gz'),device=D,
                     grid_search=True,execution='cuda_fast',candidate_batch_size=64)
    reg.save(output=out/'func2t1.nii.gz',omat=out/'func2t1.mat')
    world=reg.moving_to_fixed_world
    np.savetxt(out/'func2t1_world.mat',world,fmt='%.12g')
    inv=np.linalg.inv(world)
    tmask=sample(anat/'T1_mask.nii.gz',sb,world,interpolation='nearest')
    mask=ntensor(tmask)>.5
    check(mask.any() and (skip_sdc or (torch.isfinite(shift[mask]).all() and shift[mask].std()>0)),'No fieldmap support')
    meta.update(bbr_initial_cost=float(reg.initial_cost),bbr_final_cost=float(reg.final_cost),
                bbr_boundary_points=int(reg.boundary_points),abs_shift_voxels_p95=None if skip_sdc else shift[mask].abs().quantile(.95).item())
    mark('BBR')
    vox,motion=motion_pull(sb,out/'motion_mats.npy')
    aligned=sample(nbold,sb,np.eye(4),pre_affine_pull_ras=warp,interpolation='spline',motion_pull_world=motion)
    data=ntensor(aligned)
    del aligned
    mask&=data.std(dim=3)>0
    check(mask.any() and torch.isfinite(data).all(),'EPI mask or signal invalid')
    from fnit.feat.feat_scaling import feat_scaling
    stats,bet,strict=feat_scaling(data,sb.affine)
    save(bet.byte(),sb,out/'feat_bet_mask.nii.gz')
    save(strict.byte(),sb,out/'feat_strict_mask.nii.gz')
    put(out/'feat_scaling.json',stats)
    data[~mask]=0
    scale=stats['multiplier']
    data*=scale
    meta.update(mask_voxels=int(mask.sum()),intensity_scale=float(scale),scaling=stats)
    save(mask.byte(),sb,out/'func_mask.nii.gz')
    # Keep the normalized time series available for independent auditing.
    save(data,nbold,out/'scaled.nii.gz')
    ids=voxel_motion(vox,mask)
    j=imginfo(fb)
    if 'EchoTime' in j:
        ids['echo_time_ms']=1000*float(j['EchoTime'])
    ids.update(series_scores(highpass(data[mask],tr),False))
    mark('resample_motion_and_SDC')
    sigma=[2.5479654/float(v) for v in sb.header.get_zooms()[:3]]
    sm=smooth(data,sigma)
    mix,spec,image,ica=pica(sm,mask,out/'ica',sb)
    del sm
    mark('PICA')
    ic_mni=sample(image,ref,inv,pre_affine_pull_ras=pull,interpolation='linear')
    noise,bad=aroma(mix,spec,ic_mni,tr,out/'motion.par',assets,out/'ica')
    del ic_mni,image
    check(len(bad)<mix.shape[1],'ICA-AROMA rejects all components. Review field and registration.')
    clean=highpass(denoise(data[mask],mix,noise),tr)
    meta.update(ica=ica,aroma_motion_ics=bad,aroma_mode='nonaggr',ica_fwhm_mm=6.,hp_sigma_s=50.)
    mark('AROMA_highpass')
    return finish_volume(args,nbold,sb,world,data,mask,clean,ids,meta,mark)


def finish_volume(args,nbold,sb,world,data,mask,clean,ids,meta,mark):
    """Run the common post-ICA path before either volume or surface projection."""
    from func_nuisance import volume_binding
    out=args.out
    ref=args.assets/'MNI152_T1_2mm_brain.nii.gz'
    pull=args.anat/'T1_to_MNI_pullras_2mm.nii.gz'
    inv=np.linalg.inv(world)
    def to_mni(img,interp='linear',mask=None):
        return sample(img,ref,inv,pre_affine_pull_ras=pull,interpolation=interp,output_mask=mask)
    clean=remove_nuisance(out,args.anat,sb,world,mask,clean)
    ids.update(series_scores(clean,True))
    confounds(out,clean)
    meta.update(median_temporal_snr=1./ids[ms.key(861)],median_temporal_snr_before=1./ids[ms.key(860)])
    data[mask]=clean
    data[~mask]=0
    cleanimg=save(data,nbold,out/'clean_native.nii.gz')
    del data,clean
    mark('WM_CSF_12motion')
    mni=to_mni(cleanimg,'spline',ref)
    mni_path=out/'clean_mni.nii.gz'
    nb.save(mni,mni_path)
    del mni
    meta["nuisance"]=volume_binding(out)
    cov=ntensor(to_mni(out/'func_mask.nii.gz','nearest'))>.5
    std=reads(ref)>0
    meta['mni_mask_coverage']=float((std&cov).sum()/std.sum())
    save(cov.byte(),nb.load(ref),out/'func_mask_mni.nii.gz')
    mark('MNI')
    meta['networks']=networks(args,mni_path,False,meta['tr_s'])
    mark('UKB_networks')
    return ids,meta
