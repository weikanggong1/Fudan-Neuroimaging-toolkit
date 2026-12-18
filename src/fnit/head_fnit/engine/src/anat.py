"""HEAD T1/FLAIR/T2 structural preprocessing from BIDS using FNIT CUDA."""
import measurement_schema as ms
import argparse, csv, gc, json, os, time
from pathlib import Path

import nibabel as nb
import numpy as np
import torch
import torch.nn.functional as F
from fnit.fast import TorchFAST
from fnit.flirt.standalone import run_flirt
from t1_fit import templates, fit_t1, spline
from fnit.applywarp import TorchApplyWarp
from fnit.synthstrip import SynthStrip
from fnit.synthseg_parc.postprocess import largest_connected_component as largest

dev = "cuda:0"
def get_tensor(im):
    return torch.as_tensor(np.ascontiguousarray(np.asanyarray(im.dataobj),dtype=np.float32),device=dev)
def put(x,ref,dest):
    if not x.is_cuda or not bool(x.isfinite().all()):raise ValueError("invalid CUDA product "+str(dest))
    im=nb.Nifti1Image(x.detach().cpu().numpy(),ref.affine)
    im.header.set_xyzt_units("mm")
    im.set_qform(ref.affine,1); im.set_sform(ref.affine,1)
    nb.save(im,dest); return im
def dump(path,d):
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(d,indent=2,allow_nan=False,default=str)+'\n')
    tmp.replace(path)
def single(p,pat):
    paths=list((p/'anat').glob(pat))
    if len(paths)!=1:raise ValueError(f"{pat} expects exactly 1 match, got {len(paths)}")
    return paths[0]
def to_iso(path,out):
    im=nb.load(path)
    if im.ndim!=3 or not (im.header["qform_code"] or im.header["sform_code"]):raise ValueError('Missing NIfTI geometry')
    # Permute and flip for RAS. The filters and interpolation run on CUDA.
    im=nb.as_closest_canonical(im)
    s=nb.affines.voxel_sizes(im.affine)
    shape=tuple(np.ceil(np.round(s*np.array(im.shape),4)).astype(int))
    target=nb.affines.rescale_affine(im.affine,im.shape,[1.,1.,1.],shape)
    # Preserve the physical midpoint (also for an even-to-odd grid).
    target[:3,3]=nb.affines.apply_affine(im.affine,(np.array(im.shape)-1)/2)-target[:3,:3]@((np.array(shape)-1)/2)
    x=get_tensor(im)
    if not torch.isfinite(x).all():raise ValueError("Invalid intensity values")
    # Anti-alias along each original axis before resampling to 1 mm.
    for i,spacing in enumerate(s):
        if spacing>=.9999:continue
        sig=float(np.sqrt((1/spacing)**2-1.)/np.sqrt(8*np.log(2)))
        r=int(4*sig+.5)
        pos=torch.arange(-r,r+1,device=dev,dtype=x.dtype)
        w=torch.softmax(-.5*(pos/sig).square(),dim=0)
        y=x.movedim(i,-1).contiguous()
        flat=y.view(-1,1,y.shape[-1])
        for chunk in flat.split(4096):
            chunk.copy_(F.conv1d(F.pad(chunk,(r,r),mode='replicate'),w[None,None]))
        x=y.movedim(-1,i)
        del y,flat,chunk
    m=torch.tensor(np.linalg.inv(im.affine)@target,device=dev,dtype=x.dtype)
    dst=torch.empty(shape,dtype=x.dtype,device=dev)
    scale=2./(torch.tensor(x.shape,device=dev)-1)
    axes=[torch.arange(n,dtype=x.dtype,device=dev) for n in shape]
    for start in range(0,shape[0],12):
        u,v,w=torch.meshgrid(axes[0][start:start+12],axes[1],axes[2],indexing='ij')
        ijk=u[...,None]*m[:3,0]+v[...,None]*m[:3,1]+w[...,None]*m[:3,2]+m[:3,3]
        dst[start:start+12]=F.grid_sample(x[None,None],(ijk*scale-1).flip(-1)[None],mode='bilinear',padding_mode='border',align_corners=True)[0,0]
    return put(dst.clamp_min_(0),nb.Nifti1Image(np.empty((1,1,1),'u1'),target),out)
def synthstrip(im,assets):
    # FNIT model, CUDA-only LIA padding, intensity normalization and components.
    if nb.aff2axcodes(im.affine)!=('R','A','S'):raise ValueError('expected RAS 1 mm')
    x=get_tensor(im).permute(0,2,1).flip((0,1))
    shape=[int(max(192,((n+63)//64)*64)) for n in x.shape]
    if max(shape)>320:raise ValueError("Check T1 coverage before SynthStrip")
    roi=tuple(slice((s-n)//2,(s-n)//2+n) for s,n in zip(shape,x.shape))
    val=x.new_zeros(shape);val[roi]=x;val-=val.min()
    high=val.flatten().kthvalue(int(.99*val.numel())).values
    if high<=0:raise ValueError("Empty anatomical image")
    val.div_(high).clamp_(0,1)
    model=SynthStrip(weights=assets/'synthstrip.1.pt',device=dev,configure_precision=False).model
    if not next(model.parameters()).is_cuda:raise RuntimeError("SynthStrip model not on CUDA")
    # Respect the FNIT FP32 cuDNN policy for this network.
    with torch.inference_mode(),torch.backends.cudnn.flags(enabled=True,allow_tf32=False,deterministic=True):
        pred=model(val[None,None])[0,0][roi]
        seed=largest((pred<1).flip((0,1)).permute(0,2,1).contiguous())
        outside=largest(F.pad(~seed,(1,1,1,1,1,1),value=True))
        mask=~outside[1:-1,1:-1,1:-1]
    return mask
def clean():
    gc.collect();torch.cuda.empty_cache()

def noise_scores(raw,segmentation):
    idps={}
    means=[]
    for c in [2,3]:
        eroded=F.max_pool3d((segmentation!=c).float()[None,None],3,1,1)[0,0]==0
        if eroded.any():means.append(float(raw[eroded].double().mean()))
    if len(means)==2:
        grey,white=means;denom=int(round((grey+white)/2));contrast=int(round(white-grey))
        noise=raw[(raw>.001)&(raw<int(round(denom/10)))]
        if noise.numel()>1 and denom>0:
            sd=float(noise.double().std());idps[ms.key(851)]=sd/denom
            if contrast>0:idps[ms.key(852)]=sd/contrast
    return idps

def core(session,out,assets):
    start=time.monotonic();qc={'GDC':False,'device':dev,'steps':{},'working_mm':1}
    def mark(key):
        torch.cuda.synchronize()
        when=time.monotonic()
        qc['steps'][key]={'elapsed_s':when-start,'peak_GB':torch.cuda.max_memory_allocated()/1e9}
        print(key, qc['steps'][key],flush=True);dump(out/'progress.json',qc)
    def path(k):return out/(k+'.nii.gz')
    T=to_iso(single(session,'*_acq-wholebrain_T1w.nii.gz'),path('T1_iso'))
    mark('grid')
    initial=synthstrip(T,assets)
    bet=put(get_tensor(T)*initial,T,path('T1_initial_brain'))
    put(initial.byte(),T,path('T1_initial_mask'));clean();mark('synthstrip')
    checked=templates(assets)
    M,Mb,_,_,_=checked
    reg=run_flirt(bet,Mb,device=dev,dof=12,cost='corratio',execution='cuda_fast',
                  omat=out/'T1_to_MNI_linear.mat',output=path('T1_brain_linear'),memory_budget_gb=10,overwrite=True)
    qc['T1_linear']=reg.qc
    linear=reg.matrix.copy()
    del reg
    clean();mark('flirt')
    forward,inv,mask,pull,fit=fit_t1(T,linear,out,assets,verified=checked)
    qc['FNIRT_mask_dilated']=True
    qc['fnirt']=dict(resolution_mm=1,steps_s=fit['steps_s'],jac_min=fit['jac_min'],jac_max=fit['jac_max'],
                     jac_nonpositive=fit['jac_nonpositive'],estimator=fit['estimator'],details='fit_1mm.json')
    qc['inverse_warp']=fit['inverse_warp']
    idps={ms.key(850):fit['jac_mse']}
    dump(out/'idps.json',idps)
    del forward
    clean();mark('fnirt')
    sample=TorchApplyWarp(device=dev)
    dice=float(2*(mask&initial).sum()/(mask.sum()+initial.sum()))
    qc['initial_vs_inverse_mask_dice']=dice
    if dice<.67:raise RuntimeError('Check FLIRT/FNIRT and mask alignment')
    put(mask.byte(),T,path('T1_mask'))
    brain=put(get_tensor(T)*mask,T,path('T1_brain_pre'));clean();mark('invwarp')
    fast=TorchFAST(device=dev)
    result=fast(brain)
    for suffix,image in [('pve_0',result.pve_csf),('pve_1',result.pve_gm),('pve_2',result.pve_wm),
                         ('pveseg',result.pve_segmentation),('bias',result.bias_field)]:
        nb.save(image,path('T1_brain_'+suffix))
    gm=get_tensor(result.pve_gm);wm=get_tensor(result.pve_wm)
    segmentation=get_tensor(result.pve_segmentation)
    bias=get_tensor(result.bias_field);bias=torch.where(bias>.001,bias,torch.ones_like(bias))
    raw=get_tensor(T)
    unbiased=raw/bias
    put(unbiased,T,path('T1'))
    ready=put(unbiased*mask,T,path('T1_brain'))
    put(((wm>=.5)&mask).byte(),T,path('wmseg'))
    nb.save(spline(ready,M,pull),path('T1_brain_to_MNI'))
    qc['PVE_mm3']={key:float(vol.double().sum()) for key,vol in [('CSF',get_tensor(result.pve_csf)),('GM',gm),('WM',wm)]}
    idps.update(noise_scores(raw,segmentation))
    dump(out/'idps.json',idps);clean();mark('fast')
    for k in ('FLAIR','T2w'):
        if not any((session/'anat').glob('*_'+k+'.nii.gz')):
            qc[k+'_status']='not acquired';continue
        iso=to_iso(single(session,'*_'+k+'.nii.gz'),path(k+'_iso'))
        rl=run_flirt(iso,T,device=dev,dof=6,cost='normmi',execution='cuda_fast',
                     omat=out/(k+'_initial.mat'),memory_budget_gb=12,overwrite=True)
        # The CUDA NMI backend supports a masked target rather than arbitrary reference weights.
        from fnit.flirt.core import TorchFLIRT
        refine=TorchFLIRT(device=dev,dof=6,cost='normmi',execution='cuda_fast',angular_search=False,memory_budget_gb=10)
        fine=refine(iso,brain,init=rl.matrix)
        np.savetxt(out/(k+'_iso_to_T1.mat'),fine.matrix)
        from fnit._world_resampling import resample_world_image
        from fnit.flirt.coordinates import flirt_to_world_affine
        world=flirt_to_world_affine(fine.matrix,iso.affine,T.affine,iso.shape,T.shape,iso.header.get_zooms(),T.header.get_zooms())
        aligned=get_tensor(resample_world_image(iso,T,np.linalg.inv(world),interpolation='spline',device=dev)).clamp_min_(0)
        qc[k+'_rigid_refinement']=dict(method='masked fixed brain, NMI without angular search, spline output',matrix=fine.matrix.tolist())
        put(aligned,T,path(k+'_registered'))
        if k=='FLAIR':
            output=aligned/bias
        else:
            # T2 and T1 contrasts differ, estimate a separate multiplicative bias.
            second=fast(put(aligned*mask,T,path('T2w_brain_pre')))
            t2bias=get_tensor(second.bias_field)
            output=aligned/torch.where(t2bias>.001,t2bias,torch.ones_like(t2bias))
        put(output,T,path(k))
        sc=put(output*mask,T,path(k+'_brain'))
        nb.save(spline(sc,M,pull),path(k+'_brain_to_MNI'))
        qc[k+'_rigid']=rl.qc;clean();mark(k)
    if (assets/'GMatlas.nii.gz').is_file():
        atlas=nb.load(assets/'GMatlas.nii.gz')
        atlas_t1=sample(atlas,T,warp=inv.image,warp_convention='relative',interpolation='nearest').image
        seg=get_tensor(atlas_t1).long()
        if not torch.equal(get_tensor(atlas).long().unique(),torch.arange(140,device=dev)):raise ValueError("GMatlas labels")
        put(seg.short(),T,path('GMatlas_to_T1'))
        sums=torch.bincount(seg.flatten(),weights=gm.flatten().double(),minlength=140)
        count=torch.bincount(seg.flatten(),minlength=140)
        mm3=abs(np.linalg.det(T.affine[:3,:3]))
        with (ms.path('struct_fields.tsv')).open() as fp:
            for r in csv.DictReader(fp,delimiter='\t'):
                if ms.number(879)<=int(r['field_id'])<=ms.number(1017) and r['roi_label']:
                    lab=int(r['roi_label'])
                    if count[lab]>0:idps[r['field_id']]=float(sums[lab]*mm3)
        mark('GMatlas')
    qc['n_fields']=len(idps);dump(out/'idps.json',idps)
    dump(out/'qc.json',qc)
    print("Core complete",len(idps),'measurement fields',flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    for key in ('session','out','assets'):parser.add_argument('--'+key,required=True,type=Path)
    parser.add_argument('--stage',choices=['core','extended','mesh','alignment'],default='core')
    a=parser.parse_args()
    if not torch.cuda.is_available():raise RuntimeError('FNIT HEAD requires CUDA')
    torch.cuda.set_device(0)
    torch.cuda.set_per_process_memory_fraction(min(.95,18e9/torch.cuda.get_device_properties(0).total_memory),0)
    torch.backends.cuda.matmul.allow_tf32=True;torch.backends.cudnn.allow_tf32=True
    torch.set_num_threads(2)
    a.out.mkdir(parents=True,exist_ok=True)
    if a.stage=='core':core(a.session,a.out,a.assets)
    else:
        from anat_extended import extended,mesh,alignment
        if a.stage=='mesh':
            mesh(a.session,a.out,a.assets,volume_method='th3')
        else:
            {'extended':extended,'alignment':alignment}[a.stage](a.session,a.out,a.assets)
