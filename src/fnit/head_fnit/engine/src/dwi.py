"""HEAD dMRI CUDA entry point with optional reverse b0."""
import measurement_schema as ms
from pathlib import Path
import argparse,csv,json,hashlib,time,gc,os
import nibabel as nb
import numpy as np
import torch

D="cuda:0"
PARAMS=("FA","MD","MO","L1","L2","L3","ICVF","OD","ISOVF")
def ensure(c,msg):
    if not c:raise ValueError(msg)
def save(f,x):
    q=Path(str(f)+'.part')
    q.write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False,default=str)+'\n')
    os.replace(q,f)
def tensor(im):
    if isinstance(im,(str,Path)):im=nb.load(im)
    return torch.as_tensor(np.asarray(im.dataobj,dtype=np.float32),device=D)
def write(x,ref,path=None):
    hdr=ref.header.copy();hdr.set_data_dtype(np.float32)
    img=nb.Nifti1Image(x.detach().float().cpu().numpy(),ref.affine,hdr)
    if path is not None:nb.save(img,path)
    return img
def bindings(assets):
    f=ms.path('dwi_field_map.tsv')
    with f.open(encoding='utf-8') as fp:
        return {(r['parameter'],r['jhu_label_or_tract']):r['field_id'] for r in csv.DictReader(fp,delimiter='\t') if r['parameter'] in PARAMS}
def motion(folder):
    v={}
    rms=torch.as_tensor(np.loadtxt(folder/'data.eddy_movement_rms',ndmin=2),device=D)
    params=torch.as_tensor(np.loadtxt(folder/'data.eddy_parameters',ndmin=2),device=D)
    ensure(params.shape[0]==rms.shape[0] and params.shape[1]>=9 and rms.shape[1]>=2,'incomplete EDDY data')
    for j in (0,1):
        a=rms[:,j]
        for k,val in enumerate([a.mean(),a.quantile(.5),a.quantile(.9)]):
            v[str(ms.number(88)+3*j+k)]=float(val)
    for key,j in [(ms.key(2294),6),(ms.key(2295),7),(ms.key(2296),8),(ms.key(1018),1)]:
        v[key]=float(params[:,j].std(unbiased=False))
    v[ms.key(94)]=v[ms.key(863)]=float(len((folder/'data.eddy_outlier_report').read_text().splitlines()))
    ensure(all(np.isfinite(j) for j in v.values()),'EDDY QC non-finite')
    return v
def prepare(session,out,assets):
    from fnit.dmri_pipeline.bids import locate_bids_dwi,stage_bids_dwi
    x=locate_bids_dwi(session.parents[1],subject=session.parent.name,session=session.name,acquisition='NODDI',select_t1=False)
    a=nb.load(x.image)
    readout=float(x.metadata['TotalReadoutTime'])
    ensure(a.ndim==4 and 0<readout<1,'Invalid DWI or readout')
    if x.reverse:
        ensure(x.reverse.name.endswith('_epi.nii.gz') and 'acq-NODDI_' in x.reverse.name,'No matching reverse-PE NODDI b0')
        b=nb.load(x.reverse)
        ensure(b.shape[:3]==a.shape[:3] and np.allclose(a.affine,b.affine,atol=.0005),'AP/PA geometry mismatch')
        ensure(np.isclose(readout,x.reverse_metadata['TotalReadoutTime'],rtol=.005),'readout mismatch')
    bv=np.loadtxt(x.bval);vec=np.loadtxt(x.bvec)
    ensure(vec.shape==(3,a.shape[3]) and np.allclose(np.linalg.norm(vec,axis=0),bv>50,atol=.01),'bvec lengths')
    ensure(set(np.rint(bv/100))=={0,10,20},'unexpected shell design')
    ensure(nb.load(assets/'FMRIB58_FA_1mm.nii.gz').shape==nb.load(assets/'FMRIB58_FA-skeleton_1mm.nii.gz').shape==nb.load(assets/'JHU-ICBM-labels-1mm.nii.gz').shape,'reference mismatch')
    raw=out/'bids_input'
    stage_bids_dwi(x,raw,overwrite=True)
    return raw,x
def estimate_topup(raw,out):
    """Retain the actual BIDS readout time, handedness and all acquired slices."""
    details={"shape":nb.load(raw/"AP.nii.gz").shape}
    from fnit.topup import TOPUPConfig, TorchTOPUP
    from fnit.topup.ukb import prepare_ukb_topup
    folder = out/"topup"
    result = prepare_ukb_topup(raw,folder,device=D,keep_odd_slices=True,overwrite=True)
    # FNIT's UKB helper normally truncates to 4 decimal places. Keep BIDS seconds
    # exactly on this protocol, including the fifth decimal in 0.03135.
    acq = np.loadtxt(result["datain"],ndmin=2)
    ensure(acq.shape==(2,4) and np.allclose(acq[0,:3],-acq[1,:3]),"Bad PE table")
    acq[:,3] = [json.loads((raw/f"{s}.json").read_text())["TotalReadoutTime"] for s in ("AP","PA")]
    if np.linalg.det(nb.load(raw/"AP.nii.gz").affine[:3,:3])>0:
        acq[:,0]*=-1  # FNIT internally converts neurological images to FSL storage
    np.savetxt(result["datain"],acq,fmt="%.12g")
    schedule = TOPUPConfig()
    if any(n%2 for n in details["shape"][:3]):
        schedule = TOPUPConfig(subsampling=(1,)*9,
            regularization=(5e-4,1e-4,1e-5,1.5e-6,5e-7,5e-7,5e-8,5e-10,1e-11))
    TorchTOPUP(device=D,config=schedule).run(
        result["imain"],result["datain"],out=folder/"fieldmap_out",
        fout=folder/"fieldmap_fout",iout=folder/"fieldmap_iout",
        jacout=folder/"fieldmap_jacout",overwrite=True)
    iout = nb.load(folder/"fieldmap_iout.nii.gz")
    ensure(iout.shape==tuple(details["shape"][:3])+(2,),"TOPUP changed native grid")
    from bip_dwi_mask import _paired_mean
    write(_paired_mean(tensor(iout)),iout,folder/"topup_ref.nii.gz")
    pair = json.loads((folder/"pair_geometry.json").read_text())["b0_selection"]
    pair["readout_seconds"] = acq[:,3].tolist()
    pair["subsampling"] = list(schedule.subsampling)
    return pair


def fit_eddy(raw,out,assets,idx,single_shell=False):
    from fnit.eddy.ukb import run_ukb_eddy
    from fnit.eddy import EDDYConfig
    base=dict(niter=8,fwhm_mm=(10.,8.,4.,2.,0.,0.,0.,0.),second_level='linear',restore_retracted=True,fov_replacement=True)
    config=EDDYConfig(output_fov="fsl_cpu",outlier_jacobian="mirror_cubic",**base) if single_shell else EDDYConfig(**base)
    if not (raw/'PA.nii.gz').is_file():
        from fnit.dmri_pipeline.pipeline import _prepare_ap_only
        from fnit.eddy import TorchEDDY
        inputs=_prepare_ap_only(raw,out/'eddy',overwrite=True,device=D,
                                synthstrip_weights=assets/'synthstrip.1.pt')
        result=TorchEDDY(device=D,config=config).run(**inputs,out=out/'eddy/data',overwrite=True,gp_seed=12345)
    elif (out.parent/'anat/T1_mask.nii.gz').exists():
        # BIP projects the T1 brain support to the TOPUP mean with inverse BBR.
        from bip_dwi_mask import run as make_bip_mask
        from fnit.eddy import TorchEDDY
        import shutil
        folder=out/'eddy';folder.mkdir(exist_ok=True,parents=True)
        masks=out/'bip_mask'
        make_bip_mask(out.parent/'anat',out,masks)
        shutil.copyfile(masks/'brain_mask.nii.gz',folder/'nodif_brain_mask.nii.gz')
        shutil.copyfile(masks/'mask_qc.json',folder/'nodif_brain_mask_report.json')
        np.savetxt(folder/'eddy_index.txt',np.ones((1,nb.load(raw/'AP.nii.gz').shape[3]),dtype=int),fmt='%d')
        result=TorchEDDY(device=D,config=config).run(imain=raw/'AP.nii.gz',mask=folder/'nodif_brain_mask.nii.gz',
            acqp=out/'topup/acqparams.txt',index=folder/'eddy_index.txt',bvecs=raw/'AP.bvec',bvals=raw/'AP.bval',
            topup=out/'topup/fieldmap_out',ref_scan_no=idx,out=folder/'data',overwrite=True,gp_seed=12345)
    else:
        result,_=run_ukb_eddy(raw,out/'topup',out/'eddy',device=D,overwrite=True,
                    synthstrip_weights=assets/'synthstrip.1.pt',ref_scan_no=idx,gp_seed=12345,cuda_b0_mean=True,config=config)
    ensure(nb.load(out/'eddy/data.nii.gz').shape==nb.load(raw/'AP.nii.gz').shape,'EDDY shape mismatch')
    corrected=nb.load(out/'eddy/data.nii.gz')
    bv=torch.as_tensor(np.loadtxt(raw/'AP.bval').reshape(-1),device=D)
    ensure(len(bv)==corrected.shape[3] and (bv<=50).any(),'Missing corrected b0')
    mean=tensor(corrected)[...,bv<=50].mean(-1)
    ensure(torch.isfinite(mean).all() and (mean>0).any(),'Invalid corrected b0')
    write(mean,corrected,out/'eddy/b0_corrected.nii.gz')
    return dict(motion=motion(out/'eddy'),device=str(result.qc.get('device',D)),topup=idx is not None,
                niter=config.niter,fwhm_mm=config.fwhm_mm,slm=config.second_level,
                output_fov=config.output_fov,outlier_jacobian=config.outlier_jacobian,
                b0_volumes=int((bv<=50).sum()))
def fit_native(raw,out,noddi):
    from fnit.dtifit import select_shell,TorchDTIFIT
    from fnit.amico_noddi import TorchAMICONODDI, AMICONODDIConfig
    f=out/'native';f.mkdir(exist_ok=True)
    ed=out/'eddy';corrected=ed/'data.nii.gz'
    vec=raw/'AP.bvec'
    mask=out/'bip_mask/brain_mask_ud.nii.gz'
    if not mask.is_file():
        mask=ed/'nodif_brain_mask.nii.gz'
    source=out/'model_sources.json'
    if not source.exists():
        rotated=ed/'data.eddy_rotated_bvecs'
        select=torch.as_tensor(np.loadtxt(raw/'AP.bval').reshape(-1)>50,device=D)
        u,v=[torch.as_tensor(np.loadtxt(path),dtype=torch.float64,device=D)[:,select] for path in (vec,rotated)]
        angular=torch.rad2deg(torch.acos(torch.nn.functional.cosine_similarity(u,v,dim=0).clamp(-1,1)))
        ensure(torch.isfinite(angular).all(),'Invalid gradient vectors')
        save(source,dict(mask=str(mask.relative_to(out)),gradients=str(vec.relative_to(out)),rotated=False,
            rotated_gradients=str(rotated.relative_to(out)),gdc=False,
            rotation_deg=dict(mean=float(angular.mean()),maximum=float(angular.max()),volumes=int(select.sum())),
            eddy_mask='eddy/nodif_brain_mask.nii.gz',bedpost_mask='eddy/nodif_brain_mask.nii.gz',
            mask_method='T1 inverse BBR' if mask.parent!=ed else 'SynthStrip fallback',
            profile='BIP1.9.2',registration='registration/dti_FA_to_MNI_warp.nii.gz'))
    if not noddi:
        img,bvl,bvc=select_shell(corrected,raw/'AP.bval',vec,f/'data_1_shell',shell=1000,tolerance=100,overwrite=True)
        t=TorchDTIFIT(device=D).run(img,mask,bvc,bvl,output_prefix=f/'dti',save_tensor=True,overwrite=True)
        write((tensor(t.maps['L2'])+tensor(t.maps['L3']))*.5,t.maps['L2'],f/'dti_RD.nii.gz')
        return {'shell_volumes':nb.load(img).shape[3]}
    config=AMICONODDIConfig(cuda_signal=True,b_step=50.)
    n=TorchAMICONODDI(device=D,fit_method='amico',config=config).run(corrected,mask,vec,raw/'AP.bval',output_dir=f,naming='ukb',overwrite=True)
    for x in (n.ndi,n.odi,n.fwf):
        y=tensor(x)
        ensure(torch.isfinite(y).all() and (y>0).any(),'invalid NODDI map')
    return {'nonzero_ndi':int((tensor(n.ndi)>0).sum())}

def register(out,assets):
    from fnit.dmri_pipeline.tbss import TorchTBSS, TBSSConfig
    native={k:out/'native'/(('dti_' if k in PARAMS[:6] else 'NODDI_')+k+'.nii.gz') for k in PARAMS}
    ref=assets/'FMRIB58_FA_1mm.nii.gz';skel=assets/'FMRIB58_FA-skeleton_1mm.nii.gz'
    r=TorchTBSS(device=D,config=TBSSConfig(cuda_masks=True,oxford_roi=True)).run(native,ref,skel,output_dir=out/'registration',overwrite=True)
    standard_fa=r.standard_maps['FA']
    support=(tensor(standard_fa)!=0)&(tensor(ref)!=0)&(tensor(skel)>=2000)
    ensure(support.any(),'Empty skeleton')
    write(support.float(),standard_fa,out/'registration/skeleton_mask.nii.gz')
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

def alignment(out,anat):
    """Fieldmap-to-T1 alignment check."""
    from fnit.fmri.bbr import register_bbr
    from anat_extended import measurecost1
    brain=anat/'T1_brain.nii.gz'
    white=anat/'wmseg.nii.gz'
    weight=anat/'T1_mask.nii.gz'
    folder=out/'alignment'
    folder.mkdir(exist_ok=True)
    im=nb.load(out/'topup/fieldmap_iout.nii.gz')
    pair=tensor(im)
    ensure(pair.ndim==4 and pair.shape[-1]==2 and torch.isfinite(pair).all(),'bad TOPUP pair')
    b0=pair.sum(-1)/(pair!=0).sum(-1).clamp_min(1)
    epi=folder/'b0.nii.gz'
    write(b0,im,epi)
    reg=register_bbr(str(epi),str(brain),str(white),device=D,
                     execution='cuda_fast',candidate_batch_size=64)
    reg.save(output=folder/'b0_T1.nii.gz',omat=folder/'b0_T1.mat')
    value,details=measurecost1(reg.moved,nb.load(brain),nb.load(weight),return_details=True)
    ensure(np.isfinite(value),'nonfinite b0 alignment metric')
    return dict(idps={ms.key(854):float(value)},anat=str(anat),boundary_points=reg.boundary_points,
                bbr_initial=reg.initial_cost,bbr_final=reg.final_cost,measurecost1=details)

def main():
    p=argparse.ArgumentParser()
    for k in ('session','out','assets'):p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--stage',choices=('core','extended','check','bedpost','tracts','alignment'),default='core')
    p.add_argument('--anat',type=Path,help='FNIT structural output for --stage alignment')
    a=p.parse_args();out=a.out.resolve();assets=a.assets.resolve();session=a.session.resolve()
    ensure(torch.cuda.is_available(),'CUDA is mandatory')
    torch.cuda.set_device(0);torch.cuda.set_per_process_memory_fraction(min(1.,min(18_000_000_000,int(os.environ.get('FNIT_DWI_MAX_BYTES','18000000000')))/torch.cuda.get_device_properties(0).total_memory),0)
    torch.manual_seed(12345);torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=True;torch.backends.cudnn.allow_tf32=True
    ensure(session not in out.parents and session!=out,'Output must be outside BIDS session')
    out.mkdir(parents=True,exist_ok=True)
    bindings(assets);raw,x=prepare(session,out,assets)
    import fnit
    identity={'profile':'v11-bip8-raw3-oxford-roi','session':str(session),'fnit_path':str(fnit.__file__),'gpu':torch.cuda.get_device_name(0),'subject':session.parent.name,
        'source':[[str(f),f.stat().st_size,f.stat().st_mtime_ns] for f in [x.image,x.bval,x.bvec,x.reverse] if f],
        'source_json':[x.metadata,x.reverse_metadata],'subsampling':[1]*9 if any(n%2 for n in nb.load(x.image).shape[:3]) else [2]*5+[1]*4,
        'head_cuda_patches':['topup_odd','eddy_mean','amico_signal','tbss_masks'],'max_memory_bytes':18000000000}
    if (out/'source.json').exists():ensure(json.loads((out/'source.json').read_text())==identity,'input, device or code path changed')
    save(out/'source.json',identity)
    print('FNIT dMRI NODDI',session.name,'device',torch.cuda.get_device_name(0),'input',nb.load(x.image).shape,flush=True)
    if a.stage=='check':return
    regenerated=set()
    def step(name,fn):
        marker=out/(name+'.done.json')
        required=[]
        if name=='noddi':required=[out/'native'/f'NODDI_{k}.nii.gz' for k in PARAMS[6:]]
        if name=='tbss':
            required=[out/'registration/skeleton_mask.nii.gz']
            required.extend(out/'registration/skeleton'/f'{k}.nii.gz' for k in PARAMS[6:])
        if (marker.is_file() and all(p.is_file() and p.stat().st_size for p in required)
                and not (name=='tbss' and regenerated.intersection(('noddi','dtifit')))):
            return json.loads(marker.read_text())['data']
        regenerated.add(name)
        gc.collect();torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats()
        start=time.monotonic();print('BEGIN',name,flush=True)
        value=fn()
        torch.cuda.synchronize()
        info=dict(step=name,seconds=time.monotonic()-start,peak_bytes=torch.cuda.max_memory_allocated(),budget_bytes=min(18000000000,int(os.environ.get('FNIT_DWI_MAX_BYTES','18000000000'))),device=D,data=value)
        print('END',name,info['seconds'],info['peak_bytes'],flush=True);save(marker,info)
        return value
    ids=json.loads((out/'idps.json').read_text()) if (out/'idps.json').exists() else {}
    if a.stage=='core':
        idx=step('topup',lambda:estimate_topup(raw,out))['AP']['selected'] if x.reverse else None
        ids.update(step('eddy',lambda:fit_eddy(raw,out,assets,idx))['motion'])
        save(out/'idps.json',ids)
        for name in ('dtifit','noddi'):step(name,lambda:fit_native(raw,out,name=='noddi'))
        ids.update(step('tbss',lambda:register(out,assets))['idps'])
    elif a.stage=='alignment':
        ensure((out/'topup.done.json').exists() and a.anat is not None,'Supply --anat and complete TOPUP')
        result=step('alignment',lambda:alignment(out,a.anat.resolve()))
        ensure(result['anat']==str(a.anat.resolve()),'anatomical input changed')
        ids.update(result['idps'])
    else:
        from dwi_tracts import bedpost,tracts
        ensure((out/'tbss.done.json').exists(),'Run --stage core first')
        if a.stage!='tracts':step('bedpost',lambda:bedpost(out))
        if a.stage!='bedpost':ids.update(step('autoptx',lambda:tracts(out,assets,ids))['idps'])
    save(out/'idps.json',ids)
    print('DWI FINISHED',a.stage,len(ids),flush=True)
if __name__=='__main__':main()
