"""Voxel-level outputs on the MNI152 1 mm structural and 2 mm EPI grids."""
import argparse,json,csv,io,time,os,hashlib,gc,re
from pathlib import Path
import numpy as np
import torch,nibabel as nb
from fnit.applywarp import TorchApplyWarp
from export import write,read
from gre_regions import axes

def check(flag,message):
    if not flag:raise ValueError(message)
def digest(f):
    h=hashlib.sha256()
    with f.open('rb') as stream:
        for block in iter(lambda:stream.read(4194304),b''):h.update(block)
    return h.hexdigest()
def match(a,b):
    return a.shape[:3]==b.shape[:3] and np.allclose(a.affine,b.affine,atol=1.e-4)
def arr(x):
    return torch.as_tensor(np.ascontiguousarray(x.dataobj,dtype=np.float32),device='cuda')
def capture(p):
    st=p.stat()
    return [str(p.resolve()),st.st_size,st.st_mtime_ns]
def run(session,out,assets,stage):
    start=time.monotonic()
    prefix=session.parent.name+'_'+session.name
    dest=out/'mni'/stage
    dest.mkdir(parents=True,exist_ok=True)
    mm=2 if stage in ('dwi','tracts','func') else 1
    refpath=assets/f'MNI152_T1_{mm}mm.nii.gz'
    ref=nb.load(refpath)
    check(ref.shape==((91,109,91) if mm==2 else (182,218,182)) and
          np.allclose(ref.header.get_zooms(),mm) and
          np.allclose(ref.affine,np.array([[-mm,0,0,90],[0,mm,0,-126],[0,0,mm,-72],[0,0,0,1]])),'Reference MNI grid')
    engine=TorchApplyWarp(device='cuda:0')
    transform=None
    files=[];plans={}
    mapped_mask=None
    nuisance=None
    def emit(label,source,method='trilinear',*,pre=None,make=None,desc='',discrete=False,inputs=(),qsm=None):
        source=Path(source)
        if not source.is_file():raise FileNotFoundError(source)
        im=nb.load(source)
        stem=f'{prefix}_space-MNI152_res-{mm}_{label}'
        path=dest/(stem+'.nii.gz');side=dest/(stem+'.json')
        key=[digest(Path(__file__)),method,capture(refpath),capture(source),*[capture(t) for t in inputs]]
        if qsm is not None:key.append(qsm)
        if nuisance is not None:key.append(nuisance)
        if transform:key.append(capture(transform))
        if mapped_mask is not None:key.append(capture(brain_path))
        if pre is not None:key.append(np.asarray(pre).tolist())
        if path.exists() and side.exists():
            previous=read(side)
            current=(qsm is None or (previous.get('Units')=='ppb' and previous.get('QSMProvenance')==qsm['QSMProvenance']
                                      and previous.get('ImageSHA256')==previous.get('sha256')))
            if nuisance is not None:current=current and previous.get('nuisance')==nuisance
            if current and previous.get('binding')==key and previous['sha256']==digest(path):
                files.append(previous['row']);return
        if make is not None:
            data=make(im)
        elif method=='identity':
            check(match(im,ref),'Inconsistent grid '+label)
            data=im
        else:
            interp='nearest' if discrete else 'trilinear'
            cache=(interp,im.shape[:3],im.affine.tobytes(),None if pre is None else pre.tobytes())
            if cache not in plans:
                if len(plans)>=3:plans.clear();gc.collect();torch.cuda.empty_cache()
                plans[cache]=engine.prepare(im,ref,warp=transform,warp_convention='relative',premat=pre,interpolation=interp)
            data=plans[cache].apply(im,frame_chunk_size=6).image
        if isinstance(data,torch.Tensor):data=data.detach().cpu().numpy()
        if hasattr(data,'dataobj'):
            check(match(data,ref),'Output grid '+label)
            data=np.asarray(data.dataobj)
        check(data.ndim in (3,4) and data.shape[:3]==ref.shape,'Output dimensions '+label)
        if discrete:
            v=torch.as_tensor(np.ascontiguousarray(data,dtype=np.float32),device='cuda')
            check(torch.equal(v,v.round()),'Non-integer label '+label)
            data=data.astype(np.int32)
            if v.min()>=0 and v.max()<256:data=data.astype(np.uint8)
            method='nearest' if method!='identity' else method
        else:data=np.asarray(data,dtype=np.float32)
        if mapped_mask is not None and not discrete:
            data=np.array(data,copy=True)
            data[~mapped_mask]=0.
        product=nb.Nifti1Image(data,ref.affine)
        product.set_qform(ref.affine,4)
        product.set_sform(ref.affine,4)
        product.header.set_xyzt_units('mm','sec')
        if data.ndim==4:
            check(data.shape[3:]==im.shape[3:],'Changed volume count '+label)
            tr=float(im.header.get_zooms()[3])
            product.header.set_zooms((mm,mm,mm,tr))
        tmp=dest/(stem+'.new.nii.gz')
        nb.save(product,tmp)
        saved=nb.load(tmp)
        check(match(saved,ref) and saved.shape==product.shape and np.allclose(saved.header.get_zooms(),product.header.get_zooms()),'Readback grid')
        probe=arr(saved)
        check(probe.isfinite().all() and torch.equal(probe,torch.as_tensor(np.ascontiguousarray(data,dtype=np.float32),device='cuda')),'Readback data '+label)
        if data.ndim==4:check((probe.abs().amax((0,1,2))>0).all(),'Empty frames '+label)
        nonzero=int(torch.count_nonzero(probe))
        row=dict(group=stage,label=label,resolution_mm=mm,shape='x'.join(map(str,data.shape)),
                 voxel_count_nonzero=nonzero,interpolation=method,source=str(source.relative_to(out)),
                 file=str(path.relative_to(out)),sha256=digest(tmp))
        tmp.replace(path)
        details=dict(row=row,binding=key,sha256=row['sha256'],template=refpath.name,affine=ref.affine.tolist(),
                     axes='LAS',description=desc,zooms=[float(v) for v in saved.header.get_zooms()])
        if qsm is not None:
            from qsm_units import metadata
            details.update(metadata(path,qsm['QSMProvenance']))
        if nuisance is not None:details['nuisance']=nuisance
        write(side,details)
        files.append(row)
        print(stage,label,row['shape'],nonzero,flush=True)
        return path
    an=out/'anat'
    t1=nb.load(an/'T1_iso.nii.gz') if stage in ('anat','gre','wmh','regions') else None
    if t1 is not None:
        transform=an/'T1_to_MNI_warp.nii.gz'
    if stage=='anat':
        brain_path=an/'T1_mask.nii.gz'
        emit('desc-brain_mask',brain_path,discrete=True)
        brain_mni=np.asarray(nb.load(out/files[-1]['file']).dataobj)>.5
        check(brain_mni.any(),'Missing anatomical support')
        for name,label,kind in [
            ('T1_brain','T1w',0),('T2w_brain','T2w',0),('FLAIR_brain','FLAIR',0),
            ('wmseg','desc-WM_mask',1),
            ('T1_brain_pve_0','label-CSF_probseg',0),('T1_brain_pve_1','label-GM_probseg',0),
            ('T1_brain_pve_2','label-WM_probseg',0),('T1_brain_pveseg','desc-FAST_dseg',1),
            ('GMatlas_to_T1','desc-OxfordGM_dseg',1)]:
            p=an/(name+'.nii.gz')
            if name in ('T2w_brain','FLAIR_brain','GMatlas_to_T1','aseg_to_T1') and not p.is_file():continue
            mapped_mask=None if kind else brain_mni
            if label in ('T1w','FLAIR','T2w'):
                projected=an/(name+'_to_MNI.nii.gz')
                check(match(nb.load(projected),ref),'Precomputed structural map grid')
                emit(label,p,method='spline',make=lambda im:nb.load(projected),inputs=[projected],
                     desc='Single spline resampling using fitted native-to-MNI transform')
            else:
                emit(label,p,discrete=bool(kind))
        mapped_mask=None
        first=an/'first/T1_first_all_fast_firstseg.nii.gz'
        if first.is_file():emit('desc-FIRST_dseg',first,discrete=True)
        for name,label in [('brainmask','FSbrain'),('aseg','aseg'),('aparc+aseg','aparc'),('aparc.a2009s+aseg','a2009s'),('aparc.DKTatlas+aseg','DKT'),('wmparc','wmparc')]:
            p=an/'recon/mri'/(name+'.mgz')
            if not p.exists():continue
            obj=nb.load(p)
            trans=axes(t1)@np.linalg.inv(t1.affine)@obj.affine@np.linalg.inv(axes(obj))
            nii=an/(label+'_conformed.nii.gz')
            if not nii.is_file() or nii.stat().st_mtime_ns<p.stat().st_mtime_ns:
                data=np.asarray(obj.dataobj)
                volume=(data>0).astype(np.uint8) if label=='FSbrain' else data.astype(np.int32)
                nb.save(nb.Nifti1Image(volume,obj.affine),nii)
            emit('desc-'+label+('_mask' if label=='FSbrain' else '_dseg'),nii,pre=trans,discrete=True,inputs=[p])
    elif stage=='regions':
        for p in sorted((an/'subregions').glob('*/subregions_native.nii.gz')):
            if not (p.parent/'completed.json').is_file():continue
            obj=nb.load(p)
            trans=axes(t1)@np.linalg.inv(t1.affine)@obj.affine@np.linalg.inv(axes(obj))
            emit('desc-'+p.parent.name.replace('-','')+'_dseg',p,pre=trans,discrete=True)
    elif stage=='wmh':
        for k in ['bianca_probability','WMH_mask','WMH_periventricular','WMH_deep','T1_ventmask','T1_bianca_mask']:
            emit('desc-'+k.replace('_','')+('_probseg' if k=='bianca_probability' else '_mask'),an/(k+'.nii.gz'),discrete=k!='bianca_probability')
    elif stage=='gre':
        folder=out/'gre'
        mat=folder/'gre_to_t1.mat'
        check(read(folder/'regions_qc.json')['pass'],'GRE registration failed')
        brain_path=folder/'mask_from_T1.nii.gz'
        if not brain_path.exists():
            inverse=np.linalg.inv(np.loadtxt(mat))
            raw=nb.load(folder/'magnitude_echo1.nii.gz')
            base=engine(nb.load(an/'T1_mask.nii.gz'),raw,premat=inverse,interpolation='trilinear').image
            nb.save(nb.Nifti1Image((arr(base)>.5).byte().cpu().numpy(),raw.affine),brain_path)
        emit('desc-coverage_mask',brain_path,pre=np.loadtxt(mat),discrete=True,inputs=[mat])
        coverage=np.asarray(nb.load(out/files[-1]['file']).dataobj)>.5
        fit_path=folder/'valid_brain.nii.gz'
        emit('desc-valid_mask',fit_path,pre=np.loadtxt(mat),discrete=True,inputs=[mat])
        fit=np.asarray(nb.load(out/files[-1]['file']).dataobj)>.5
        for k,name in [('magnitude_echo1','echo-1_part-mag_MEGRE'),('magnitude_rms','desc-RMS_magnitude'),('SWI_vendor','desc-scanner_SWI'),
                       ('QSM_vendor','desc-scanner_QSM'),('QSM_recon','desc-reconstructed_QSM'),('T2star_ms','T2starmap'),('R2star_Hz','R2starmap'),('S0','S0map'),
                       ('fit_r_squared','desc-fitR2_statmap'),('fit_rmse','desc-fitRMSE_statmap')]:
            p=folder/(k+'.nii.gz')
            if (k.endswith('vendor') or k=='QSM_recon') and not p.is_file():continue
            quantitative=k in ('T2star_ms','R2star_Hz','fit_r_squared','fit_rmse','S0')
            mapped_mask=fit if quantitative else coverage
            qsm=None
            if k in ('QSM_vendor','QSM_recon'):
                from qsm_units import checked
                qsm=checked(p)
                check(qsm['QSMProvenance']==read(folder/'regions_qc.json').get('QSMProvenance'),'Stale GRE QSM source')
            emit(name,p,pre=np.loadtxt(mat),inputs=[mat,fit_path],qsm=qsm,
                 desc={'T2star_ms':'ms','R2star_Hz':'1/s','QSM_recon':'FNIT QSM in ppb before CSF referencing.','QSM_vendor':'QSM in ppb before CSF referencing.'}.get(k,k))
    elif stage in ('dwi','tracts'):
        folder=out/'dwi'
        sources=read(folder/'model_sources.json')
        check(sources['profile']=='BIP1.9.2' and sources['registration']=='registration/dti_FA_to_MNI_warp.nii.gz','Invalid DWI registration profile')
        transform=folder/sources['registration']
        check(int(nb.load(transform).header['intent_code'])==2007,'Expected FNIRT coefficients')
        check(np.allclose(nb.load(assets/'FMRIB58_FA_1mm.nii.gz').affine@np.diag([2,2,2,1]),ref.affine),'FMRIB58 grid')
        if stage=='dwi':
            brain_path=folder/sources['mask']
            emit('desc-brain_mask',brain_path,discrete=True)
            mapped_mask=np.asarray(nb.load(out/files[-1]['file']).dataobj)>0
            check(mapped_mask.any(),'Empty mapped DWI mask')
            def tensor_support(im):
                ok=(arr(im)>.5)
                fa=arr(nb.load(folder/'native/dti_FA.nii.gz'))
                l3=arr(nb.load(folder/'native/dti_L3.nii.gz'))
                ok &= (fa>=0)&(fa<=1)&(l3>=0)
                valid=nb.Nifti1Image(ok.float().cpu().numpy(),im.affine)
                mapped=engine(valid,ref,warp=transform,warp_convention='relative',interpolation='trilinear').image
                return ((arr(mapped)>=1.-1e-5)&torch.as_tensor(mapped_mask,device='cuda')).float()
            emit('desc-tensorValid_mask',brain_path,make=tensor_support,method='trilinear all neighbours',
                 inputs=[folder/'native/dti_FA.nii.gz',folder/'native/dti_L3.nii.gz'])
            for k in ['FA','MD','MO','L1','L2','L3','RD','S0','ICVF','OD','ISOVF','RMSE']:
                kind='NODDI' if k in ('ICVF','OD','ISOVF','RMSE') else 'dti'
                if kind=='NODDI' and not (folder/'native'/f'{kind}_{k}.nii.gz').is_file() and any((session/'dwi').glob('*_acq-DTI*_dwi.nii.gz')) and not any((session/'dwi').glob('*_acq-NODDI_dwi.nii.gz')):continue
                emit('model-'+kind+'_'+k+'map',folder/'native'/f'{kind}_{k}.nii.gz',desc='BIP three-stage TBSS field')
            emit('desc-eddy_b0',folder/'eddy/b0_corrected.nii.gz',desc='Mean of corrected b<=50 volumes')
            emit('desc-eddy_dwi',folder/'eddy/data.nii.gz',desc='Brain masked scalar resampling. Fit only in native space.')
        else:
            for p in sorted((folder/'autoPtx').glob('*/tractsNorm_dwi.nii.gz')):
                if (p.parent/'track.done.json').is_file():
                    emit('tract-'+p.parent.name.replace('_','')+'_probmap',p)
    elif stage=='func':
        folder=out/'func'
        pref='task-rest_'
        from func_nuisance import verify_volume
        if any(dest.glob('*_desc-preAROMA_bold.*')):
            raise ValueError('Old unregressed standard-space BOLD found. Select a fresh batch.')
        nuisance=verify_volume(folder)
        emit(pref+'desc-AROMA_bold',folder/'clean_mni.nii.gz','identity',
             desc='ICA-AROMA, highpass, WM, CSF, six rigid parameters and six first differences')
        brain_path=folder/'func_mask_mni.nii.gz'
        def bold_support(im):
            return ((arr(im)>.5)&(arr(nb.load(folder/'clean_mni.nii.gz')).abs().amax(-1)>0)).byte()
        emit(pref+'desc-brain_mask',brain_path,'identity',discrete=True,make=bold_support,inputs=[folder/'clean_mni.nii.gz'])
        keep=np.asarray(nb.load(out/files[-1]['file']).dataobj)>0
        from func_volume import sample
        pull=an/'T1_to_MNI_pullras_2mm.nii.gz'
        world=folder/'func2t1_world.mat'
        inv=np.linalg.inv(np.loadtxt(world))
        brain=assets/'MNI152_T1_2mm_brain.nii.gz'
        nuisance=None
        emit(pref+'sbref',folder/'sbref_unwarped.nii.gz','spline',inputs=[pull,world,brain],
             make=lambda im:sample(im,brain,inv,pre_affine_pull_ras=pull,interpolation='spline',output_mask=brain))
        mapped_mask=keep
        def statistic(im,mean):
            x=arr(im)
            sd,mu=torch.std_mean(x,dim=3)
            return sd if mean is None else mu if mean else torch.where(sd>1e-6,mu/sd,0)
        for name,mean in [('mean',True),('std',None),('tSNR',False)]:
            emit(pref+'desc-'+name+'_map',folder/'clean_mni.nii.gz','voxelwise',make=lambda im:statistic(im,mean))
    if not files:raise ValueError('No voxel-level outputs for '+stage)
    torch.cuda.synchronize()
    record=dict(files=files,template=refpath.name,seconds=time.monotonic()-start,peak_bytes=torch.cuda.max_memory_allocated())
    write(dest/'manifest.json',record)
    print('verified',stage,len(files),record['seconds'],record['peak_bytes'],flush=True)

def index(out):
    d=out/'mni'
    rows=[r for m in sorted(d.glob('*/manifest.json')) for r in read(m)['files']]
    check(rows and len(set(r['file'] for r in rows))==len(rows),'No or duplicate MNI volumes')
    buf=io.StringIO()
    tab=csv.DictWriter(buf,fieldnames=list(rows[0]),delimiter='\t',lineterminator='\n')
    tab.writeheader()
    for r in rows:
        path=out/r['file']
        if not path.is_file() or digest(path)!=r['sha256']:raise ValueError('Changed volume '+str(path))
        if r['label'] in ('desc-scanner_QSM','desc-reconstructed_QSM','desc-CSFreferenced_QSM'):
            from qsm_units import checked
            checked(path,'CSF' if r['group']=='qsm' else 'vendor')
        tab.writerow(r)
    write(d/'voxel_files.tsv',buf.getvalue())
    print('verified mapped files',len(rows))

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    for k in ('session','out','assets'):ap.add_argument('--'+k,required=True,type=Path)
    ap.add_argument('--stage',choices=['anat','wmh','regions','gre','dwi','tracts','func','index'],required=True)
    a=ap.parse_args()
    torch.cuda.set_per_process_memory_fraction(min(.95,9.e9/torch.cuda.get_device_properties(0).total_memory))
    torch.backends.cuda.matmul.allow_tf32=True
    torch.backends.cudnn.allow_tf32=True
    torch.set_num_threads(2)
    if a.stage=='index':index(a.out)
    else:
        with torch.no_grad():run(a.session.resolve(),a.out.resolve(),a.assets.resolve(),a.stage)
