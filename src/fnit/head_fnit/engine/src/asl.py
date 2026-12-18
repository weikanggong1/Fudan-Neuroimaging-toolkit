"""HEAD multi-delay ASL or scanner-only branch. Native Torch FNIT."""
import argparse,csv,hashlib,json,time
from pathlib import Path
import torch,nibabel as nb,numpy as np
from export import read,write
from mni import check,digest,match,arr,index

def select(session,sup):
    def one(folder,pattern):
        hits=list(folder.glob(pattern))
        check(len(hits)==1, f'Expected one {pattern} in {folder}')
        return hits[0]
    for root in (session/'perf',sup/'perf_pending'):
        if not any(root.glob('*_asl.nii.gz')):continue
        raw=one(root,'*_asl.nii.gz')
        base=raw.name[:-len('asl.nii.gz')]
        meta=read(root/(base+'asl.json'))
        with (root/(base+'aslcontext.tsv')).open(encoding='utf-8-sig') as f:
            kinds=[r['volume_type'].strip() for r in csv.DictReader(f,delimiter='\t')]
        delays=meta['PostLabelingDelay']
        check(len(delays)==len(kinds)==nb.load(raw).shape[3] and set(kinds)=={'control','label'},'Invalid context')
        pairs=[]
        for delay in sorted(set(delays)):
            controls,labels=([i for i,k in enumerate(kinds) if k==kind and delays[i]==delay] for kind in ('control','label'))
            check(len(controls)==len(labels)>=2,'Unbalanced pairs')
            pairs.extend((c,l,float(delay)) for c,l in zip(controls,labels))
        pairs.sort(key=lambda r:min(r[:2]))
        check(len(pairs)==meta.get('TotalAcquiredPairs',len(pairs)) and len(set(delays))>=3,'Pair count or PLD')
        return dict(asl=raw,m0=one(root,'*_m0scan.nii.gz'),meta=meta,pairs=pairs)
    folder=sup/'scanner'
    if any(folder.glob('*_ASLsubtraction.nii.gz')):
        return dict(m0=one(folder,'*_ASLM0.nii.gz'),native=one(folder,'*_ASLsubtraction.nii.gz'),vendor=one(folder,'*_ASLcbf.nii.gz'))
    return None

def source_record(info):
    record={k:dict(name=p.name,sha256=digest(p)) for k,p in info.items() if isinstance(p,Path)}
    if 'asl' in info:
        record['pairs']=[list(pair) for pair in info['pairs']]
        record['metadata_sha256']=hashlib.sha256(json.dumps(info['meta'],sort_keys=True).encode()).hexdigest()
    return record


def register(info,an,d):
    from asl_registration import register_asl
    if 'asl' in info:
        rows=info['pairs']
        write(d/'pairs.csv','control_index0,label_index0,pld_s\n'+''.join(f'{i},{j},{t}\n' for i,j,t in rows))
        register_asl(info['m0'],an,d,asl=info['asl'],pairs=[r[:2] for r in rows])
    else:register_asl(info['m0'],an,d,native=info['native'])
    write(d/'sources.json',source_record(info))

def fit(info,an,d,assets,session,calibration):
    from asl_model import fit_asl
    from fnit.applywarp import TorchApplyWarp
    check(read(d/'sources.json')==source_record(info),'ASL source changed. Rerun registration.')
    ref=nb.load(d/'M0_aligned.nii.gz');m0=arr(ref)
    mask=arr(nb.load(d/'registration_valid_mask.nii.gz'))>.5
    def save(path,v,template=ref,standard=False):
        check(torch.isfinite(v).all() and v.shape[:3]==template.shape[:3],str(path))
        data=v.contiguous().cpu().numpy().astype(np.uint8 if v.dtype==torch.bool else np.float32)
        obj=nb.Nifti1Image(data,template.affine)
        for func in (obj.set_qform,obj.set_sform):func(template.affine,4 if standard else 1)
        obj.header.set_xyzt_units('mm','sec' if v.ndim==3 else 'unknown')
        nb.save(obj,path)
        reread=nb.load(path)
        check(match(reread,template) and torch.equal(arr(reread),v.float()),'Round trip '+str(path))
    def save_native(key,v):save(d/(key+'.nii.gz'),v)
    maps={'M0_aligned':(m0,'M0','input units')}
    if 'asl' in info:
        raw=nb.load(d/'asl_mc.nii.gz');check(match(raw,ref),'ASL geometry')
        x=arr(raw);pairs=info['pairs']
        delta=x[...,[i for i,j,t in pairs]]-x[...,[j for i,j,t in pairs]]
        times=[t for i,j,t in pairs]
        pld=sorted(set(times))
        groups=[delta[...,[t==p for t in times]] for p in pld]
        means=torch.stack([g.mean(-1) for g in groups],-1)
        for i,delay in enumerate(pld):
            stamp=str(int(round(1000*delay)))+'ms'
            maps['deltam_'+stamp]=(means[...,i],'deltaMPLD'+stamp,'input units')
        save_native('differences',delta);save_native('pld_means',means)
        save_native('pld_sd',torch.stack([g.std(-1) for g in groups],-1))
        dm=delta.mean(-1)
        options=dict(label_duration_s=info['meta']['LabelingDuration'])
        absolute=False
        if calibration:
            from bids_optional import _calibrated
            c=_calibrated(calibration,info['asl'],info['m0'],dict(info['meta']))
            options.update({k:c[k] for k in ('labeling','blood_t1_s','background_suppression')})
            absolute=c.get('scope','CBF+ATT')=='CBF+ATT'
            if absolute:
                options.update({k:c[k] for k in ('efficiency','partition_ml_g','m0_scale')})
                options.update(m0=m0)
            options['conditional']=not absolute
        else:
            check(float(info['meta']['MagneticFieldStrength'])==5.,'Provide verified blood T1 outside this 5T protocol')
            options.update(labeling='CONTINUOUS_CONDITIONAL',blood_t1_s=1.971,conditional=True)
        result=fit_asl(delta,times,mask,**options)
        qc=result['meta']
        check(qc['calibrated']==absolute,'Incomplete calibration')
        signal='CBF' if absolute else 'relative'
        prefix='verified' if absolute else 'conditional'
        att_prefix='verified' if calibration else 'conditional'
        valid=result['valid']&mask
        if absolute:valid&=result['cbf_valid']
        check(valid.any(),'No valid ASL fit')
        key='cbf' if absolute else 'flow_signal'
        maps.update({signal:(result[key],prefix+signal,qc['cbf_unit'] or qc['flow_signal_unit']),
                     signal+'_var':(result[key+'_sd']**2,prefix+signal+'Variance','squared signal units'),
                     'ATT':(result['att_s'],att_prefix+'ATT','s'),'ATT_var':(result['att_sd_s']**2,att_prefix+'ATTVariance','s²'),
                     'fit_R2':(result['r2'],prefix+'R2','1'),'reliable':(result['reliable'],prefix+'Reliable','binary')})
        for k in ('att_lo_s','att_hi_s','left_censored','right_censored','nonpositive','rmse','repeat_noise_sd'):
            save_native(k,result[k])
        qc.update(median_ATT_s=float(result['att_s'][valid].median()),median_R2=float(result['r2'][valid].median()),
                  mean_deltaM=means[mask].mean(0).tolist(),sensitivity=[])
        if not calibration:
            for blood,macro in ((1.85,False),(2.10,False),(1.971,True)):
                other=fit_asl(delta,times,mask,**dict(options,blood_t1_s=blood,macrovascular=macro))
                ok=valid&other['valid']
                stat=dict(blood_t1_s=blood,macrovascular=macro,n=int(ok.sum()),macro_selected=int(other['macro_selected'].sum()))
                if ok.any():
                    err=(other['att_s'][ok]-result['att_s'][ok]).abs()
                    stat.update(median_ATT_s=float(other['att_s'][ok].median()),ATT_MAE_s=float(err.mean()),p95_abs_s=float(err.quantile(.95)))
                qc['sensitivity'].append(stat)
    else:
        check(not calibration,'No ASL pairs for absolute calibration')
        sub=nb.load(info['native']);vendor=nb.load(info['vendor'])
        check(match(sub,ref) and match(vendor,ref) and sub.ndim==vendor.ndim==3,'Scanner map geometry')
        dm=arr(sub);flow=arr(vendor)
        valid=mask&torch.isfinite(flow)&torch.isfinite(dm)
        signal='vendor';maps[signal]=(flow,'scannerCBF','scanner units')
        qc=dict(calibrated=False,signal=signal,reason='No raw control/label pairs or verified scaling. No ATT.',valid_voxels=int(valid.sum()))
    maps['registration_valid_mask']=(mask,'registrationSupport','binary')
    maps['valid_mask']=(valid,'valid','binary')
    maps['deltam']=(dm,'meanDeltaM','input units')
    qc.update(signal=signal,mask_voxels=int(mask.sum()),att_verified=bool(calibration),
              calibration_sha256=digest(calibration) if calibration else None,
              sources_sha256=digest(d/'sources.json'))
    if 'audit' in info:
        audit=read(info['audit'])
        qc.update(dicom_audit_sha256=digest(info['audit']),dicom_missing=audit.get('missing',[]),
                  calibration_missing=audit.get('calibration_missing',[]))
        if signal=='vendor':
            for role,field in (('deltam','subtraction_pld_s'),('cbf','vendor_pld_s')):
                delays=audit['series'][role]['delays_s']
                if len(delays)==1:qc[field]=delays[0]
    print('Fit',qc,flush=True)
    for name,(v,_,_) in maps.items():
        if name not in ('M0_aligned','registration_valid_mask'):save_native(name,v)
    dest=d.parent/'mni'/'perf';dest.mkdir(parents=True,exist_ok=True)
    engine=TorchApplyWarp(device='cuda:0')
    mat=np.loadtxt(d/'ASL_to_T1.mat')
    for standard in (False,True):
        start=time.monotonic();files=[]
        target=nb.load(assets/'MNI152_T1_1mm.nii.gz' if standard else an/'T1_brain.nii.gz')
        opt=dict(premat=mat)
        if standard:opt.update(warp=an/'T1_to_MNI_warp.nii.gz',warp_convention='relative')
        def make_plan(interpolation):
            return engine.prepare(nb.Nifti1Image(np.zeros(ref.shape,np.float32),ref.affine),target,interpolation=interpolation,**opt)
        linear=make_plan('trilinear');nearest=make_plan('nearest')
        def transform(value,plan):
            obj=nb.Nifti1Image(value.float().cpu().numpy(),ref.affine)
            return arr(plan.apply(obj).image)
        weight=transform(valid,linear)
        ok=(transform(valid,nearest)>.5)&(weight>.20)
        if not standard:ok&=arr(nb.load(an/'T1_mask.nii.gz'))>.5
        check(ok.any(),'ASL transformed mask empty')
        for name,(v,label,unit) in maps.items():
            method='trilinear'
            if unit=='binary':
                y=ok if name=='valid_mask' else transform(v,nearest)>.5
                if name=='reliable':y&=ok
                method='nearest'
            elif name in ('M0_aligned','deltam','vendor') or name.startswith('deltam_'):
                y=transform(v,linear)
            else:
                y=torch.where(ok,transform(v*valid,linear)/weight.clamp_min(.20),0.)
                method='masked trilinear'
            if not standard:
                save(d/(name+'_to_T1.nii.gz'),y,target)
                continue
            stem=f'{session.parent.name}_{session.name}_space-MNI152_res-1_desc-{label}_'+('mask' if unit=='binary' else 'map')
            path=dest/(stem+'.nii.gz')
            save(path,y,target,True)
            row=dict(group='perf',label=label,resolution_mm=1,shape='x'.join(map(str,y.shape)),
                     voxel_count_nonzero=int(torch.count_nonzero(y)),interpolation=method,source='perf/'+name+'.nii.gz',
                     file='mni/perf/'+path.name,sha256=digest(path))
            files.append(row)
            write(dest/(stem+'.json'),dict(row=row,sha256=row['sha256'],units=unit,calibrated=qc['calibrated'],att_verified=qc['att_verified'],signal=signal,metadata='perf/fit_qc.json'))
        if standard:write(dest/'manifest.json',dict(files=files,seconds=time.monotonic()-start,template='MNI152_T1_1mm.nii.gz'))
    write(d/'fit_qc.json',qc)


@torch.no_grad()
def run(session,supplemental,work,assets,stage='all',calibration=None):
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=True
    torch.backends.cudnn.allow_tf32=True
    torch.cuda.set_per_process_memory_fraction(min(.90,14e9/torch.cuda.get_device_properties(0).total_memory))
    info=select(session,supplemental)
    if info is None:print('ASL unavailable');return
    if (supplemental/'asl_dicom.json').is_file():
        from fnit.head_asl.bind import verify_audit
        verify_audit(supplemental,session)
        info['audit']=supplemental/'asl_dicom.json'
    an=work/'anat';d=work/'perf';d.mkdir(exist_ok=True)
    if (d/'sources.json').is_file():
        check(read(d/'sources.json')==source_record(info),'Changed ASL sources. Select a fresh batch.')
    if (d/'fit_qc.json').is_file():
        previous=read(d/'fit_qc.json')
        if stage!='regions' or calibration:
            check(previous.get('calibration_sha256')==(digest(calibration) if calibration else None),
                  'Changed ASL calibration. Select a fresh batch.')
    for step in ('register','fit','regions'):
        if stage not in (step,'all'):continue
        start=time.perf_counter()
        if step=='register':register(info,an,d)
        if step=='fit':fit(info,an,d,assets,session,calibration)
        if step=='regions':
            from asl_regions import run as summarize
            meta=read(d/'fit_qc.json')
            check(meta['sources_sha256']==digest(d/'sources.json'),'ASL fit and inputs do not match')
            summarize(an,d,assets,conditional=not meta['calibrated'],signal=meta['signal'],fit_meta=meta)
        torch.cuda.synchronize()
        timing=dict(seconds=time.perf_counter()-start,peak_bytes=torch.cuda.max_memory_allocated())
        write(d/(step+'_time.json'),timing);print(step,timing,flush=True)
    if stage in ('fit','all'):index(work)

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    for key in ('session','supplemental','work','assets'):ap.add_argument('--'+key,type=Path,required=True)
    ap.add_argument('--stage',choices=['all','register','fit','regions'],default='all')
    ap.add_argument('--calibration',type=Path)
    run(**vars(ap.parse_args()))

