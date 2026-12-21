"""CSF zero referencing of a susceptibility map. Reuses FNIT GRE transforms."""
import measurement_schema as ms
import argparse,time,math,json
from pathlib import Path
import torch, nibabel as nb,numpy as np
import torch.nn.functional as F
from mni import arr, match, check, digest, index
from export import read,write
from gre import image,put

from qsm_mixture import centre
from qsm_units import checked,metadata,raw_path
from fnit.head_qsm.support import native_support,positive_sn

@torch.no_grad()
def run(session,work,assets):
    torch.backends.cuda.matmul.allow_tf32=True
    torch.backends.cudnn.allow_tf32=True
    torch.cuda.set_per_process_memory_fraction(min(.94,12e9/torch.cuda.get_device_properties(0).total_memory))
    torch.set_num_threads(2)
    start=time.perf_counter()
    g=work/'gre';an=work/'anat'
    path=raw_path(g)
    if not path.is_file():print('QSM not available');return
    src=image(path);t=image(an/'T1.nii.gz')
    rec=read(g/'regions_qc.json')
    check(rec['pass'],'GRE registration QC')
    native=checked(path)
    provenance=native['QSMProvenance']
    check(rec.get('QSMProvenance')==provenance,'Stale GRE registration, rerun in a fresh batch')
    from gre_regions import axes
    from anat_extended import ventricle_inputs
    from fnit._world_resampling import resample_world_image
    vent=an/'T1_ventmask.nii.gz'
    if not vent.is_file():
        ventricle_inputs(an,assets,{})
    mask=arr(image(vent,t))>.5
    first=an/'first/T1_first_all_fast_firstseg.nii.gz'
    seg=arr(image(first if first.is_file() else an/'aseg_to_T1.nii.gz',t))
    check(np.allclose(t.header.get_zooms(),1,atol=1e-3),'1 mm T1 grid required')
    s=torch.arange(-1,2,device='cuda')
    kernel=sum(x*x for x in torch.meshgrid(s,s,s,indexing='ij'))<=1
    interior=F.conv3d(mask.float()[None,None],kernel.float()[None,None],padding=1)[0,0]>6.5
    brain=arr(image(an/'T1_mask.nii.gz',t))>.5
    csf=interior&brain
    put(csf.byte(),t,g/'QSM_csf_reference_to_T1.nii.gz')
    A=np.loadtxt(g/'gre_to_t1.mat')
    world=src.affine @ np.linalg.inv(axes(src)) @ np.linalg.inv(A) @ axes(t) @ np.linalg.inv(t.affine)
    def project(source,ref,mni=False,method='spline'):
        pre=an/'T1_to_MNI_pullras.nii.gz' if mni else None
        return arr(resample_world_image(source,ref,world,device='cuda:0',batch_size=1,
                     interpolation=method,pre_affine_pull_ras=pre))
    raw_t1=project(src,t)
    check(raw_t1.isfinite().all(),'Invalid spline projection')
    q=arr(src)
    check(q.isfinite().all(),'QSM contains invalid values')
    external=g/'QSM_input_mask.nii.gz'
    explicit=arr(image(external,src)) if external.exists() else None
    if (explicit is not None or provenance.get('MaskSHA256')) and (
            explicit is None or digest(external)!=provenance.get('MaskSHA256')):
        raise ValueError('Changed QSM coverage')
    covered,support_qc=native_support(q,arr(image(g/'valid_brain.nii.gz',src))>.5,
        explicit=explicit,integer_uih=provenance.get('UIHIntegerPPB',False))
    put(covered.byte(),src,g/'QSM_support_mask.nii.gz')
    on_t1=project(g/'QSM_support_mask.nii.gz',t,False,'nearest')>.5
    roi=csf&on_t1
    check(roi.sum()>=100,'Insufficient QSM coverage in ventricles')
    samples=raw_t1[roi]
    offset,info=centre(samples)
    corr=torch.where(covered,(q.double()-offset).float(),0.)
    again,_=centre(samples.double()-offset)
    check(abs(float(again))<1.e-4,'CSF not centered')
    detail=dict(method='BIANCA ventricular mask on T1 after 1 mm spherical erosion, Gaussian with positive and negative inverse-gamma tails',
       Units='ppb',units='ppb',QSMProvenance=provenance,PhysicalPolarityConfirmed=provenance['PhysicalPolarityConfirmed'],
       support=support_qc,sn={},missing={},sign_inverted=False,source_sha256=native['ImageSHA256'],offset=float(offset),
       reference_voxels=int(roi.sum()),voxel_count_T1=int(csf.sum()),raw_median=float(samples.double().quantile(.5)),
       zero_refit=float(again),model=info,source_grid=list(src.shape),fields={},ventricles_sha256=digest(vent))
    print('reference',detail,flush=True)
    put(raw_t1,t,g/'QSM_raw_spline_to_T1.nii.gz')
    write(g/'QSM_raw_spline_to_T1.json',metadata(g/'QSM_raw_spline_to_T1.nii.gz',provenance))
    put(roi.byte(),t,g/'QSM_reference_mask_to_T1.nii.gz')
    put(corr,src,g/'QSM_csf.nii.gz')
    check(torch.equal(arr(image(g/'QSM_csf.nii.gz',src)),corr),'QSM readback')
    detail['native_s']=time.perf_counter()-start
    ids=read(g/'base_idps.json')
    corrected=metadata(g/'QSM_csf.nii.gz',provenance,'CSF')
    corrected.update(offset=detail['offset'],source=path.name,details='qsm_reference.json')
    detail['csf_sha256']=corrected['ImageSHA256']
    dest=work/'mni/qsm';dest.mkdir(exist_ok=True,parents=True)
    files=[]
    mapping_start=time.perf_counter()
    for space,ref in [('T1',t),('MNI1',image(assets/'MNI152_T1_1mm.nii.gz'))]:
        standard=space=='MNI1'
        raw=project(src,ref,True) if standard else raw_t1
        tmp=project(g/'QSM_csf.nii.gz',ref,standard)
        weight=project(g/'QSM_support_mask.nii.gz',ref,standard,'nearest')
        brain_mask=arr(image(assets/'MNI152_T1_1mm_brain_mask.nii.gz',ref))>.5 if standard else brain
        valid=(weight>.5)&brain_mask
        check(valid.sum()>1000 and tmp[valid].std()>0,'QSM projected support')
        values=torch.where(valid,tmp,0.)
        detail[space+'_valid_fraction']=float(valid.sum()/brain_mask.sum())
        if space=='T1':
            put(values,t,g/'QSM_csf_to_T1.nii.gz')
            write(g/'QSM_csf_to_T1.json',dict(metadata(g/'QSM_csf_to_T1.nii.gz',provenance,'CSF'),offset=float(offset)))
            masks=((i,seg==code) for i,code in enumerate([10,49,11,50,12,51,13,52,17,53,18,54,26,58]))
        else:
            label='desc-QSMcoverage_mask'
            stem=f'{session.parent.name}_{session.name}_space-MNI152_res-1_{label}'
            target=dest/(stem+'.nii.gz')
            support=nb.Nifti1Image(valid.byte().cpu().numpy(),ref.affine)
            support.set_sform(ref.affine,4)
            support.set_qform(ref.affine,4)
            support.header.set_xyzt_units('mm','sec')
            nb.save(support,target)
            row=dict(group='qsm',label=label,resolution_mm=1,shape='x'.join(map(str,ref.shape)),voxel_count_nonzero=int(valid.sum()),
                  interpolation='nearest',source='gre/QSM_support_mask.nii.gz',file='mni/qsm/'+target.name,sha256=digest(target))
            files.append(row)
            write(dest/(stem+'.json'),dict(row=row,sha256=row['sha256'],units='binary'))
            label='desc-CSFreferenced_QSM'
            stem=f'{session.parent.name}_{session.name}_space-MNI152_res-1_{label}'
            target=dest/(stem+'.nii.gz')
            obj=nb.Nifti1Image(values.cpu().numpy(),ref.affine)
            obj.set_sform(ref.affine,4);obj.set_qform(ref.affine,4)
            obj.header.set_xyzt_units('mm','sec')
            nb.save(obj,target)
            check(torch.equal(arr(image(target,ref)),values),'MNI QSM readback')
            row=dict(group='qsm',label=label,resolution_mm=1,shape='x'.join(map(str,ref.shape)),voxel_count_nonzero=int(torch.count_nonzero(values)),
                  interpolation='spline and nearest-neighbour support',source='gre/QSM_csf.nii.gz',file='mni/qsm/'+target.name,sha256=digest(target))
            files.append(row)
            write(dest/(stem+'.json'),dict(metadata(target,provenance,'CSF'),row=row,sha256=row['sha256'],
                                           reference_region='lateral ventricular CSF',offset=float(offset)))
            t2=arr(image(g/'T2star_ms_to_MNI1.nii.gz',ref))
            fit=arr(image(g/'valid_brain_to_MNI1.nii.gz',ref))>.5
            masks=((14+i,arr(image(assets/('SN_mask_'+side+'.nii.gz'),ref))>0) for i,side in enumerate(['Left','Right']))
        for i,m in masks:
            if i<14:m=F.max_pool3d((~m).float()[None,None],(3,3,1),1,(1,1,0))[0,0]==0
            field=str(ms.number(105)+i)
            selected=m&valid
            if i>=14:
                selected,sn=positive_sn(m,valid,values,t2,fit)
                t2_key=ms.key(121+i-14)
                sn.update(field=field,t2_field=t2_key)
                detail['sn']['Left' if i==14 else 'Right']=sn
                if sn['covered']<max(10,.7*int(m.sum())) or sn['positive']<10:
                    sn['reason']='Insufficient coverage or positive voxels'
                    continue
                if sn['t2_ms'] is not None:ids[t2_key]=sn['t2_ms']
            else:
                if selected.sum()<max(10,.7*int(m.sum())):
                    detail['missing'][field]=dict(n=int(selected.sum()),support=int(m.sum()),
                                                  reason='Too few voxels in eroded region' if int(m.sum())<10 else 'Insufficient QSM coverage')
                    continue
            val=float(values[selected].double().quantile(.5))
            reference_median=float(raw[selected].double().quantile(.5))
            previous=reference_median
            detail['fields'][field]=dict(before=previous,after=val,space=space,n=int(selected.sum()),support=int(m.sum()),
                                raw_same_mask=reference_median,interpolation_difference=val-(reference_median-float(offset)))
            ids[field]=val
        detail[space+'_s']=time.perf_counter()-mapping_start
        mapping_start=time.perf_counter()
    write(dest/'manifest.json',dict(files=files,seconds=detail['MNI1_s'],template='MNI152_T1_1mm.nii.gz'))
    torch.cuda.synchronize()
    detail.update(seconds=time.perf_counter()-start,peak_bytes=torch.cuda.max_memory_allocated())
    write(g/'QSM_csf.json',corrected)
    write(g/'qsm_reference.json',detail)
    write(g/'idps.json',ids)
    print('CSF done',detail['seconds'],detail['peak_bytes'],flush=True)
    index(work)
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    for k in ('work','session','assets'):ap.add_argument('--'+k,type=Path,required=True)
    run(**vars(ap.parse_args()))
