"""FNIT GRE registration and regional measurements."""
import measurement_schema as ms
import torch,numpy as np
from fnit.applywarp import TorchApplyWarp
from fnit.flirt.core import TorchFLIRT
from gre import image,tensor,put,dump
from qsm_units import checked,metadata
from anat_extended import measurecost1
def axes(x):
    mm=np.diag([*x.header.get_zooms()[:3],1.])
    if np.linalg.det(x.affine[:3,:3])>0:
        mm[0,3]=mm[0,0]*(x.shape[0]-1)
        mm[0,0]*=-1
    return mm
def regions(a):
    src,an=a.out,a.anat
    def read(k,r=src):return image(r/(k+'.nii.gz'))
    M,T,mask=read('magnitude_echo1'),read('T1',an),read('T1_mask',an)
    brain=tensor(mask)>.5
    initial=axes(T)@np.linalg.inv(T.affine)@M.affine@np.linalg.inv(axes(M))
    np.savetxt(src/'header.mat',initial)
    mat=src/'gre_to_t1.mat'
    if not mat.exists():
        engine=TorchFLIRT(device='cuda:0',execution='cuda_fast',memory_budget_gb=8,dof=6,
                          cost='corratio',angular_search=True)
        registration=engine(M,T)
        np.savetxt(mat,registration.matrix)
    A=np.loadtxt(mat)
    R=A@np.linalg.inv(initial)
    angle=float(np.degrees(np.arccos(np.clip((np.trace(R[:3,:3])-1)/2,-1.,1.))))
    shift=float(np.linalg.norm(((R-np.eye(4))@np.r_[np.array(T.shape)*T.header.get_zooms()[:3]/2,1.])[:3]))
    sample=TorchApplyWarp(device='cuda:0')
    m=tensor(sample(mask,M,premat=np.linalg.inv(A),interpolation='trilinear').image)>.5
    put((m&(tensor(read('fit_mask'))>0)).byte(),M,src/'valid_brain.nii.gz')
    b=put(tensor(M)*m,M,src/'magnitude_brain.nii.gz')
    qsm=src/'QSM_vendor.nii.gz'
    info=checked(qsm)['QSMProvenance'] if qsm.is_file() else None
    ids={}
    qc=dict(rotation_deg=angle,center_shift_mm=shift,rois={})
    def add(k,x,roi,valid):
        n=int(roi.sum())
        y=x[roi&valid&x.isfinite()]
        count=y.numel()
        qc['rois'][str(k)]={'n':n,'valid':count}
        if count>=max(10,.7*n):ids[str(k)]=float(torch.quantile(y.double(),.5))
    for space,ref in [('T1',T),('MNI1',read('MNI152_T1_1mm',a.assets))]:
        opts={} if space=='T1' else dict(warp=an/'T1_to_MNI_warp.nii.gz',warp_convention='relative')
        values={}
        for k in ('T2star_ms','QSM_vendor','valid_brain','magnitude_rms','magnitude_echo1','R2star_Hz','SWI_vendor'):
            if space=='MNI1' and k not in ('T2star_ms','QSM_vendor','valid_brain'):continue
            if not (src/(k+'.nii.gz')).exists():continue
            r=sample(read(k),ref,premat=A,interpolation='nearest' if k=='valid_brain' else 'trilinear',**opts)
            projected=src/(k+'_to_'+space+'.nii.gz')
            r.save(projected)
            if k=='QSM_vendor':
                dump(projected.with_suffix('').with_suffix('.json'),metadata(projected,info))
            values[k]=tensor(r.image)
        if space=='T1':
            ids[ms.key(855)]=float(measurecost1(read('magnitude_echo1_to_T1'),read('T1_brain',an),mask,np.eye(4)))
            qc.update(registration='GRE echo 1 to T1, rigid 6 DOF, correlation ratio',measurecost_source='magnitude_echo1_to_T1')
        t=values['T2star_ms']
        valid=(values['valid_brain']>.5)&(t>0)
        q=values.get('QSM_vendor')
        if q is not None and space=='T1':
            qc['qsm_inside']=float(((q!=0)&brain).sum()/(q!=0).sum().clamp_min(1))
        if space=='T1':
            qc['coverage']=float((valid&brain).sum()/brain.sum())
            qc['pass']=bool(qc['coverage']>.55 and shift<15 and angle<12 and qc.get('qsm_inside',1)>.75)
            print('alignment',qc,flush=True)
            if not qc['pass']:
                dump(src/'registration_failed.json',qc)
                raise ValueError('GRE registration needs review')
            labels=an/'first/T1_first_all_fast_firstseg.nii.gz'
            if not labels.is_file():labels=an/'aseg_to_T1.nii.gz'
            if not labels.is_file():continue
            seg=tensor(image(labels,T))
            qc['subcortex']='FNIT FIRST' if 'first' in labels.name else 'FNIT aseg'
            masks=((i,seg==code) for i,code in enumerate([10,49,11,50,12,51,13,52,17,53,18,54,26,58]))
        else:
            masks=((14+i,tensor(image(a.assets/('SN_mask_'+s+'.nii.gz'),ref))>0) for i,s in enumerate(['Left','Right']))
        for i,roi in masks:
            add(ms.number(151)+i if i<14 else ms.number(121)+i-14,t,roi,valid)
    # QSM fields must remain unavailable until the CSF stage finishes.
    # Cache the immutable measurements separately from the combined final table.
    if info:dump(src/'base_idps.json',ids)
    dump(src/'idps.json',ids)
    qc.update(n_fields=len(ids),qsm='ppb, see qsm_reference.json for CSF correction' if info else None,
              QSMProvenance=info)
    return qc
