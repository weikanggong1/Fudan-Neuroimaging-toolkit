"""HEAD ASL registration in T1 space and one-step scalar resampling into MNI.

Registration uses only the upstream anatomical reference. Signed delta-M
images do not drive alignment and are never interpreted as calibrated CBF.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile

import nibabel as nb
import numpy as np


def require(condition, message):
    if not condition:
        raise ValueError(str(message))


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def save_json(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False)+'\n',
                    encoding='utf-8')


def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1<<20), b''):
            h.update(block)
    return h.hexdigest()


def nii(folder, key):
    return folder/(key+'.nii.gz')


def check_grid(image, ref, name):
    require(image.shape[:3]==ref.shape[:3] and
            np.allclose(image.affine,ref.affine,rtol=0,atol=.002),'Grid mismatch '+name)


def load3(path, ref=None, binary=False):
    image=nb.load(path)
    if ref is not None:
        check_grid(image,ref,path.name)
    require(image.ndim==3,'Expected 3D '+path.name)
    data=image.get_fdata(dtype=np.float32,caching='unchanged')
    require(np.isfinite(data).all(),'Nonfinite '+path.name)
    if binary:
        require(np.all((data==0)|(data==1)) and data.any(),'Invalid mask '+path.name)
        data=data>0
    return image,data


def inputs(out):
    src=out/'asl'
    qc=read_json(src/'qc.json')
    kind=qc['reference_type']
    require(kind in ('M0','control','verified'),'Unverified ASL reference')
    require(qc.get('pass',True) is True,'Upstream ASL QC failed')
    quantitative=qc.get('quantitative',False)
    require(isinstance(quantitative,bool),'Expected quantitative boolean')
    delays=qc['pld_s']
    require(isinstance(delays,list) and delays and
            all(d is None or (type(d) in (int,float) and np.isfinite(d) and d>=0)
                for d in delays),'Invalid PLDs in seconds')
    ref,ref_data=load3(nii(src,'reference'))
    _,mask=load3(nii(src,'mask'),ref,True)
    require(np.ptp(ref_data[mask])>0,'Constant ASL reference inside brain mask')
    require(int(ref.header['sform_code']) or int(ref.header['qform_code']),
            'ASL reference lacks spatial orientation')
    allowed=['reference','deltam']
    for name in ('perfusion','vendor_cbf'):
        if nii(src,name).is_file():
            allowed.append(name)
    if quantitative:
        require(None not in delays,'Quantitative output with unknown PLD')
        allowed.append('cbf')
        if nii(src,'att').is_file():
            require(len(set(delays))>1,'ATT requires multiple PLDs')
            allowed.append('att')
    for name in allowed[1:]:
        image=nb.load(nii(src,name))
        check_grid(image,ref,name)
        if name=='deltam':
            require(image.ndim in (3,4) and (image.shape[3] if image.ndim==4 else 1)==len(delays),
                    'Mismatch between PLDs and delta-M volumes')
        else:
            require(image.ndim==3,'Expected 3D '+name)
        values=image.get_fdata(dtype=np.float32,caching='unchanged')
        require(np.isfinite(values).all(),'Nonfinite '+name)
    files=[src/'qc.json',nii(src,'mask')]+[nii(src,n) for n in allowed]
    return dict(reference_type=kind,pld_s=delays,quantitative=quantitative,images=allowed,
                skipped_uncalibrated=[key for key in ('cbf','att') if not quantitative
                                      and nii(src,key).is_file()],
                input_sha256={p.name:sha(p) for p in files})


def axes(image):
    """FLIRT's scaled voxel coordinates use a radiological x axis."""
    a=np.diag([*image.header.get_zooms()[:3],1.])
    if np.linalg.det(image.affine[:3,:3])>0:
        a[0,3]=(image.shape[0]-1)*a[0,0]
        a[0,0]*=-1
    return a


def initial_matrix(asl,t1):
    h=axes(t1)@np.linalg.inv(t1.affine)@asl.affine@np.linalg.inv(axes(asl))
    # Remove numerical shear in rounded DICOM orientations, keeping the centre fixed.
    u,s,v=np.linalg.svd(h[:3,:3])
    require(np.linalg.det(u@v)>0 and np.max(np.abs(s-1))<.025,
            'Scanner geometry cannot supply a rigid ASL initialization')
    ctr=nb.affines.apply_affine(axes(asl),(np.asarray(asl.shape)-1)/2.)
    h[:3,3]+=(h[:3,:3]-u@v)@ctr
    h[:3,:3]=u@v
    return h


def overlap(mask, brain):
    shared=int((mask&brain).sum())
    n,m=int(mask.sum()),int(brain.sum())
    return dict(mask_voxels=n,t1_voxels=m,intersection_voxels=shared,
                dice=float(2*shared/max(n+m,1)),t1_coverage=float(shared/max(m,1)),
                mask_inside_fraction=float(shared/max(n,1)))


def similarity(a,b):
    """Normalized mutual information on the same support, without background zeros."""
    require(a.size>=256,'Insufficient shared brain voxels')
    step=max(1,len(a)//250000)
    a,b=a[::step],b[::step]
    def clip(x):
        low,high=np.percentile(x,[.5,99.5])
        require(high>low,'Insufficient anatomical contrast')
        return np.clip(x,low,high)
    joint=np.histogram2d(clip(a),clip(b),bins=48)[0]
    joint/=joint.sum()
    def entropy(v):
        p=v[v>0]
        return -float(np.sum(p*np.log(p)))
    ha,hb=entropy(joint.sum(1)),entropy(joint.sum(0))
    require(min(ha,hb)>0,'Zero entropy')
    return float((ha+hb-entropy(joint))/np.sqrt(ha*hb))


def candidate(name, matrix, header, source, t1, ref_path, mask_path, brain, t1_data, tmp, fsl, run):
    """Independently reslice and score each proposed rigid transform."""
    mat=np.loadtxt(matrix)
    require(mat.shape==(4,4) and np.isfinite(mat).all() and
            np.allclose(mat[3],[0,0,0,1],atol=1e-5),'Invalid affine')
    R=mat[:3,:3]
    require(np.linalg.det(R)>0 and np.allclose(R.T@R,np.eye(3),atol=.002),'Nonrigid affine')
    change=mat@np.linalg.inv(header)
    center=nb.affines.apply_affine(axes(t1),(np.asarray(t1.shape)-1)/2.)
    shift=float(np.linalg.norm(nb.affines.apply_affine(change,center)-center))
    angle=float(np.degrees(np.arccos(np.clip((np.trace(change[:3,:3])-1)/2.,-1.,1.))))
    for key,img,interp in [('ref',source,'trilinear'),('mask',mask_path,'nearestneighbour')]:
        run('flirt','-in',img,'-ref',ref_path,'-applyxfm','-init',matrix,
            '-interp',interp,'-datatype','float','-out',nii(tmp,name+'_'+key))
    _,warped=load3(nii(tmp,name+'_ref'),t1)
    _,mask=load3(nii(tmp,name+'_mask'),t1,True)
    metrics=overlap(mask,brain)
    use=mask&brain
    mi=similarity(t1_data[use],warped[use])
    # Record the independent FSL cost, never compare costs from different optimizers.
    cost=float(run('flirt','-in',source,'-ref',ref_path,'-refweight',os.environ['T1MASK'],
                   '-init',matrix,'-cost','normmi','-schedule',
                   fsl/'etc/flirtsch/measurecost1.sch').split()[0])
    require(np.isfinite(cost),'Invalid FSL alignment cost')
    # Operational guardrails for gross failures. The overlay still needs review.
    acceptable=bool(shift<=30 and angle<=20 and metrics['mask_inside_fraction']>=.55
                    and metrics['t1_coverage']>=.30 and metrics['dice']>=.45)
    metrics.update(method=name,rotation_deg=angle,center_shift_mm=shift,
                   determinant=float(np.linalg.det(R)),normalized_mutual_information=mi,
                   fsl_measurecost_normmi=cost,score=float(mi+.25*metrics['dice']),
                   acceptable=acceptable)
    return metrics

def register(out):
    out=Path(out).resolve()
    src,reg=out/'asl',out/'asl_reg'
    fsl=Path(os.environ['FSLDIR']).resolve()
    refpath,maskpath=nii(src,'reference'),nii(src,'mask')
    target,tm,tb=[Path(os.environ[k]).resolve() for k in ('T1','T1MASK','T1BRAIN')]
    meta=inputs(out)
    asl=nb.load(refpath)
    t1=nb.load(target)
    _,brain=load3(tm,t1,True)
    _,t1data=load3(tb,t1)
    header=initial_matrix(asl,t1)
    reg.mkdir(mode=0o700)
    np.savetxt(reg/'header.mat',header,fmt='%.12g')
    qa=dict(**meta,candidates=[],warnings=[],selection='MI / sqrt(H1 * H2) + 0.25 * Dice',
            reference_grid=list(asl.shape),reference_spacing_mm=list(map(float,asl.header.get_zooms()[:3])))
    qa['pass']=False
    with tempfile.TemporaryDirectory(prefix='.registration-',dir=reg) as directory:
        tmp=Path(directory)
        def run(tool,*args):
            command=[str(fsl/'bin'/tool)]+[str(x) for x in args]
            p=subprocess.run(command,cwd=tmp,env=dict(os.environ,TMPDIR=directory),
                             text=True,capture_output=True,check=False)
            with (reg/'registration.log').open('a',encoding='utf-8') as log:
                log.write(' '.join(command)+'\n'+p.stdout+p.stderr+'\n')
            if p.returncode:
                raise RuntimeError(tool+' failed. Check registration.log')
            return p.stdout
        for name in ('header','normmi','corratio'):
            mat=reg/(name+'.mat')
            try:
                if name!='header':
                    options=['-inweight',maskpath] if name=='corratio' else []
                    run('flirt','-in',refpath,'-ref',target,'-refweight',tm,
                        '-init',reg/'header.mat','-nosearch','-dof','6','-cost',name,
                        '-omat',mat,*options)
                qa['candidates'].append(candidate(name,mat,header,refpath,t1,target,maskpath,
                                                  brain,t1data,tmp,fsl,run))
            except (ValueError,RuntimeError,IndexError,OSError,np.linalg.LinAlgError) as exc:
                qa['candidates'].append(dict(method=name,acceptable=False,error=str(exc)))
        safe=[r for r in qa['candidates'] if r['acceptable']]
        if not safe:
            save_json(reg/'qc.json',qa)
            raise RuntimeError('No acceptable ASL registration. Review asl_reg/qc.json and registration.log.')
        best=max(safe,key=lambda row:row['score'])
        chosen=best['method']
        qa.update(chosen=chosen,selected=best)
        if chosen=='header':
            qa['warnings'].append('Scanner geometry selected. Review the alignment overlay manually.')
        if best['dice']<.75 or best['center_shift_mm']>12 or best['rotation_deg']>10:
            qa['warnings'].append('Review ASL overlap and rigid correction on the T1 overlay.')
        if best['normalized_mutual_information']<.01:
            qa['warnings'].append('Weak anatomical contrast agreement. Review the reference and T1 contours.')
        forward,inverse=reg/'asl_to_t1.mat',reg/'t1_to_asl.mat'
        forward.write_bytes((reg/(chosen+'.mat')).read_bytes())
        run('convert_xfm','-omat',inverse,'-inverse',forward)
        pair=np.loadtxt(inverse)@np.loadtxt(forward)
        qa['inverse_max_abs_error']=float(np.max(abs(pair-np.eye(4))))
        require(qa['inverse_max_abs_error']<.001,'ASL/T1 matrix inversion failed')
        run('flirt','-in',tm,'-ref',refpath,'-applyxfm','-init',inverse,
            '-interp','nearestneighbour','-out',reg/'mask_from_T1')
        run('fslmaths',maskpath,'-mas',reg/'mask_from_T1','-bin',reg/'valid_brain','-odt','char')
        _,valid=load3(nii(reg,'valid_brain'),asl,True)
        qa['valid_native_voxels']=int(valid.sum())
        run('fslmaths',nii(tmp,chosen+'_mask'),'-bin',reg/'mask_to_T1','-odt','char')
        run('fslmaths',reg/'mask_to_T1','-mas',tm,reg/'valid_brain_to_T1','-odt','char')
        _,valid_t1=load3(nii(reg,'valid_brain_to_T1'),t1,True)
        qa['valid_t1_voxels']=int(valid_t1.sum())
        for name in meta['images']:
            if name=='reference':
                mapped=nii(tmp,chosen+'_ref')
            else:
                mapped=nii(tmp,name+'_to_T1')
                run('applywarp','--in='+str(nii(src,name)),'--ref='+str(target),
                    '--premat='+str(forward),'--out='+str(mapped),'--interp=trilinear','--datatype=float')
            path=nii(reg,name+'_to_T1')
            run('fslmaths',mapped,'-mas',reg/'valid_brain_to_T1',path,'-odt','float')
            im=nb.load(path)
            check_grid(im,t1,path.name)
            n=len(meta['pld_s']) if name=='deltam' else 1
            require(im.ndim in (3,4) and (im.shape[3] if im.ndim==4 else 1)==n,
                    'ASL volume count changed '+name)
        qa['matrix_sha256']=sha(forward)
        qa['valid_mask_sha256']=sha(nii(reg,'valid_brain'))
        qa['pass']=True
        save_json(reg/'qc.json',qa)
    if os.environ.get('TOOLS'):
        from asl_idp import signal_regions
        print(json.dumps(signal_regions(out,os.environ['TOOLS'],reg),allow_nan=False))
    print(json.dumps(dict(chosen=chosen,selected=best,warnings=qa['warnings']),allow_nan=False))


def generate(out,resources,stage,writer):
    """Apply ASL-to-T1 and T1-to-MNI in one interpolation per 3D map."""
    from finish_mni import resolve
    out=Path(out)
    require(stage=='asl_reg' and writer.grid.shape==(182,218,182),'Expected 1 mm ASL publication')
    src,reg=out/'asl',out/'asl_reg'
    qa=read_json(reg/'qc.json')
    require(qa.get('pass') is True,'ASL registration QC did not pass')
    meta=inputs(out)
    require(all(qa.get(k)==v for k,v in meta.items()),'ASL inputs changed after registration')
    native=read_json(src/'qc.json')
    signal=native.get('signal','delta-M in input units')
    pre=reg/'asl_to_t1.mat'
    valid=nii(reg,'valid_brain')
    require(sha(pre)==qa['matrix_sha256'] and sha(valid)==qa['valid_mask_sha256'],
            'ASL registration files changed')
    warp=resolve(out,'anat/T1_to_MNI_warp.nii.gz')
    p=writer.image('ASLCoverage',valid,warp=warp,premat=pre,kind='mask',unit='binary',
                   note='ASL brain mask intersected with T1 brain in native ASL space.')
    _,mask=load3(p,writer.grid,True)
    _,atlas=load3(writer.ref.with_name('MNI152_T1_1mm_brain_mask.nii.gz'),writer.grid,True)
    overlap_mni=overlap(mask,atlas)
    require(overlap_mni['intersection_voxels']>0,'ASL coverage does not overlap MNI brain')
    info=dict(reference_type=meta['reference_type'],quantitative=meta['quantitative'],signal=signal,
              pld_s=meta['pld_s'],registration=qa['selected'],warnings=qa['warnings'],
              mni_brain_overlap=overlap_mni,skipped_uncalibrated=meta['skipped_uncalibrated'],
              labels_by_delay=[])
    specs={
        'reference':('ASLReference','a.u.','ASL registration reference ('+meta['reference_type']+').'),
        'perfusion':('ASLPerfusion','a.u.','Relative perfusion. Uncalibrated, not quantitative CBF.'),
        'vendor_cbf':('ASLVendorCBF','unverified scanner units',
                      'Vendor ASLcbf grayscale image. Scale and physical units unverified. Not quantitative CBF.'),
        'cbf':('ASLCBF','mL/100g/min','Calibrated cerebral blood flow fitted in native ASL space.'),
        'att':('ASLATT','s','Arterial transit time fitted in native ASL space.')}
    old=writer.mask
    def publish(label,path,unit,note,source_tag='',**extra):
        dst=writer.image(label,path,warp=warp,premat=pre,unit=unit,note=note,source_tag=source_tag)
        sidecar=dst.with_name(dst.name[:-7]+'.json')
        details=read_json(sidecar)
        details.update(ASLReferenceType=meta['reference_type'],**extra)
        save_json(sidecar,details)
    try:
        writer.mask=mask
        for key in meta['images']:
            source=nii(src,key)
            if key!='deltam':
                label,unit,note=specs[key]
                publish(label,source,unit,note,Quantitative=key in ('cbf','att'))
                continue
            image=nb.load(source)
            data=image.get_fdata(dtype=np.float32,caching='unchanged')
            for i,delay in enumerate(meta['pld_s']):
                label='ASLDeltaM%02d'%(i+1)
                path=source
                if image.ndim==4:
                    path=nii(writer.tmp,label)
                    nb.save(nb.Nifti1Image(data[...,i],image.affine),path)
                pld='unknown' if delay is None else ('%g s'%delay)
                publish(label,path,'a.u.',signal+'. PLD '+pld+'. Uncalibrated, not quantitative CBF.',
                        source_tag='asl/deltam.nii.gz',PostLabelingDelay=delay,
                        PostLabelingDelayUnits='s',SignalDefinition=signal,SourceVolumeIndex=i,Quantitative=False)
                info['labels_by_delay'].append(dict(label=label,pld_s=delay,source_volume_index=i))
    finally:
        writer.mask=old
    return info


if __name__=='__main__':
    os.umask(0o077)
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--register',required=True,type=Path)
    register(parser.parse_args().register)
