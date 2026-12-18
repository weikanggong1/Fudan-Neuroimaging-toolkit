"""Reference reconstructed susceptibility to ventricular CSF in native GRE space."""
import argparse,os,shutil,tempfile,subprocess as sp,hashlib,json
from pathlib import Path
import nibabel as nb
import numpy as np
from scipy import ndimage as ndi
from finish_mni import resolve
from gre_scanner import ppb_proof

def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as stream:
        for b in iter(lambda:stream.read(1048576),b''):h.update(b)
    return h.hexdigest()
def require(x,message):
    if not x:raise ValueError(str(message))
def data(p,ref=None):
    n=nb.load(p)
    if ref is not None:
        require(n.shape==ref.shape and np.allclose(n.affine,ref.affine,atol=.001,rtol=0),'Grid mismatch '+str(p))
    a=n.get_fdata(dtype=np.float32,caching='unchanged')
    require(a.ndim==3 and np.isfinite(a).all(),p)
    return a
def save(p,x,ref):
    im=nb.Nifti1Image(x,ref.affine)
    im.set_qform(ref.affine,int(ref.header['qform_code']) or 1)
    im.set_sform(ref.affine,int(ref.header['sform_code']) or 1)
    im.header.set_xyzt_units('mm')
    nb.save(im,p)
def generate(root,tools):
    root=Path(root).resolve();tools=Path(tools).resolve()
    raw=root/'gre/QSM_vendor.nii.gz'
    if not raw.exists():return
    proof=ppb_proof(raw.parent)
    a=root/'anat'; reg=root/'gre_reg'
    std=Path(os.environ['FSLDIR'])/'data/standard'
    matrix=reg/'gre_to_t1.mat'
    t1=a/'T1.nii.gz'
    tmask=a/'T1_mask.nii.gz'
    warp=resolve(root,'anat/T1_to_MNI_warp.nii.gz')
    sig={p.name:sha(p) for p in [raw,raw.parent/'QSM_vendor.json',matrix,warp,tmask,a/'fast/T1_brain_pve_0.nii.gz',resolve(root,'anat/MNI_to_T1_warp.nii.gz')]}
    report=reg/'csf_reference.json'
    if report.exists():
        old=json.loads(report.read_text())
        require(old['source_sha256']==sig and old.get('units')=='ppb' and old.get('physical_units_confirmed') is True,
                'Source or units changed since CSF referencing')
        for name,digest in old['output_sha256'].items():require(sha(resolve(root,'gre_reg/'+name))==digest,name)
        return old
    from qsm_templates import reference
    paths=[]
    with tempfile.TemporaryDirectory(dir=reg,prefix='.csf-') as work:
        tmp=Path(work)
        def run(*args):
            print(*args,flush=True)
            sp.run(list(map(str,args)),cwd=tmp,check=True,env=dict(os.environ,OMP_NUM_THREADS='1',FSLOUTPUTTYPE='NIFTI_GZ'))
        def result(label):
            p=tmp/(label+'.nii.gz')
            paths.append(p)
            return p
        def to_t1(src,dst,interp):
            run('flirt','-in',src,'-ref',t1,'-applyxfm','-init',matrix,'-out',dst,'-interp',interp,'-datatype','float')
        # Work independently of a concurrent BIANCA job and of FLAIR availability.
        for path,name in [(a/'T1_unbiased.nii.gz','T1_unbiased'),(a/'T1_unbiased_brain.nii.gz','T1_unbiased_brain'),(a/'fast/T1_brain_pve_0.nii.gz','T1_brain_pve_0'),
                          (resolve(root,'anat/MNI_to_T1_warp.nii.gz'),'MNI_to_T1_warp')]:
            (tmp/(name+'.nii.gz')).symlink_to(path)
        run('make_bianca_mask','T1_unbiased.nii.gz','T1_brain_pve_0.nii.gz','MNI_to_T1_warp.nii.gz')
        vent=result('CSFventricles')
        run('fslmaths','T1_unbiased_ventmask','-kernel','sphere','1','-ero','-bin','-mas',tmask,vent,'-odt','char')
        unreferenced=tmp/'source_T1.nii.gz'
        to_t1(raw,unreferenced,'spline')
        ref=nb.load(t1)
        roi=data(vent,ref)>.5;v=data(unreferenced,ref)
        sample=v[roi&(v!=0)]
        require(len(sample)>=100 and np.std(sample)>0,'Insufficient nonzero ventricular data')
        value,model=reference(tools/'idp/qsm',sample)
        value=float(value)
        require(np.isfinite(value) and sample.min()<=value<=sample.max(),'Invalid ventricular reference')
        print('Ventricles',len(sample),'CSF offset (ppb)',value,flush=True)
        im=nb.load(raw);x=data(raw,im)
        nonzero=x!=0
        source=result('QSMcsf');support=result('QSMcsfCoverage')
        adjusted=np.where(nonzero,x.astype(np.float64)-value,0).astype(np.float32)
        save(source,adjusted,im)
        save(support,nonzero.astype(np.uint8),im)
        del adjusted
        coverage={}
        for space,refimg,mask in [('T1',t1,tmask),('MNI1',std/'MNI152_T1_1mm.nii.gz',std/'MNI152_T1_1mm_brain_mask.nii.gz')]:
            q=result('QSMcsf_to_'+space)
            z=result('QSMcsfCoverage_to_'+space)
            if space=='T1':
                to_t1(source,q,'spline');to_t1(support,z,'nearestneighbour')
            else:
                for orig,dst,interp in [(source,q,'spline'),(support,z,'nn')]:
                    run('applywarp','--rel','--in='+str(orig),'--ref='+str(refimg),'--warp='+str(warp),
                        '--premat='+str(matrix),'--out='+str(dst),'--interp='+interp,'--datatype=float')
            target=nb.load(refimg);brain=data(mask,target)>.5
            keep=(data(z,target)>.5)&brain
            y=data(q,target)
            require(keep.sum()>1000 and np.std(y[keep])>0,'Empty QSM coverage')
            save(z,keep.astype(np.uint8),target)
            save(q,np.where(keep,y,0).astype(np.float32),target)
            coverage[space]=dict(valid_voxels=int(keep.sum()),brain_fraction=float(keep.sum()/brain.sum()))
        for stem in ('QSMcsf','QSMcsf_to_T1','QSM_vendor_to_T1'):
            image=(reg if stem=='QSM_vendor_to_T1' else tmp)/(stem+'.nii.gz')
            if not image.exists():continue
            meta=dict(Units='ppb',SignInverted=False,PhysicalPolarityConfirmed=False,ImageSHA256=sha(image),
                      CSFReferenced=stem.startswith('QSMcsf'),SourceSHA256=proof['OutputSHA256'])
            if meta['CSFReferenced']:meta['CSFReferenceValue']=value
            side=tmp/(stem+'.json')
            side.write_text(json.dumps(meta,indent=2,allow_nan=False)+'\n')
            paths.append(side)
        audit=dict(reference_value=value,reference_region='Ventricular CSF, make_bianca_mask, 1 mm spherical erosion',
                   operation='native QSM minus CSF reference on nonzero scanner support, spline to T1 and MNI1',
                   source_sha256=sig,voxel_count=len(sample),ventricle_count=int(roi.sum()),
                   sample_percentiles_01_25_50_75_99=np.percentile(sample,[1,25,50,75,99]).tolist(),
                   model=model,coverage=coverage,units='ppb',physical_units_confirmed=True,
                   unit_source=proof['UnitSource'],input_units=proof['SourceUnits'],scale_to_ppb=proof['ScaleToPPB'],
                   sign_inverted=False,sign_confirmed=False,output_sha256={p.name:sha(p) for p in paths})
        (tmp/report.name).write_text(json.dumps(audit,indent=2,allow_nan=False,ensure_ascii=False)+'\n')
        for p in paths:
            dest=reg/p.name
            if dest.exists():require(sha(p)==sha(dest),'Conflicting earlier CSF calculation')
            else:p.rename(dest)
        (tmp/report.name).rename(report)
        return audit

if __name__=='__main__':
    os.umask(0o077)
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--tools',type=Path,required=True)
    a=p.parse_args()
    generate(a.out,a.tools)
