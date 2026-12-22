"""Publish voxelwise HEAD derivatives on the FSL MNI152NLin6Asym grids."""
from pathlib import Path
import csv, argparse, sys, os, json, tempfile, hashlib, shutil, subprocess as sp, re, importlib
from concurrent.futures import ThreadPoolExecutor,as_completed
import nibabel as nb
import numpy as np
from nibabel.processing import resample_from_to
from datetime import datetime

POLICY={'anat':1,'mra':1,'asl_reg':1,'bianca':1,'gre_reg':1,'freesurfer':1,'fs_extra':1,'tbss':2,'autoptx':2,'bold':2}
FOLDERS={'asl_reg':'asl','gre_reg':'gre','tbss':'dwi','bold':'func'}
SPACE='MNI152NLin6Asym'
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for block in iter(lambda:f.read(2**20),b''):h.update(block)
    return h.hexdigest()
def dump(path,document):
    path.write_text(json.dumps(document,indent=2,allow_nan=False,ensure_ascii=False)+'\n')
def same(im,ref):
    return im.shape[:3]==ref.shape[:3] and np.allclose(im.affine,ref.affine,rtol=0,atol=.0005)
def nii(folder,name):
    return folder/(name+'.nii.gz')

class Writer:
    def __init__(self,out,stage,folder,tmp):
        self.out,self.stage,self.tmp,self.folder=out,stage,tmp,folder
        self.fsl=Path(os.environ['FSLDIR'])
        self.mm=POLICY[stage]
        self.ref=self.fsl/'data/standard'/f'MNI152_T1_{self.mm}mm.nii.gz'
        self.grid=nb.load(self.ref)
        expected=(182,218,182) if self.mm==1 else (91,109,91)
        if self.grid.shape!=expected or not np.allclose(self.grid.header.get_zooms(),self.mm):
            raise ValueError('Unexpected standard grid')
        self.mask=None
        self.rows=[]
        self.names=set()
        self.prefix=out.parent.name+'_'+out.name+('_task-rest' if stage=='bold' else '')+f'_space-{SPACE}_res-{self.mm}'
    def describe(self,p):
        if not p:return ''
        try:return str(Path(p).relative_to(self.out))
        except ValueError:return Path(p).name
    def image(self,label,src,warp=None,premat=None,interp='trilinear',kind='continuous',unit='',note='',source_tag=''):
        if not re.fullmatch('[A-Za-z0-9]+',label) or label in self.names:raise ValueError(label)
        self.names.add(label)
        src=Path(src)
        if not src.is_file():raise FileNotFoundError(src)
        original=nb.load(src)
        coverage=self.stage=='mra' and label=='MRASupport'
        if kind in ('mask','label') and not coverage:interp='nn'
        suffix={'label':'dseg','mask':'mask','series':'bold' if self.stage=='bold' else 'dwi',
                'fraction':'probseg','density':'map'}.get(kind,'map')
        if label in ['T1w','T2w','FLAIR']:suffix=label
        name=self.prefix+'_desc-'+label+'_'+suffix
        target=nii(self.folder,name)
        raw=nii(self.tmp,'mapped'+label)
        if warp is not None or premat is not None:
            args=[str(self.fsl/'bin/applywarp'),'--ref='+str(self.ref),'--in='+str(src),'--out='+str(raw),
                  '--interp='+interp,'--datatype=float']
            if warp is not None:args+=['--warp='+str(warp),'--rel']
            if premat is not None:args+=['--premat='+str(premat)]
            sp.run(args,check=True,env=dict(os.environ,OMP_NUM_THREADS='1',FSLOUTPUTTYPE='NIFTI_GZ'))
            mapped=nb.load(raw)
        elif same(original,self.grid):
            mapped=original
            interp='identity'
        else:
            if original.ndim!=3:raise ValueError('4D inputs need warp or same grid')
            mapped=resample_from_to(original,(self.grid.shape,self.grid.affine),order={'nn':0,'trilinear':1,'spline':3}[interp])
        if not same(mapped,self.grid) or mapped.shape[3:]!=original.shape[3:]:
            raise ValueError('Wrong output grid or volume count '+label)
        if (kind=='series')!=(mapped.ndim==4):raise ValueError('Unexpected dimensionality '+label)
        x=mapped.get_fdata(dtype=np.float32,caching='unchanged')
        if not np.isfinite(x).all():raise ValueError('Non-finite voxels '+label)
        if coverage:
            x=(x>=.99999).astype(np.uint8)
            interp='linear support >= 0.99999'
        if self.mask is not None:
            if not x.flags.writeable:x=x.copy()
            x[~self.mask]=0
        if kind in ('mask','label'):
            if np.any(x!=np.rint(x)):raise ValueError('Non-integer segmentation '+label)
            if kind=='mask' and (x.min()<0 or x.max()>1):raise ValueError('Nonbinary mask '+label)
            if kind=='label' and not set(np.unique(x)).issubset(set(np.unique(np.asanyarray(original.dataobj)))|{0}):
                raise ValueError('New labels introduced '+label)
            x=x.astype(np.uint8 if kind=='mask' else np.int32)
        if kind=='fraction':
            if x.min()<-.001 or x.max()>1.001:raise ValueError('Invalid probability '+label)
            x=np.clip(x,0,1)
        if kind=='density' and x.min()<-1e-6:raise ValueError('Negative density '+label)
        if not x.any() and not (kind=='mask' or self.stage=='bianca'):raise ValueError('Empty output '+label)
        # Header is built from the MNI grid. Do not pass scanner metadata to a standard-space image.
        final=nb.Nifti1Image(x,self.grid.affine)
        final.set_sform(self.grid.affine,4);final.set_qform(self.grid.affine,4)
        final.header.set_xyzt_units('mm','sec' if final.ndim==4 else 'unknown')
        if final.ndim==4:
            dt=float(original.header.get_zooms()[3])
            if not np.isfinite(dt) or dt<=0:raise ValueError('Invalid temporal spacing')
            final.header.set_zooms((self.mm,self.mm,self.mm,dt))
        nb.save(final,target)
        reread=nb.load(target)
        if not same(reread,self.grid) or reread.shape!=x.shape or not np.allclose(reread.header.get_zooms()[:3],self.mm):
            raise ValueError('Readback failed '+name)
        finite=dict(minimum=float(x.min()),maximum=float(x.max()),nonzero=int(np.count_nonzero(x)))
        meta=dict(SpatialReference=SPACE,ReferenceImage=self.ref.name,Resolution=f'{self.mm} mm isotropic',
                  Interpolation=interp,Kind=kind,Units=unit or 'arbitrary',Source=source_tag or self.describe(src),
                  Warp=self.describe(warp),PreAffine=self.describe(premat),Note=note,Shape=list(x.shape),**finite)
        if final.ndim==4 and self.stage=='bold':meta.update(RepetitionTime=dt,TaskName='rest')
        dump(self.folder/(name+'.json'),meta)
        row=dict(stage=self.stage,label=label,resolution_mm=self.mm,shape='x'.join(map(str,x.shape)),kind=kind,
                 units=unit,relative_path=FOLDERS.get(self.stage,self.stage)+'/'+target.name,sha256=sha(target))
        self.rows.append(row)
        print(self.stage,label,row['shape'],flush=True)
        return target

def generate(out,tools,stage,w):
    a=out/'anat';warp=nii(a,'T1_to_MNI_warp')
    info={}
    if stage=='anat':
        f=w.image('Brain',nii(a,'T1_mask'),warp,kind='mask')
        w.mask=np.asanyarray(nb.load(f).dataobj)>0
        atlas=nb.load(w.ref.with_name('MNI152_T1_1mm_brain_mask.nii.gz')).get_fdata()>0
        info['brain_mask_dice']=float(2*(atlas&w.mask).sum()/(atlas.sum()+w.mask.sum()))
        fit=json.loads((a/'qc.json').read_text()).get('fnirt',{})
        if isinstance(fit,dict) and fit.get('resolution_mm')==1:
            from ukb_resources import verify as verified_resources
            template=verified_resources(tools/'ukb_oxford_1_9_2',group='t1')/'MNI152_T1_1mm_brain_mask.nii.gz'
            ox=np.asanyarray(nb.load(template).dataobj)>.5
            info['brain_mask_dice_oxford']=float(2*(ox&w.mask).sum()/(ox.sum()+w.mask.sum()))
            if info['brain_mask_dice_oxford']<.88:raise ValueError(info)
        if info['brain_mask_dice']<.88:raise ValueError(info)
        for label in ('T1w','T2w','FLAIR'):
            p=nii(a,('T1' if label=='T1w' else label)+'_brain')
            if not p.is_file() and label!='T1w':continue
            f=w.image(label,p,warp,interp='spline',note='Bias corrected and brain masked')
            if label=='T1w':
                t=np.asanyarray(nb.load(f).dataobj)
                b=nb.load(w.ref).get_fdata(dtype=np.float32)
                info['T1_inmask_Pearson']=float(np.corrcoef(t[atlas],b[atlas])[0,1])
        for i,label in enumerate(['CSF','GM','WM']):
            w.image('FAST'+label,nii(a/'fast',f'T1_brain_pve_{i}'),warp,kind='fraction',unit='fraction')
        w.mask=None
        w.image('FIRST',nii(a/'first','T1_first_all_fast_firstseg'),warp,kind='label',unit='index')
        w.image('FAST',nii(a/'fast','T1_brain_pveseg'),warp,kind='label',unit='index')
    elif stage=='mra':
        import mni_mra
        from finish_mni import MRA_LABELS
        info=mni_mra.generate(out,tools,stage,w) or {}
        if w.names!=MRA_LABELS:raise ValueError('Incomplete MRA MNI maps')
    elif stage=='bianca':
        w.image('WMH',nii(out/'bianca','WMH_mask'),warp,kind='mask',unit='binary')
        w.image('BIANCA',nii(out/'bianca','bianca_probability'),warp,kind='fraction',unit='fraction')
    elif stage=='gre_reg':
        reg=out/'gre_reg';g=out/'gre';pre=reg/'gre_to_t1.mat'
        if nii(g,'QSM_vendor').exists():
            from gre_scanner import ppb_proof
            proof=ppb_proof(g)
            rec=json.loads((reg/'csf_reference.json').read_text())
            if (rec.get('units')!='ppb' or rec.get('physical_units_confirmed') is not True
                    or rec['source_sha256'].get('QSM_vendor.json')!=sha(g/'QSM_vendor.json')
                    or rec['source_sha256'].get('QSM_vendor.nii.gz')!=proof['OutputSHA256']):
                raise ValueError('QSM units or reference changed before MNI export')
        # Map each native GRE image once. Never resample wrapped phase.
        m=w.image('GREcoverage',nii(reg,'mask_from_T1'),warp,pre,kind='mask')
        w.mask=np.asanyarray(nb.load(m).dataobj)>0
        valid=w.image('T2starFit',nii(reg,'valid_brain'),warp,pre,kind='mask')
        for label,name,unit in [('MagnitudeEcho1','magnitude_echo1','a.u.'),('MagnitudeRMS','magnitude_rms','a.u.'),
                                ('SWI','SWI_vendor','a.u.'),('QSMvendor','QSM_vendor','ppb')]:
            p=nii(g,name)
            if p.is_file():
                note='Scanner reconstruction in ppb before CSF referencing.' if label=='QSMvendor' else 'Scanner-space GRE source mapped into MNI'
                f=w.image(label,p,warp,pre,unit=unit,note=note)
                if label=='QSMvendor':
                    side=f.with_name(f.name[:-7]+'.json')
                    meta=json.loads(side.read_text())
                    meta.update(PhysicalUnitsConfirmed=True,SignConfirmed=False,SignInverted=False,
                                UnitSource=proof['UnitSource'],CSFReferenced=False,ImageSHA256=w.rows[-1]['sha256'])
                    dump(side,meta)
        if nii(g,'QSM_vendor').exists():
            from finish_mni import resolve
            info['csf_reference']=rec
            w.mask=None
            for key,label,kind in [('QSMcsfCoverage','QSMcoverage','mask'),('QSMcsf','QSM','continuous')]:
                p=resolve(out,'gre_reg/'+key+'_to_MNI1.nii.gz')
                if sha(p)!=rec['output_sha256'][p.name]:raise ValueError('Unverified QSM map')
                note='Ventricular CSF reference in ppb. Original sign retained. Native-to-MNI transform with '+('nearest-neighbour sampling.' if kind=='mask' else 'spline interpolation.')
                f=w.image(label,p,kind=kind,unit='binary' if kind=='mask' else 'ppb',note=note)
                side=f.with_name(f.name[:-7]+'.json')
                meta=json.loads(side.read_text())
                meta.update(CSFReferenceValue=rec['reference_value'],CSFReferenceUnits='ppb')
                if kind!='mask':
                    meta.update(PhysicalUnitsConfirmed=True,SignConfirmed=False,SignInverted=False,
                                UnitSource=proof['UnitSource'],CSFReferenced=True,ImageSHA256=w.rows[-1]['sha256'])
                dump(side,meta)
        w.mask=np.asanyarray(nb.load(valid).dataobj)>0
        for label,name,unit in [('R2star','R2star_Hz','1/s'),('T2star','T2star_ms','ms'),('FitR2','fit_r_squared','unitless')]:
            f=w.image(label,nii(g,name),warp,pre,unit=unit,note='Fit in native space. Each map is interpolated independently.')
            if label=='T2star':
                x=np.asanyarray(nb.load(f).dataobj)
                y=np.asanyarray(nb.load(nii(reg,'T2star_ms_to_MNI1')).dataobj)
                info['T2star_inmask_max_abs_diff_ms']=float(np.max(abs(x[w.mask]-y[w.mask])))
    elif stage=='bold':
        f=out/'func';q=json.loads((f/'qc.json').read_text())
        from bold_regression import verify
        info['nuisance']=verify(f,q)
        b=w.image('AROMA',nii(f,'clean_mni'),kind='series',unit='scaled signal',
                  note='Non-aggressive ICA-AROMA, high-pass, WM/CSF and 12 motion regressors before mapping')
        meta=b.with_name(b.name[:-7]+'.json')
        record=dict(json.loads(meta.read_text()),NuisanceRegression=info['nuisance'])
        if q.get('sdc'):
            record.update(sdc=q['sdc'],sdc_applied=q['sdc']!='none')
        dump(meta,record)
        series=nb.load(b)
        if series.shape[-1]!=q['n_volumes'] or abs(series.header.get_zooms()[3]-q['tr_s'])>.0001:
            raise ValueError('TR or length changed')
        data=series.get_fdata(dtype=np.float32)
        source=nii(f/q['work_dir'],'mni_mask')
        mask=(np.asarray(nb.load(source).dataobj)>.5)&np.any(data!=0,axis=3)
        mu=np.mean(data,axis=3,dtype=np.float64)
        sd=np.std(data,axis=3,ddof=1,dtype=np.float64)
        keep=mask & (sd>1e-6)
        ratio=np.divide(mu,sd,out=np.zeros_like(mu),where=keep)
        info.update(frames=int(series.shape[3]),TR_s=float(q['tr_s']),median_tSNR=float(np.median(ratio[keep])))
        w.mask=mask
        for label,x,units in [('BOLDcoverage',mask,'binary'),('MeanBOLD',mu,'scaled signal'),('StdBOLD',sd,'scaled signal'),('tSNR',ratio,'ratio')]:
            p=nii(w.tmp,label)
            nb.save(nb.Nifti1Image(x.astype(np.float32),w.grid.affine),p)
            w.image(label,p,kind='mask' if label=='BOLDcoverage' else 'continuous',unit=units,source_tag='func/clean_mni.nii.gz')
    else:
        mod='mni_asl' if stage=='asl_reg' else 'mni_diffusion' if stage in ('tbss','autoptx') else 'mni_fs'
        info=importlib.import_module(mod).generate(out,tools,stage,w) or {}
    return info

def produce(stage,out,tools):
    root=out/'mni';final=root/FOLDERS.get(stage,stage)
    done=out/'logs'/(stage+'.done.json')
    if not done.exists():return 'pending'
    stamp=sha(done)
    if stage=='mra':
        from finish_mni import validate_mra_native
        validate_mra_native(out,json.loads(done.read_text()))
    if final.is_dir():
        old=json.loads((final/'manifest.json').read_text())
        if old['receipt']!=stamp:raise ValueError('Stage receipt changed: '+stage)
        for entry in old['files']:
            p=root/entry['relative_path']
            if not p.is_file() or not p.stat().st_size:raise FileNotFoundError(p)
        return 'complete'
    with tempfile.TemporaryDirectory(prefix='.'+stage+'-',dir=root) as t:
        tmp=Path(t);folder=tmp/'images';folder.mkdir()
        writer=Writer(out,stage,folder,tmp)
        info=generate(out,tools,stage,writer)
        if not writer.rows:raise ValueError('No mapped images '+stage)
        dump(folder/'manifest.json',dict(stage=stage,receipt=stamp,reference=writer.ref.name,
             source_script=sha(Path(__file__)),qc=info,files=writer.rows))
        if sha(done)!=stamp:raise ValueError('Input changed during export')
        folder.rename(final)
    return 'complete'
def index(root):
    rows=[]
    for p in sorted(root.glob('*/manifest.json')):
        rows+=json.loads(p.read_text())['files']
    if rows:
        temp=root/'voxelwise.tsv.tmp'
        with temp.open('w',encoding='utf-8',newline='') as f:
            w=csv.DictWriter(f,fieldnames=rows[0].keys(),delimiter='\t',lineterminator='\n')
            w.writeheader();w.writerows(rows)
        temp.replace(root/'voxelwise.tsv')
    return len(rows)
def main():
    os.umask(0o077)
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',required=True,type=Path)
    p.add_argument('--tools',required=True,type=Path)
    p.add_argument('--stages',default=','.join(POLICY))
    p.add_argument('--jobs',type=int,default=3)
    a=p.parse_args();out=a.out.resolve()
    if not (out/'logs').is_dir():p.error('Expected a derivative session')
    stages=a.stages.split(',')
    if not set(stages)<=POLICY.keys() or not 1<=a.jobs<=8:p.error('Invalid stages or jobs')
    if not os.getenv('FSLDIR'): raise SystemExit('Set FSLDIR to your FSL installation')
    root=out/'mni';root.mkdir(exist_ok=True)
    lock=root/'.publishing';lock.mkdir()
    state={};failure=False
    try:
        with ThreadPoolExecutor(max_workers=a.jobs) as pool:
            pending={pool.submit(produce,k,out,a.tools.resolve()):k for k in dict.fromkeys(stages)}
            for task in as_completed(pending):
                stage=pending[task]
                try:state[stage]=task.result()
                except Exception as ex:
                    import traceback
                    traceback.print_exc()
                    state[stage]='failed: '+str(ex);failure=True
                print(stage,state[stage],index(root),flush=True)
        dump(root/'status.json',dict(as_of=datetime.now().astimezone().isoformat(timespec='seconds'),stages=state,files=index(root)))
    finally:lock.rmdir()
    if failure:raise SystemExit(1)
if __name__=='__main__':main()
