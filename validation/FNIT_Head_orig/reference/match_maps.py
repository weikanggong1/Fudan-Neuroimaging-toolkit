"""Additional reference-software maps on the HEAD comparison grids.

This executable belongs to the isolated original-software benchmark. It
reads a completed original visit and never reads a comparison visit.
"""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import time

import nibabel as nb
import numpy as np
from scipy import ndimage, special


def digest(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for part in iter(lambda:f.read(1048576),b''):h.update(part)
    return h.hexdigest()


def read(p):
    return json.loads(p.read_text())


def save(p,x):
    p.parent.mkdir(exist_ok=True,parents=True)
    p.write_text(json.dumps(x,indent=2,allow_nan=False)+'\n')


def check(test,reason):
    if not test:raise ValueError(reason)


def data(p):
    z=nb.load(p).get_fdata(dtype=np.float32,caching='unchanged')
    check(np.isfinite(z).all(),str(p))
    return z


class Supplement:
    def __init__(self,source,out,tools,task,rmse=None,blood_t1=None,label_duration=None,jobs=1):
        self.v=source
        self.out=out
        self.tools=tools
        self.steps=set(read(source/'mni/finalized.json')['stages'])
        self.root=out/task
        self.pre=source.parent.name+'_'+source.name
        self.fsl=Path(os.environ['FSLDIR'])
        self.ref={i:self.fsl/f'data/standard/MNI152_T1_{i}mm.nii.gz' for i in (1,2)}
        self.t1=source/'mni/transforms/anat/T1_to_MNI_warp.nii.gz'
        self.fa=source/'mni/transforms/tbss/FA_to_MNI_warp.nii.gz'
        self.rmse,self.blood_t1,self.duration=rmse,blood_t1,label_duration
        check(1<=jobs<=12,'Functional workers must be in [1,12]')
        self.jobs=jobs
        self.rows=[]
        self.start=time.monotonic()
        check(source!=out and source not in out.parents and source.parts[-2:]==out.parts[-2:],'Visit binding')
        self.root.mkdir(parents=True,exist_ok=False)

    def execute(self,task):
        with tempfile.TemporaryDirectory(dir=self.root) as d:
            self.tmp=Path(d)
            getattr(self,task)()
        record=dict(task=task,source=self.pre,
                    receipt=digest(self.v/'mni/finalized.json'),rows=self.rows,
                    files={str(p.relative_to(self.root)):digest(p) for p in self.root.rglob('*') if p.is_file()},
                    seconds=time.monotonic()-self.start)
        save(self.root/'complete.json',record)
        print('verified',task,len(self.rows),record['seconds'],flush=True)

    def run(self,tool,*args):
        subprocess.run([str(self.fsl/'bin'/tool),*map(str,args)],check=True,
                       env=dict(os.environ,FSLOUTPUTTYPE='NIFTI_GZ',OMP_NUM_THREADS='1'))

    def warp(self,p,mm=1,method='trilinear',premat=None,field=None,ref=None):
        name=self.tmp/'resample.nii.gz'
        args=['-i',p,'-r',ref or self.ref[mm],'-o',name,'--interp='+method,'--datatype=float']
        if field is not False:args+=['-w',field or self.t1,'--rel']
        if premat:args+=['--premat='+str(premat)]
        self.run('applywarp',*args)
        im=nb.load(name)
        reference=nb.load(ref or self.ref[mm])
        check(im.shape[:3]==reference.shape and np.allclose(im.affine,reference.affine,atol=.001),'Warp output grid')
        return data(name)

    def native(self,rel,x,ref):
        p=self.root/rel
        p.parent.mkdir(parents=True,exist_ok=True)
        y=nb.Nifti1Image(np.asarray(x,np.uint8 if x.dtype==bool else np.float32),nb.load(ref).affine)
        y.header.set_xyzt_units('mm')
        nb.save(y,p)
        return p

    def emit(self,group,key,x,src,method='trilinear',suffix=None):
        mm=2 if group in ('dwi','func') else 1
        ref=nb.load(self.ref[mm])
        check(x.shape[:3]==ref.shape and np.isfinite(x).all(),'Grid or finite check: '+key)
        filename=(f'mni/func/dualreg/{key}.nii.gz' if '_dr_stage2_' in key else
                  f'mni/{group}/{self.pre}_space-MNI152_res-{mm}_{suffix or key}.nii.gz')
        p=self.root/filename
        p.parent.mkdir(parents=True,exist_ok=True)
        check(not p.exists(),key)
        if filename.endswith('_mask.nii.gz'):
            check(np.isin(x,[0,1]).all(),'Non-binary '+key)
            x=x.astype(np.uint8)
        elif filename.endswith('_dseg.nii.gz'):
            check((x==np.rint(x)).all(),'Non-integer '+key)
            x=x.astype(np.int16)
        im=nb.Nifti1Image(x,ref.affine)
        im.set_sform(ref.affine,4);im.set_qform(ref.affine,4)
        if key=='task-rest_desc-preAROMA_bold':
            im.header.set_zooms([mm,mm,mm,nb.load(self.v/src).header.get_zooms()[3]])
            im.header.set_xyzt_units('mm','sec')
        else:im.header.set_xyzt_units('mm')
        nb.save(im,p)
        h=digest(p)
        row=dict(group=group,label=key,resolution_mm=mm,shape='x'.join(map(str,x.shape)),
                 voxel_count_nonzero=int(np.count_nonzero(x)),interpolation=method,source=src,
                 file=filename,sha256=h)
        save(p.with_name(p.name[:-7]+'.json'),dict(row=row,sha256=h,affine=ref.affine.tolist(),description=method))
        self.rows.append(row)
        print(key,row['shape'],row['voxel_count_nonzero'],flush=True)

    def anatomy(self):
        v=self.v
        if 'anat' not in self.steps:return
        jac='mni/work/anat/T1_to_MNI_jac.nii.gz'
        if (v/jac).exists():
            im=nb.load(v/jac)
            check(np.allclose(im.affine,nb.load(self.ref[1]).affine,atol=.001),'T1 Jacobian grid')
            self.emit('anat','desc-Jacobian_map',data(v/jac),jac,'Direct 1 mm Jacobian')
        atlas=self.tools/'templates/GMatlas/GMatlas.nii.gz'
        if atlas.exists():
            y=self.warp(atlas,method='nn',field=v/'mni/transforms/anat/MNI_to_T1_warp.nii.gz',ref=v/'anat/T1.nii.gz')
            check(np.all(np.isin(y,np.arange(140))) and y.any(),'Atlas labels')
            native=self.native('anat/GMatlas_to_T1.nii.gz',y,v/'anat/T1.nii.gz')
            self.emit('anat','desc-OxfordGM_dseg',self.warp(native,method='nn'),'anat/GMatlas_to_T1.nii.gz','nearest')
        for g,k,s in [('anat','WM','anat/wmseg'),('wmh','T1biancamask','bianca/T1_unbiased_bianca_mask'),
                      ('wmh','T1ventmask','bianca/T1_unbiased_ventmask'),
                      ('wmh','WMHdeep','bianca/pwmh_dwmh_output/deepwm_map_10mm'),
                      ('wmh','WMHperiventricular','bianca/pwmh_dwmh_output/perivent_map_10mm')]:
            if g=='wmh' and 'bianca' not in self.steps:continue
            src=s+'.nii.gz'
            self.emit(g,'desc-'+k+'_mask',self.warp(v/src,method='nn')>.5,src,'nearest')
        if 'gre_reg' in self.steps:
            support=data(next((v/'mni/gre').glob('*desc-T2starFit_mask.nii.gz')))>0
            for name,label in [('S0','S0map'),('fit_rmse','desc-fitRMSE_statmap')]:
                src=f'gre/{name}.nii.gz'
                y=self.warp(v/src,premat=v/'gre_reg/gre_to_t1.mat')
                self.emit('gre',label,np.where(support,y,0),src)

    def diffusion(self):
        if 'tbss' not in self.steps:return
        jac=self.tmp/'jac.nii.gz'
        self.run('fnirtfileutils','--in='+str(self.fa),'--ref='+str(self.fsl/'data/standard/FMRIB58_FA_1mm.nii.gz'),
                 '--withaff','--out='+str(self.tmp/'pull.nii.gz'),'--jac='+str(jac))
        self.emit('dwi','desc-FAJacobian_map',data(jac)[::2,::2,::2],'FA_to_MNI_warp','Coincident centres of 1 mm grid')
        support=data(next((self.v/'mni/dwi').glob('*desc-dwiMask_mask.nii.gz')))>0
        for src,name in [('dwi/dti_S0.nii.gz','model-dti_S0map'),('noddi/RMSE.nii.gz','model-NODDI_RMSEmap')]:
            path=self.v/src
            if 'NODDI' in name:
                if 'noddi' not in self.steps:continue
                if self.rmse:
                    for ch in ['ICVF','ISOVF','OD']:
                        a,b=[data(folder/(ch+'.nii.gz')) for folder in (self.v/'noddi',self.rmse)]
                        err=float(np.max(abs(a-b)))
                        print('AMICO comparison',ch,err,flush=True)
                        check(err<1.e-4,'AMICO refit differs')
                    path=self.rmse/'RMSE.nii.gz'
                check(np.isfinite(data(path)).all() and data(path).min()>=0,'Invalid model residual')
                if not (self.v/src).is_file():
                    self.native('dwi/native/NODDI_RMSE.nii.gz',data(path),path)
            self.emit('dwi',name,np.where(support,self.warp(path,2,field=self.fa),0),src)

    def series(self,source,mat):
        """Resample contiguous, disjoint temporal blocks with one fixed transform."""
        from concurrent.futures import ThreadPoolExecutor
        image=nb.load(source)
        check(len(image.shape)==4,'Expected a four-dimensional BOLD series')
        nt=image.shape[-1]
        if self.jobs==1:
            return self.warp(source,2,'spline',mat)
        signal=image.get_fdata(dtype=np.float32)
        result=np.empty((*nb.load(self.ref[2]).shape,nt),np.float32)
        def chunk(frames):
            lo,stop=int(frames[0]),int(frames[-1])+1
            src=self.tmp/f'in_{lo}.nii'
            dst=self.tmp/f'out_{lo}.nii.gz'
            im=nb.Nifti1Image(signal[...,lo:stop],image.affine,image.header.copy())
            im.set_data_dtype(np.float32)
            nb.save(im,src)
            self.run('applywarp','-i',src,'-r',self.ref[2],'-o',dst,'--interp=spline',
                     '--datatype=float','-w',self.t1,'--rel','--premat='+str(mat))
            y=nb.load(dst)
            check(np.allclose(y.affine,nb.load(self.ref[2]).affine,atol=.001),'Temporal block grid')
            part=data(dst)
            if part.ndim==3:part=part[...,None]
            check(part.shape==result[...,lo:stop].shape,'Temporal block length')
            result[...,lo:stop]=part
            print('Verified frames',lo,stop,flush=True)
        with ThreadPoolExecutor(max_workers=self.jobs) as pool:
            list(pool.map(chunk,np.array_split(np.arange(nt),min(self.jobs,nt))))
        return result

    def functional(self):
        if 'bold' not in self.steps:return
        ref=self.fsl/'data/standard/MNI152_T1_2mm_brain.nii.gz'
        mask=data(ref)>0
        folder=read(self.v/'func/qc.json')['work_dir']
        check(Path(folder).name==folder,'Unsafe functional run name')
        for src,key in [('func/sbref_unwarped.nii.gz','task-rest_sbref'),
                        ('func/'+folder+'/scaled.nii.gz','task-rest_desc-preAROMA_bold')]:
            mat=self.v/'func/func2t1.mat'
            a=(self.series(self.v/src,mat) if key.endswith('_bold') else self.warp(self.v/src,2,'spline',mat))
            a[~mask]=0
            self.emit('func',key,a,src,'spline')

    def signal_regions(self, conditional=False):
        """Publish the registered descriptive table, adding reliable conditional fits if requested."""
        from asl_idp import signal_regions
        source=self.v/'asl_reg/asl_signal_regions.csv'
        folder=self.root/'perf'
        if not source.is_file() or conditional:
            signal_regions(self.v,self.tools,folder,conditional=conditional)
            return
        report=read(source.with_suffix('.json'))
        check(report['table_sha256']==digest(source) and
              report['registration_sha256']==digest(self.v/'asl_reg/qc.json'),'ASL signal table changed')
        folder.mkdir(parents=True,exist_ok=True)
        for item in (source,source.with_suffix('.json')):
            shutil.copyfile(item,folder/item.name)

    def perfusion(self):
        if 'asl_reg' not in self.steps:return
        a=self.v/'asl'
        mat=self.v/'asl_reg/asl_to_t1.mat'
        ref=a/'reference.nii.gz'
        support=data(self.v/'asl_reg/valid_brain.nii.gz')>.5
        cond={}
        differences=a/'differences.nii.gz'
        info=dict(calibrated=False,signal='vendor',mask_voxels=int(support.sum()))
        if differences.is_file():
            delta=data(differences)
            dm=delta.mean(-1)
            self.native('perf/deltam.nii.gz',dm,ref)
            self.emit('perf','meanDeltaM',self.warp(self.root/'perf/deltam.nii.gz',premat=mat),
                      'perf/deltam.nii.gz',suffix='desc-meanDeltaM_map')
            if not self.blood_t1 or not self.duration:
                save(self.root/'perf/fit_qc.json',dict(calibrated=False,signal='difference',
                     reason='No conditional model parameters specified'))
                self.signal_regions()
                return
            verified=read(a/'qc.json').get('model',{}).get('LabelingDuration')
            check(verified is None or np.isclose(verified,self.duration),'Conditional duration conflicts with acquisition')
            import torch
            from fnit.head_fnit.engine.src.asl_model import _design,_fit_block
            torch.set_num_threads(2)
            with (a/'pairs.tsv').open() as f:
                times=[float(row['PLD_s']) for row in csv.DictReader(f,delimiter='\t')]
            td=torch.as_tensor(times,dtype=torch.float64)
            delays,grp,counts=torch.unique(td,sorted=True,return_inverse=True,return_counts=True)
            check(len(times)==delta.shape[3] and len(delays)>=3 and counts.min()>=2 and
                  min(times)>=0 and self.duration>0 and self.blood_t1>0,'Conditional ASL parameters')
            group=(grp[:,None]==torch.arange(len(delays))).double()
            template=_design(delays,self.duration,self.blood_t1,.01,False)
            estimates={}
            for block in torch.as_tensor(delta[support],dtype=torch.float64).split(1024):
                got=_fit_block(block,group,counts.double(),*template,float(delays[0]),float(delays[-2])+self.duration)
                for name,z in got.items():estimates.setdefault(name,[]).append(z)
            def expand(name):
                x=np.zeros(support.shape,np.float32)
                x[support]=torch.cat(estimates[name]).numpy()
                return x
            valid=(expand('valid')>.5)&support
            check(valid.any(),'Empty conditional model')
            for name,key,label in [('relative','flow_signal','relative'),('relative_var','flow_signal_sd','relativeVariance'),
                                   ('ATT','att_s','ATT'),('ATT_var','att_sd_s','ATTVariance'),
                                   ('fit_R2','r2','R2'),('reliable','reliable','Reliable')]:
                x=expand(key)
                if name.endswith('_var'):x=x*x
                x[~valid]=0
                check(np.isfinite(x).all(),'Nonfinite ASL fit')
                cond[name]=('conditional'+label,self.native('perf/'+name+'.nii.gz',x,ref))
            info.update(signal='relative',conditional=True,blood_t1_s=self.blood_t1,
                        duration_s=self.duration,labeling='CONTINUOUS_CONDITIONAL',
                        provenance='Original differences. Conditional FNIT profile model. No absolute CBF or IDP.',
                        median_ATT_s=float(np.median(expand('att_s')[valid])))
        else:
            valid=support&np.isfinite(data(a/'deltam.nii.gz'))
            if (a/'vendor_cbf.nii.gz').is_file():valid&=np.isfinite(data(a/'vendor_cbf.nii.gz'))
            info['reason']='No raw paired time series. No ATT or absolute calibration.'
        info.update(valid_voxels=int(valid.sum()))
        save(self.root/'perf/fit_qc.json',info)
        self.signal_regions(conditional=bool(cond))
        vp=self.native('perf/valid_mask.nii.gz',valid,ref)
        for standard in (True,False):
            target=self.ref[1] if standard else self.v/'anat/T1.nii.gz'
            def map_scan(path,mode='trilinear'):
                return self.warp(path,method=mode,premat=mat,ref=target,field=self.t1 if standard else False)
            wt=map_scan(vp)
            ok=(map_scan(vp,'nn')>.5)&(wt>.2)
            if not standard:ok&=data(self.v/'anat/T1_mask.nii.gz')>.5
            if standard:
                self.emit('perf','valid',ok,'perf/valid_mask.nii.gz','nearest','desc-valid_mask')
            else:
                self.native('perf/valid_mask_to_T1.nii.gz',ok,target)
                if differences.exists():self.native('perf/deltam_to_T1.nii.gz',map_scan(self.root/'perf/deltam.nii.gz'),target)
            for name,(label,path) in cond.items():
                binary=name=='reliable'
                dst=(map_scan(path,'nn')>.5)&ok if binary else np.where(ok,map_scan(path)/np.maximum(wt,.20),0.)
                if standard:
                    self.emit('perf',label,dst,'perf/'+path.name,'nearest' if binary else 'masked trilinear',
                              'desc-'+label+('_mask' if binary else '_map'))
                else:self.native('perf/'+name+'_to_T1.nii.gz',dst,target)

    def dual(self):
        if 'bold' not in self.steps:return
        from scipy.linalg import solve
        src='mni/work/func/clean_mni.nii.gz'
        bold=self.v/src
        if not bold.exists():
            bold=next((self.v/'mni/func').glob('*desc-AROMA_bold.nii.gz'))
            src=str(bold.relative_to(self.v))
        z=data(bold)
        mask=data(self.fsl/'data/standard/MNI152_T1_2mm_brain_mask.nii.gz')>0
        y=z[mask].astype(float)
        y-=y.mean(0)
        z-=z.mean(3,keepdims=True)
        for ax in range(3):
            ndimage.gaussian_filter1d(z,.9,axis=ax,output=z,mode='constant',truncate=3.33)
        s=z[mask]
        del z
        nt=y.shape[1]
        for k in [25,100]:
            design=self.tools/f'templates/group/melodic_IC_{k}.nii.gz'
            check(np.allclose(nb.load(design).affine,nb.load(bold).affine,atol=.001),'Group ICA geometry')
            d=data(design)[mask].astype(float)
            d-=d.mean(0)
            tc=solve(d.T@d,d.T@y,assume_a='pos').T
            del d
            p=self.root/'mni/func/dualreg'/f'volume_d{k}_dr_stage1.tsv'
            p.parent.mkdir(parents=True,exist_ok=True)
            np.savetxt(p,tc,fmt='%.12g',delimiter='\t',header='\t'.join('IC'+str(j+1) for j in range(k)),comments='')
            x=tc-tc.mean(0);x/=x.std(0,ddof=1)
            df=nt-k-1
            check(df>0 and np.linalg.matrix_rank(x)==k,'Dual regression rank')
            inv=np.linalg.pinv(x)
            norms=np.linalg.norm(inv,axis=1)[:,None]
            beta=np.empty((len(y),k),np.float32)
            stat=np.empty_like(beta)
            for i in range(0,len(y),8192):
                sl=slice(i,i+8192)
                a=s[sl].T.astype(float);a-=a.mean(0)
                b=inv@a
                div=norms*np.sqrt(((a-x@b)**2).sum(0)/df)
                t=np.divide(b,div,where=div>0,out=np.zeros_like(b))
                beta[sl]=b.T
                stat[sl]=(-np.sign(t)*special.ndtri(special.stdtr(df,-abs(t)).clip(1.e-300,.5))).T
            for part,val in [('beta',beta),('z',stat)]:
                output=np.zeros((*mask.shape,k),np.float32);output[mask]=val
                self.emit('func',f'volume_d{k}_dr_stage2_{part}',output,src,'dual regression on MNI grid')
                del output


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ('source','out','tools'):parser.add_argument('--'+key,type=Path,required=True)
    parser.add_argument('--task',choices=['anatomy','diffusion','functional','dual','perfusion'],required=True)
    parser.add_argument('--jobs',type=int,default=1,help='Parallel time blocks for functional warping (1 to 12)')
    parser.add_argument('--rmse',type=Path,help='Independent matching AMICO refit, if required')
    parser.add_argument('--blood-t1',type=float,help='Explicit conditional sensitivity parameter in seconds')
    parser.add_argument('--label-duration',type=float,help='Verified labeling duration in seconds')
    args=parser.parse_args()
    Supplement(**vars(args)).execute(args.task)


if __name__=='__main__':
    os.umask(0o077)
    main()
