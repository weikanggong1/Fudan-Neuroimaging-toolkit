"""Offline rigid alignment test on real independent standard subjects."""
from pathlib import Path
import torch, nibabel as nb, numpy as np
import argparse,time,os,subprocess,json
from concurrent.futures import ThreadPoolExecutor
from fnit.flirt.core import TorchFLIRT
def axes(x):
    m=np.diag([*x.header.get_zooms()[:3],1.])
    if np.linalg.det(x.affine[:3,:3])>0:
        m[0,3]=m[0,0]*(x.shape[0]-1)
        m[0,0]*=-1
    return m
def paths(i):
    src=args.results/i/'reference/mean_func.nii.gz'
    ref=args.standard/i/'ses-test/anat'/(i+'_ses-test_T1w.nii.gz')
    out=args.results/i/'rigid'
    out.mkdir(exist_ok=True,parents=True)
    assert src.is_file() and ref.is_file()
    return src,ref,out
def truth(i):
    src,ref,out=paths(i)
    t=time.perf_counter()
    cmd=[str(args.fsl/'bin/flirt'),'-in',str(src),'-ref',str(ref),'-dof','6','-omat',str(out/'fsl.mat'),'-out',str(out/'fsl.nii.gz'),'-interp','trilinear']
    subprocess.run(cmd,check=True,env=dict(os.environ,FSLOUTPUTTYPE='NIFTI_GZ',FSLDIR=str(args.fsl)))
    (out/'fsl.seconds').write_text(str(time.perf_counter()-t))
    print('reference',i,(out/'fsl.seconds').read_text())
def gpu(i):
    src,ref,out=paths(i)
    torch.cuda.reset_peak_memory_stats()
    t=time.perf_counter()
    engine=TorchFLIRT(device='cuda:0',execution='cuda_fast',memory_budget_gb=8,dof=6,cost='corratio',angular_search=True)
    product=engine(src,ref)
    product.save(output=out/'fnit.nii.gz',omat=out/'fnit.mat')
    torch.cuda.synchronize()
    sec=time.perf_counter()-t
    (out/'fnit.seconds').write_text(str(sec))
    print('native',i,sec,torch.cuda.max_memory_allocated()/1.e9)
def compare(i):
    src,ref,out=paths(i)
    fsl,fnit=[np.loadtxt(out/(label+'.mat')) for label in ('fsl','fnit')]
    delta=fnit@np.linalg.inv(fsl)-np.eye(4)
    fixed=nb.load(ref)
    centre=axes(fixed)@np.r_[(np.array(fixed.shape)-1)*.5,1.]
    rms=float(np.sqrt(((delta@centre)**2).sum()+80**2/5*(delta[:3,:3]**2).sum()))
    a,b=[np.asarray(nb.load(out/(label+'.nii.gz')).dataobj,dtype=np.float32) for label in ('fsl','fnit')]
    use=a>0
    r=float(np.corrcoef(a[use],b[use])[0,1])
    stats=dict(r=r,rms_mm=rms,det=float(np.linalg.det(fnit[:3,:3])),
               fsl_s=float((out/'fsl.seconds').read_text()),native_s=float((out/'fnit.seconds').read_text()))
    (out/'compare.json').write_text(json.dumps(stats,indent=2,allow_nan=False))
    print(i,r,rms)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('standard','results','fsl'):p.add_argument('--'+k,type=Path,required=k!='fsl')
    p.add_argument('--stage',choices=['gpu','reference','compare'],required=True)
    args=p.parse_args()
    ids=[f'sub-{i:02d}' for i in range(1,11)]
    if args.stage=='reference':
        with ThreadPoolExecutor(max_workers=2) as pool:list(pool.map(truth,ids))
    else:
        torch.set_num_threads(1)
        torch.backends.cuda.matmul.allow_tf32=True
        torch.backends.cudnn.allow_tf32=True
        if args.stage=='gpu':torch.cuda.set_per_process_memory_fraction(min(.95,9e9/torch.cuda.get_device_properties(0).total_memory))
        for i in ids:(gpu if args.stage=='gpu' else compare)(i)

