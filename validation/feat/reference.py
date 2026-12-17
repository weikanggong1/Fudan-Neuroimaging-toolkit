"""Offline standard validation. Requires separately installed FSL and reference code."""
import time, os, subprocess, json, sys
from pathlib import Path
import numpy as np
import nibabel as nb
def feat_scaling(target,fsldir,work):
    def cli(name,*args):
        return subprocess.check_output([str(fsldir/'bin'/name),*map(str,args)],cwd=work,text=True).strip()
    src=target/'realigned.nii.gz'
    cli('fslmaths',src,'-Tmean','mean_func','-odt','float')
    cli('bet2','mean_func','bet','-f',.3,'-n','-m')
    cli('fslmaths',src,'-mas','bet_mask','masked','-odt','float')
    low,high=map(float,cli('fslstats','masked','-p',2,'-p',98).split())
    cli('fslmaths','masked','-thr',low+.1*(high-low),'-Tmin','-bin','strict','-odt','char')
    count=int(cli('fslstats','strict','-V').split()[0])
    median=float(cli('fslstats',src,'-k','strict','-p',50))
    return dict(p02=low,p98=high,median=median,multiplier=10000./median,strict_mask_voxels=count)
from concurrent.futures import ThreadPoolExecutor

root=Path(sys.argv[1]).resolve()
fsldir=Path(os.environ["FSLDIR"])
def subject(src):
    sub=src.name.split("_")[0]
    target=root/sub/"reference"
    target.mkdir(parents=True,exist_ok=True)
    if (target/"metrics.json").exists():return
    realigned=target/"realigned.nii.gz"
    if not realigned.exists():realigned.symlink_to(src)
    def call(name,*args):
        with (target/"fsl.log").open("a") as f:
            subprocess.run([str(fsldir/"bin"/name),*map(str,args)],cwd=target,check=True,stdout=f,stderr=subprocess.STDOUT)
    t=time.perf_counter()
    field=feat_scaling(target,fsldir,target)
    field['scale_time']=time.perf_counter()-t
    t=time.perf_counter()
    n=nb.load(src)
    block=np.asarray(n.dataobj[...,10:30],dtype=np.float32)
    median=np.median(block,axis=-1)
    y=block[median>.20*np.percentile(median[median>0],98)]
    normalized=y/np.median(y,axis=0)
    scores=np.median(abs(normalized-np.median(normalized,axis=1,keepdims=True)),axis=0)
    anchor=int(np.argmin(scores))
    call("fslroi",src,"window",10,20)
    call("mcflirt","-in","window","-refvol",anchor,"-out","aligned","-plots","-spline_final")
    call("fslmaths","aligned","-Tmean","reference","-odt","float")
    field.update(anchor=10+anchor,reference_time=time.perf_counter()-t)
    (target/"metrics.json").write_text(json.dumps(field,indent=2,allow_nan=False))
    print(sub,field['strict_mask_voxels'],field['median'],field['reference_time'],flush=True)

inputs=sorted(Path(sys.argv[2]).resolve().glob("sub-*/ses-test/func/*_bold.nii.gz"))
assert len(inputs)==10
with ThreadPoolExecutor(max_workers=2) as pool:
    list(pool.map(subject,inputs))

