"""Paired raw FA registration, blinded to the reference outputs until scoring."""
from pathlib import Path
from time import perf_counter
import numpy as np,nibabel as nb,torch,json,gc
from fnit.dmri_pipeline.fa_registration import fit
from fnit.applywarp import TorchApplyWarp

import argparse
def read(p):return json.loads(p.read_text())
def write(p,v):p.write_text(json.dumps(v,indent=2)+'\n')
SLOTS=['FA','MD','MO','L1','L2','L3']
def gpu():
    torch.set_num_threads(2)
    torch.cuda.set_per_process_memory_fraction(min(.95,11e9/torch.cuda.get_device_properties(0).total_memory))
    torch.backends.cuda.matmul.allow_tf32=True
    torch.backends.cudnn.allow_tf32=True
def paths(i):
    sid=f'sub-{i:02}'
    s,=list(INPUTS.glob('batch*/'+sid+'/FNIT_dtifit/1'))
    rec=read(s/'record.json')
    if rec['subject']!=sid or rec['function']!='FNIT_dtifit' or rec['stage']!='complete':
        raise ValueError('Unverified tensor fit')
    return sid,{k:s/f'fnit_{k}.nii.gz' for k in SLOTS}
def evaluate(i,algo):
    sid,inputs=paths(i)
    out=ROOT/sid/algo
    gc.collect();torch.cuda.empty_cache()
    begin=perf_counter()
    qc=fit(inputs['FA'],REF,out,profile=algo)
    stage=perf_counter()
    maps=[nb.load(v) for v in inputs.values()]
    imgs=[nb.Nifti1Image(np.asarray(p.dataobj,np.float32),p.affine,p.header) for p in maps]
    assert all(np.allclose(p.affine,imgs[0].affine) for p in imgs)
    engine=TorchApplyWarp(device='cuda:0')
    start=perf_counter()
    plan=engine.prepare(imgs[0],TARGET,warp=out/'dti_FA_to_MNI_warp.nii.gz',warp_convention='relative',interpolation='trilinear')
    mapped=[plan.apply(p,output_dtype='float').image for p in imgs]
    torch.cuda.synchronize()
    resample=perf_counter()-start
    for k,p in zip(inputs,mapped):
        assert p.shape==(91,109,91) and np.isfinite(np.asarray(p.dataobj)).all()
        nb.save(p,out/(k+'_MNI.nii.gz'))
    receipt=dict(subject=sid,profile=algo,fit_s=qc['compute_s'],steps=qc['steps'],fit_io_s=stage-begin,apply_s=resample,total_s=perf_counter()-begin,peak_bytes=int(torch.cuda.max_memory_allocated()))
    write(out/'receipt.json',receipt)
    print(sid,algo,receipt['total_s'],receipt['fit_s'],flush=True)
if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ('inputs','target','grid','out'):
        parser.add_argument('--'+key,type=Path,required=True)
    args=parser.parse_args()
    INPUTS,REF,TARGET,ROOT=args.inputs,args.target,args.grid,args.out
    gpu()
    for i in range(1,11):
        for algo in (['fmrib58','bip'] if i%2 else ['bip','fmrib58']): evaluate(i,algo)

