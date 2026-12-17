"""Run CUDA only. The reference directory is read after each independently computed estimate."""
from pathlib import Path
import numpy as np
import json, sys, time
import torch
import nibabel as nb
from fnit.feat import feat_scaling, motion_reference

def elapsed():
    torch.cuda.synchronize()
    return time.perf_counter()

def corr(x,y):
    return float(np.corrcoef(x.ravel(),y.ravel())[0,1])

def dice(x,y):
    return float(2*(x&y).sum()/(x.sum()+y.sum()))

def one(path,root,name):
    folder=root/path.name.split('_')[0]
    out=folder/name
    out.mkdir(exist_ok=True,parents=True)
    ref=folder/'reference'
    img=nb.load(path)
    torch.cuda.reset_peak_memory_stats()
    t=elapsed()
    reference,info,params=motion_reference(img)
    nb.save(reference,out/'reference.nii.gz')
    rt=elapsed()-t
    t=elapsed()
    data=torch.as_tensor(np.ascontiguousarray(img.dataobj,dtype=np.float32),device='cuda')
    stats,bet,mask=feat_scaling(data,img.affine)
    for fname,m in [('bet_mask',bet),('strict',mask)]:
        nb.save(nb.Nifti1Image(m.byte().cpu().numpy(),img.affine),out/(fname+'.nii.gz'))
    st=elapsed()-t
    # To isolate the difference between a mean and a median, use
    # the same voxels and time points for both statistics.
    oldscale=float(1e4/data[mask].double().mean())
    result=dict(info=info,scale=stats,scale_time=st,reference_time=rt,peak_gb=torch.cuda.max_memory_allocated()/1e9)
    (out/'metrics.json').write_text(json.dumps(result,indent=2,allow_nan=False))
    if not (ref/'metrics.json').is_file():return result
    truth=json.loads((ref/'metrics.json').read_text())
    read=lambda n:np.asarray(nb.load(ref/(n+'.nii.gz')).dataobj,dtype=np.float32)
    maskref=read('strict')>0
    b=read('bet_mask')>0
    full=read('reference')
    r=full[b]
    base=data[...,data.shape[-1]//2].cpu().numpy()[b]
    x=reference.get_fdata()[b]
    trace=np.loadtxt(ref/'aligned.par')
    result.update(subject=folder.name,anchor_match=info['reference_anchor_1based']==truth['anchor']+1,
        ref_r=corr(x,r),base_r=corr(base,r),raw_rmse=float(np.sqrt(np.mean((base-r)**2))),
        anchor_rmse=float(np.sqrt(np.mean((x-r)**2))),
        motion_mae=float(np.abs((params-trace)*np.array([50]*3+[1]*3)).mean()),
        bet_dice=dice(b,bet.cpu().numpy()),strict_dice=dice(maskref,mask.cpu().numpy()),
        scale_error_pct=100*abs(stats['multiplier']/truth['multiplier']-1),
        mean_error_pct=100*abs(oldscale/truth['multiplier']-1),
        p98_diff=stats['p98']-truth['p98'],median_diff=stats['median']-truth['median'],
        fsl_reference_time=truth['reference_time'],fsl_scale_time=truth['scale_time'])
    (out/'compare.json').write_text(json.dumps(result,indent=2,allow_nan=False))
    print(folder.name,'r',result['ref_r'],'strict',result['strict_dice'],'scale pct',result['scale_error_pct'],'time',rt,st,flush=True)
    return result

if __name__=='__main__':
    torch.backends.cuda.matmul.allow_tf32=True
    torch.backends.cudnn.allow_tf32=True
    torch.cuda.set_per_process_memory_fraction(min(.95,6e9/torch.cuda.get_device_properties(0).total_memory))
    torch.set_num_threads(1)
    paths=sorted(Path(sys.argv[3]).glob("sub-*/ses-test/func/*_bold.nii.gz"))
    assert len(paths)==10
    for p in paths:one(p,Path(sys.argv[1]),sys.argv[2])

