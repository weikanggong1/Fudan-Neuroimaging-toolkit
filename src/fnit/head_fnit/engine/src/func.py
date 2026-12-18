"""HEAD resting fMRI using FNIT CUDA. No calls to external neuroimaging programs."""
import measurement_schema as ms
import argparse
import json
from pathlib import Path
import time
import numpy as np
import nibabel as nb
import torch

D = torch.device("cuda:0")

def check(ok,msg):
    if not ok: raise ValueError(msg)

def one(root, pattern):
    matches = sorted(root.glob(pattern))
    check(len(matches)==1, f'Expected one {pattern} in {root}, got {len(matches)}')
    return matches[0]

def put(dst,val):
    tmp=dst.with_suffix('.partial')
    tmp.write_text(json.dumps(val,ensure_ascii=False,allow_nan=False,indent=2)+'\n')
    tmp.replace(dst)

def imginfo(path):
    return json.loads(Path(str(path)[:-7]+'.json').read_text())

def reads(path):
    return torch.as_tensor(nb.load(path).get_fdata(dtype=np.float32),device=D)

def grid(a,b):
    return a.shape[:3]==b.shape[:3] and np.allclose(a.affine,b.affine,rtol=0,atol=1e-4)

def motion(args,fb,fs,nbold,sb,tr):
    from fnit.mcflirt import TorchMCFLIRT
    out=args.out
    n=nbold.shape[3]
    fit=TorchMCFLIRT(device=D).run(input_bold=str(fb),reference=str(fs),resample=False)
    mats=torch.as_tensor(fit.matrices,dtype=torch.float64,device=D)
    par=torch.as_tensor(fit.parameters,dtype=torch.float64,device=D)
    check(mats.shape==(n,4,4) and par.shape==(n,6) and torch.isfinite(par).all() and torch.isfinite(mats).all(),'Motion dimensions or values')
    check((torch.linalg.det(mats[:,:3,:3])-1).abs().max()<1.e-4,'Non-rigid transform')
    np.save(out/'motion_mats.npy',fit.matrices)
    np.savetxt(out/'motion.par',fit.parameters,fmt='%.12g')
    center=torch.tensor([(i-1)*v/2 for i,v in zip(sb.shape,sb.header.get_zooms()[:3])],dtype=torch.float64,device=D)
    ident=torch.eye(4,dtype=torch.float64,device=D)
    inverse=torch.linalg.inv(mats)
    def rms(rel):
        r=rel[:,:3,:3]-ident[:3,:3]
        b=rel[:,:3,3]+r@center
        return torch.sqrt(b.square().sum(-1)+(80**2/5)*r.square().sum((1,2)))
    absolute=rms(inverse)
    relative=rms(mats[:-1]@inverse[1:])
    delta=torch.diff(par,dim=0).abs()
    fd=delta[:,:3].sum(1)*50+delta[:,3:].sum(1)
    for k,t in [('abs',absolute),('rel',relative),('FD',fd)]:
        np.savetxt(out/('motion_'+k+'.txt'),t.cpu().numpy(),fmt='%.10g')
    def stats(t):
        return [t.mean().item(),torch.quantile(t,.5).item(),torch.quantile(t,.9).item()]
    ids={str(ms.number(76)+i):v for i,v in enumerate(stats(absolute)+stats(relative))}
    ids[ms.key(858)]=relative.mean().item()
    meta=dict(bold=fb.name,sbref=fs.name,frames=n,tr_s=tr,rms_abs_mean_mm=absolute.mean().item(),
              rms_rel_mean_mm=relative.mean().item(),fd_50_mean_mm=fd.mean().item(),fd_50_max_mm=fd.max().item(),
              fd_50_gt_0p2=int((fd>.2).sum().item()),pairs=n-1,matrices='BOLD to SBRef, FSL scaled mm',
              parameter_order='rotX rotY rotZ rad, transX transY transZ mm',mcflirt='fnit.mcflirt.TorchMCFLIRT(cuda:0)')
    put(out/'motion.json',meta)
    return ids,meta

def run(session,out,stage,anat=None,assets=None):
    """Execute one CUDA stage. Return all available scalar fields and this stage's QC."""
    check(stage in ('motion','volume','surface'),'Unsupported BOLD stage')
    args=argparse.Namespace(session=Path(session),out=Path(out),stage=stage,
                            anat=Path(anat) if anat else None,assets=Path(assets) if assets else None)
    args.session=args.session.resolve()
    args.out=args.out.resolve()
    check(args.session!=args.out and args.session not in args.out.parents,'Use a derivatives directory')
    args.out.mkdir(parents=True,exist_ok=True)
    check(torch.cuda.is_available(),'CUDA required for FNIT')
    torch.cuda.set_device(D)
    torch.cuda.set_per_process_memory_fraction(min(1.,17_000_000_000/torch.cuda.get_device_properties(D).total_memory),D)
    torch.backends.cuda.matmul.allow_tf32=True
    torch.backends.cudnn.allow_tf32=True
    torch.cuda.reset_peak_memory_stats(D)
    start=time.perf_counter()
    fb=one(args.session/'func','*_task-rest_bold.nii.gz')
    refs=list((args.session/'func').glob('*_task-rest_sbref.nii.gz'))
    if len(refs)>1:raise ValueError('Multiple references')
    if refs:
        fs=refs[0]
    else:
        fs=args.out/'sbref_from_bold.nii.gz'
        if args.stage=='motion':
            raw=nb.load(fb)
            if raw.ndim!=4 or raw.shape[3]<20:raise ValueError('Need a full resting-state acquisition')
            from fnit.feat.motion_reference import motion_reference
            ref,meta,trace=motion_reference(raw,device=D)
            nb.save(ref,fs)
            np.savetxt(args.out/'reference_motion.par',trace,fmt='%.12g')
            put(args.out/'reference_source.json',dict(meta,source=fb.name))

    j=imginfo(fb)
    nbold,sb=nb.load(fb),nb.load(fs)
    tr=float(j['RepetitionTime'])
    check(nbold.ndim==4 and nbold.shape[3]>=4 and sb.ndim==3 and grid(nbold,sb),'BOLD/SBRef grid')
    check(j['TaskName'].lower().startswith('rest') and np.isclose(nbold.header.get_zooms()[3],tr,atol=1.e-5),'Task/TR')
    if args.stage=='motion':
        ids,meta=motion(args,fb,fs,nbold,sb,tr)
    else:
        check(args.anat and args.assets,'Specify --anat and --assets')
        args.assets=args.assets.resolve(); args.anat=args.anat.resolve()
        m=json.loads((args.out/'motion.json').read_text())
        check(m['bold']==fb.name and m['sbref']==fs.name and m['frames']==nbold.shape[3] and m['tr_s']==tr,'Changed BIDS input')
        ids=json.loads((args.out/'idps.json').read_text())
        if args.stage=='volume':
            from func_volume import volume
            new,meta=volume(args,fb,fs,nbold,sb,tr)
        else:
            from func_surface import surface
            new,meta=surface(args,fb,fs,nbold,sb,tr)
        ids.update(new)
    torch.cuda.synchronize(D)
    meta.update(stage=args.stage,seconds=time.perf_counter()-start,device=torch.cuda.get_device_name(D),
                cuda_peak_allocated=torch.cuda.max_memory_allocated(D),cuda_peak_reserved=torch.cuda.max_memory_reserved(D))
    put(args.out/(args.stage+'_qc.json'),meta)
    put(args.out/'idps.json',ids)
    print(json.dumps(meta,ensure_ascii=False,allow_nan=False),flush=True)
    return ids,meta

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('session','out','anat','assets'):
        p.add_argument('--'+key,type=Path,required=key in ('session','out'))
    p.add_argument('--stage',choices=('motion','volume','surface'),required=True)
    run(**vars(p.parse_args()))

if __name__=='__main__':
    main()
