"""HEAD MEGRE magnitude fit and native FNIT image registration."""
import argparse, json, time, math, re
from pathlib import Path
import numpy as np
import nibabel as nb
import torch
import torch.nn.functional as F

def image(path, reference=None):
    obj=nb.load(path)
    if obj.ndim!=3 or (reference is not None and (obj.shape!=reference.shape or not np.allclose(obj.affine,reference.affine,atol=.001))):
        raise ValueError('Image geometry mismatch '+str(path))
    return obj

def tensor(obj):
    return torch.as_tensor(np.ascontiguousarray(obj.dataobj,dtype=np.float32),device='cuda')
def put(x,ref,path):
    out=nb.Nifti1Image(x.reshape(ref.shape).cpu().numpy(),ref.affine)
    out.set_qform(ref.affine,1)
    out.header.set_xyzt_units('mm','sec')
    nb.save(out,path)
    return out
def dump(path,data):
    temp=path.with_suffix('.tmp')
    temp.write_text(json.dumps(data,allow_nan=False,ensure_ascii=False,indent=2)+'\n')
    temp.replace(path)
def estimate(signal,te):
    # 精确剖面最小二乘，拟合仅对正且有限的回波进行。
    ok=signal.isfinite() & (signal>0)
    y=torch.where(ok,signal,0.).double()
    grid=torch.cat([te.new_zeros(1),torch.logspace(0,3,35,device=te.device,dtype=te.dtype)])
    dt=te-te[0]
    base=torch.exp(-dt[:,None]*grid)
    idx=((y@base).square()/(ok.double()@base.square())).argmax(1)
    low=grid[(idx-1).clamp_min(0)]
    high=grid[(idx+1).clamp_max(grid.numel()-1)]
    def score(rate):
        b=torch.exp(-rate[:,None]*dt)*ok
        return (y*b).sum(1).square()/b.square().sum(1)
    ratio=(math.sqrt(5)-1)/2
    a,b=high-ratio*(high-low),low+ratio*(high-low)
    sa,sb=score(a),score(b)
    for _ in range(21):
        move=sa>sb
        low,high=torch.where(move,low,a),torch.where(move,b,high)
        x=torch.where(move,high-ratio*(high-low),low+ratio*(high-low))
        sx=score(x)
        a,b=torch.where(move,x,b),torch.where(move,a,x)
        sa,sb=torch.where(move,sx,sb),torch.where(move,sa,sx)
    rate=(low+high)/2
    basis=torch.exp(-rate[:,None]*dt)*ok
    amp=(y*basis).sum(1)/basis.square().sum(1)
    s0=amp*torch.exp(te[0]*rate)
    n=ok.sum(1)
    residual=(y-amp[:,None]*basis).square().sum(1)
    total=(y-ok*(y.sum(1)/n)[:,None]).square().sum(1)
    rsq=1-residual/total.clamp_min(1e-20)
    good=(rate>1)&(rate<999.99)&(s0>0)&s0.isfinite()&(rsq>0)
    return good,torch.stack([1000/rate,rate,s0,(residual/n).sqrt(),rsq],1).float()

def percentile(v,q):
    if not v.numel():raise ValueError('No valid samples')
    if v.numel()<=16777216:return torch.quantile(v,q)
    n=q*(v.numel()-1);k=int(n)
    low=torch.kthvalue(v,k+1).values
    if k==n:return low
    return low.lerp(torch.kthvalue(v,k+2).values,n-k)

def fit(a):
    p=sorted((a.session/'anat').glob('*_part-mag_MEGRE.nii.gz'))
    if len(p)<2 or len(set(x.name.split('_echo-')[0] for x in p))!=1:raise ValueError('Expect one 2+ echo MEGRE series')
    p.sort(key=lambda x:int(re.search(r'echo-(\d+)_',x.name)[1]))
    if [int(re.search(r'echo-(\d+)_',x.name)[1]) for x in p]!=list(range(1,len(p)+1)):raise ValueError('Echo order')
    md=[json.loads(x.with_suffix('').with_suffix('.json').read_text()) for x in p]
    te=torch.tensor([d['EchoTime'] for d in md],device='cuda',dtype=torch.float64)
    if not (torch.all(te.diff()>0) and te[0]>0 and te[-1]<1 and len({d.get('MagneticFieldStrength') for d in md})==1):raise ValueError('TE or B0')
    ref=image(p[0])
    y=torch.stack([tensor(image(x,ref)).flatten() for x in p],1)
    ok=y.isfinite()&(y>0)
    count=ok.sum(1).byte()
    e1=y[:,0]
    cutoff=float(percentile(e1[ok[:,0]].double(),.99))*.01
    use=torch.where(ok[:,0]&(e1>=cutoff)&(count>=min(4,len(p))))[0]
    result=torch.zeros((y.shape[0],5),device='cuda')
    for ind in use.split(131072):
        if len(p)==2:
            first,last=y[ind].double().unbind(1)
            rate=torch.log(first/last)/(te[1]-te[0])
            good=(rate>1)&(rate<1000)
            amp=first*torch.exp(te[0]*rate)
            good&=amp.isfinite()
            vals=torch.stack([1000/rate,rate,amp,rate*0,torch.ones_like(rate)],1).float()
        else:
            good,vals=estimate(y[ind],te)
        result[ind[good]]=vals[good]
    mask=result[:,0]>0
    if not mask.any():raise RuntimeError('No fitted voxels')
    outputs=dict(zip(['T2star_ms','R2star_Hz','S0','fit_rmse','fit_r_squared'],result.unbind(1)))
    outputs.update(magnitude_echo1=e1,valid_echo_count=count,fit_mask=mask.byte(),
                   magnitude_rms=torch.where(ok,y,0.).square().mean(1).sqrt())
    for k,x in outputs.items():put(x,ref,a.out/(k+'.nii.gz'))
    from qsm_units import metadata,scanner_files,source
    vendor=[]
    conversion=None
    if a.supplemental:
        for suffix,name in [('QSM','QSM_vendor'),('SWIcombined','SWI_vendor')]:
            files=(scanner_files(a.supplemental/'scanner') if suffix=='QSM'
                   else list((a.supplemental/'scanner').glob('*_'+suffix+'.nii.gz')))
            if not files:continue
            if len(files)!=1 or files[0].name.split('_')[0:2]!=p[0].name.split('_')[0:2]:raise ValueError('Ambiguous auxiliary inputs')
            im=image(files[0],ref)
            if suffix=='QSM':
                data,conversion=source(files[0])
                meta=json.loads(files[0].with_suffix('').with_suffix('.json').read_text())
                conversion['UIHIntegerPPB']=bool(meta.get('UIHStorage') and conversion['SourceUnits']=='ppb')
                if str(meta.get('reference','')).lower() in ('csf','lateral ventricular csf'):
                    raise ValueError('Expected input before CSF referencing')
                masks=list((a.supplemental/'scanner').glob('*_desc-QSMcoverage_mask.nii.gz'))
                if masks:
                    from qsm_units import digest
                    if len(masks)!=1:raise ValueError('Ambiguous QSM mask')
                    coverage=tensor(image(masks[0],ref))
                    if not ((coverage==0)|(coverage==1)).all():raise ValueError('Nonbinary QSM mask')
                    path=a.out/'QSM_input_mask.nii.gz'
                    put(coverage.byte(),ref,path)
                    conversion['MaskSHA256']=digest(path)
                v=torch.as_tensor(np.ascontiguousarray(data,dtype=np.float32),device='cuda')
            else:
                v=tensor(im)
            if not v.isfinite().all():raise ValueError(suffix)
            target=a.out/(name+'.nii.gz')
            put(v,ref,target)
            if suffix=='QSM':
                dump(a.out/'QSM_vendor.json',metadata(target,conversion))
            vendor.append(name)
    if conversion is None and (a.out/'QSM_vendor.nii.gz').exists():
        raise ValueError('QSM is absent but the output contains an older map. Use a fresh batch.')
    phases=[path.with_name(path.name.replace('_part-mag_', '_part-phase_')) for path in p]
    if conversion is None and any(x.exists() for x in phases):
        from fnit.head_qsm.reconstruct import check_vendor
        check_vendor(md)
        if not all(x.exists() for x in phases):raise ValueError('Missing phase echo')
        from fnit.head_qsm.reconstruct import reconstruct_files
        masks=list((a.supplemental/'scanner').glob('*_desc-QSMbrain_mask.nii.gz')) if a.supplemental else []
        if len(masks)>1:raise ValueError('Ambiguous native GRE mask')
        if masks:
            brain=masks[0]
        else:
            from t1_affine import _robust_bet
            neurological=np.linalg.det(ref.affine[:3,:3])>0
            vol=tensor(ref)
            if neurological:vol=vol.flip(0)
            voxel=torch.tensor(ref.header.get_zooms(),device=vol.device,dtype=torch.float64)
            brain_mask,_=_robust_bet(vol.contiguous(),voxel,.35)
            if neurological:brain_mask=brain_mask.flip(0)
            brain=a.out/'GRE_brain_mask.nii.gz'
            put(brain_mask.byte(),ref,brain)
        conversion=reconstruct_files(p,phases,brain,a.out)['QSMProvenance']
    if conversion is None and (a.out/'QSM_recon.nii.gz').exists():
        raise ValueError('Unexpected stale reconstructed susceptibility')
    return dict(fit_method='two-echo log ratio' if len(p)==2 else 'mono-exponential least squares',
                echo_times_s=te.tolist(),fitted_voxels=int(mask.sum()),candidate_voxels=len(use),
                first_echo_cutoff=cutoff,fit_R2_median=float(percentile(result[mask,-1],.5)),
                vendor=vendor,QSM_units='ppb' if conversion else None,QSMProvenance=conversion,files=[x.name for x in p])

def main():
    parser=argparse.ArgumentParser()
    for k in ('session','assets','anat','out','supplemental'):parser.add_argument('--'+k,type=Path,required=k!='supplemental')
    parser.add_argument('--stage',choices=['fit','regions'],required=True)
    a=parser.parse_args()
    a.out.mkdir(exist_ok=True,parents=True)
    torch.cuda.set_per_process_memory_fraction(min(.95,18e9/torch.cuda.get_device_properties(0).total_memory))
    torch.backends.cuda.matmul.allow_tf32=True
    torch.backends.cudnn.allow_tf32=True
    t=time.perf_counter()
    with torch.no_grad():
        if a.stage=='fit':qc=fit(a)
        else:
            from gre_regions import regions
            qc=regions(a)
    torch.cuda.synchronize()
    qc.update(seconds=time.perf_counter()-t,peak_bytes=torch.cuda.max_memory_allocated())
    dump(a.out/(a.stage+'_qc.json'),qc)
    print(str(qc)[:430],flush=True)
if __name__=='__main__':main()

