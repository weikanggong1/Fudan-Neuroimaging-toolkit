"""Device-resident FNIT PICA and ICA-AROMA for 3D+t HEAD images."""
import math
import random
import numpy as np
import nibabel as nb
import torch
from fnit.melodic.ica import _symmetric_decorrelation, _fsl_uniform, _mixture_posterior
from func import D, check, reads, grid

def estimate_resels(x,mask):
    # x is demeaned with one time series per in-mask voxel.
    x=x/x.square().sum(1,keepdim=True).clamp_min(1e-12).sqrt()
    index=torch.full(mask.shape,-1,device=D,dtype=torch.long)
    index[mask]=torch.arange(len(x),device=D)
    c=torch.stack((index[1:,1:,1:],index[:-1,1:,1:],index[1:,:-1,1:],index[1:,1:,:-1]),-1)
    indices=c[(c>=0).all(-1)].T
    a=x[indices[0]]
    aa=a.square().sum()
    def corr(i):
        b=x[i]
        return 2*(a*b).sum()/(aa+b.square().sum()).clamp_min(1.e-12)
    r=torch.stack([corr(i) for i in indices[1:]]).clamp(1.e-4,.99999)
    return (-2*math.log(2)/r.log()).sqrt().prod().float().item()

def circle_law(n,samples):
    ar=torch.tensor(n/samples,device=D,dtype=torch.float32).double()
    lo=(1-ar.sqrt()).square().float()
    hi=(1+ar.sqrt()).square().float()
    a,b=.9*lo,1.1*hi
    grid=(a+(b-a)/(30*n)*torch.arange(1,30*n+1,device=D)).double()
    step=(hi-lo)/(10*n)
    offsets=(step*torch.arange(1,10*n+1,device=D)).double()
    x=offsets+lo.double()
    pdf=(offsets*((hi-lo).double()-offsets)).clamp_min(0).sqrt()/(2*math.pi*ar*x)
    cdf=torch.cat((pdf.new_zeros(1),pdf.cumsum(0)))
    count=(n*(1-step.double()*cdf[torch.searchsorted(x,grid)])).clamp_min(0).floor().long()
    pick=(count[:-1]>count[1:]) & (count[:-1]<=n)
    expected=x.new_zeros(n)
    expected[count[:-1][pick]-1]=grid[:-1][pick]
    return expected.clamp_min(5.e-9)

def ppca(eigenvalues,num_voxels,resels):
    y=eigenvalues[2:].flip(0)
    y=y.clamp_min(y[0].clamp_min(1.)*1.e-12)
    n=len(y)
    samples=max(n+1,int(num_voxels/(2.5*resels)))
    adjusted=(y/circle_law(n,samples)).sort(descending=True).values
    cap=int(torch.searchsorted(y.cumsum(0)/y.sum(),.98))
    cap=min(cap if cap>=3 else n//2,n-2)
    check(cap>=3,'Insufficient PPCA rank')
    s=adjusted[:cap].clamp_min(adjusted[0]*1.e-12)
    tail=torch.cat((s.flip(0).cumsum(0).flip(0)[1:],.95*s[-1:]))
    k=torch.arange(1,cap+1,device=D,dtype=torch.float64)
    v=(tail/(cap-k).clamp_min(1)).clamp_min(.01)
    def logpos(t):
        return torch.where(t>0,t,1.).log().triu(diagonal=1).sum(1)
    h=(logpos(s[:,None]-s)+logpos(v.reciprocal()-s[:,None].reciprocal())).cumsum(0)
    vol=(-math.log(2)+torch.lgamma((cap-k+1)/2)-.5*math.log(math.pi)*(cap-k+1)).cumsum(0)
    score=(vol-(samples//2)*(s.log().cumsum(0)+(cap-k)*v.log())+h+
           .5*math.log(2*math.pi)*(cap*k-k*(k+1)/2+k)-.5*math.log(samples)*k)[:-2]
    peaks=(score[:-1]>=score[1:]).nonzero().flatten()
    return int(peaks[0] if len(peaks) else score.argmax())+1

def pica(data,mask,out,ref):
    """Apply FNIT PICA in memory. Keep resels, order selection, thresholds and FFT on CUDA."""
    out.mkdir(exist_ok=True)
    def pca(x):
        y=x-x.mean(0)
        return torch.linalg.eigh((y.T@y)/len(y))
    x=data[mask].double()
    x-=x.mean(1,keepdim=True)
    nt=x.shape[1]
    resels=estimate_resels(x,mask)
    ok=x.square().mean(1)>1.e-12
    inds=mask.nonzero()[ok]
    x=x[ok]
    val,vec=pca(x)
    m=min(30,nt-1,len(x)-1)
    proj=vec[:,-m:]
    scores=(x@proj)/val[-m:].clamp_min(1.e-12).sqrt()
    residual=x-((scores*(scores.abs()>=2.3))*val[-m:].clamp_min(1.e-12).sqrt())@proj.T
    scale=residual.std(1)
    ok=scale>=.01
    inds=inds[ok]
    x=x[ok]/scale[ok,None]
    del scores,residual
    check(len(x)>nt,'Low PICA support')
    val,vec=pca(x)
    k=ppca(val,len(x),resels)
    print(f'FNIT PPCA {k} components, {len(x)} voxels, smoothness product {resels:g}',flush=True)
    check(val[-k]>val[-1]*1.e-7,'PPCA exceeds numerical rank')
    frac=(val[-k:].sum()/val.sum()).item()
    v=vec[:,-k:].flip(1)
    s=val[-k:].flip(0).sqrt()
    w=(x@v)/s
    # Match FNIT's deterministic FSL-compatible RNG for initialization.
    seed=torch.as_tensor(_fsl_uniform(nt,k,0),device=D)
    u=_symmetric_decorrelation((seed.T@v)/s)
    for it in range(1,501):
        z=w@u.T
        new=_symmetric_decorrelation(3*(z.square().T@w)/len(w)-z.mean(0)[:,None]*u)
        change=((new@u.T).diagonal().abs()-1.).abs().max().item()
        u=new
        if change<.001: break
    maps=w@u.T
    mix=(v*s)@u.T
    tscale=mix.std(0)
    maps*=tscale
    mix/=tscale
    u*=tscale[:,None]
    sign=maps[maps.abs().argmax(0),torch.arange(k,device=D)].sign()
    order=maps.std(0).argsort(descending=True)
    maps=(maps*sign)[:,order]
    mix=(mix*sign)[:,order]
    ic_scale=((u[order]/s[None,:])@v.T).square().sum(1).rsqrt()
    err=(x-maps@mix.T).std(1)
    err=torch.where(err>=.05,err,1.)
    z=maps*(math.sqrt((nt-k)/(nt-1))/err[:,None])*ic_scale
    check(torch.isfinite(z).all() and torch.isfinite(mix).all(),'Degenerate spatial ICA')
    thresh=torch.zeros((*mask.shape,k),dtype=torch.float32,device=D)
    for i in range(k):
        a,p=_mixture_posterior(z[:,i])
        thresh[inds[:,0],inds[:,1],inds[:,2],i]=torch.where(p>=.5,a,0.)
    spec=torch.fft.rfft(mix,n=nt+nt%2,dim=0)[1:].abs().square()
    np.savetxt(out/'ica_mixing.tsv',mix.cpu().numpy(),delimiter='\t',fmt='%.10g')
    np.savetxt(out/'ica_frequency_power.tsv',spec.cpu().numpy(),delimiter='\t',fmt='%.10g')
    image=nb.Nifti1Image(thresh.cpu().numpy(),ref.affine)
    nb.save(image,out/'ica_thresholded.nii.gz')
    meta=dict(components=k,voxels=len(x),iterations=it,converged=change<.001,last_change=change,
              ppca_resels=resels,pca_variance_explained=frac)
    return mix,spec,image,meta

def aroma(mix,spec,ic_mni,tr,motion,assets,out):
    k=mix.shape[1]
    rp=torch.as_tensor(np.loadtxt(motion),device=D,dtype=torch.float64)
    rp=torch.cat((rp,rp.diff(dim=0,prepend=rp[:1])),1)
    zero=torch.zeros_like(rp[:1])
    model=torch.cat((rp,torch.cat((zero,rp[:-1])),torch.cat((rp[1:],zero))),1)
    rng=random.Random(0)
    rows=torch.tensor([rng.sample(range(len(mix)),round(.9*len(mix))) for _ in range(1000)],device=D)
    def norm(x):
        x=x-x.mean(1,keepdim=True)
        return x/x.norm(dim=1,keepdim=True).clamp_min(1.e-15)
    def corr(a,b):
        return (norm(a).transpose(1,2)@norm(b)).abs().amax(2)
    def evaluate(r):
        a,b=mix[r],model[r]
        return torch.maximum(corr(a,b),corr(a.square(),b.square()))
    motioncorr=torch.cat([evaluate(r) for r in rows.split(32)]).mean(0)
    nyq=.5/tr
    hz=nyq*torch.arange(1,len(spec)+1,device=D,dtype=torch.float64)/len(spec)
    power=spec[hz>.01].cumsum(0)
    half=(power/power[-1].clamp_min(1.e-15)-.5).abs().argmin(0)
    hfc=torch.where(power[-1]>0,(hz[hz>.01][half]-.01)/(nyq-.01),0.)
    def region(key):
        p=assets/f'mask_{key}.nii.gz'
        check(grid(ic_mni,nb.load(p)),f'AROMA {key} grid')
        return reads(p)>.5
    csf,edge,exterior=[region(s) for s in ('csf','edge','out')]
    fractions=[]
    for i in range(0,k,8):
        a=torch.as_tensor(np.asarray(ic_mni.dataobj[...,i:i+8]),device=D).abs()
        total=a.sum((0,1,2),dtype=torch.float64)
        c=a[csf].sum(0,dtype=torch.float64)
        e=a[edge].sum(0,dtype=torch.float64)+a[exterior].sum(0,dtype=torch.float64)
        fractions.append(torch.stack((torch.where(total>c,e/(total-c),0.),torch.where(total>0,c/total,0.))))
    e,c=torch.cat(fractions,dim=1)
    noise=(-19.9751070082159+9.95127547670627*motioncorr+24.8333160239175*e>0)|(c>.1)|(hfc>.35)
    features=torch.stack((motioncorr,e,hfc,c),1)
    check(torch.isfinite(features).all(),'Nonfinite AROMA features')
    np.savetxt(out/'feature_scores.txt',features.cpu().numpy(),fmt='%.10g')
    indices=(noise.nonzero().flatten()+1).tolist()
    (out/'classified_motion_ICs.txt').write_text(','.join(map(str,indices))+'\n')
    return noise,indices

def highpass(x,tr):
    """CUDA projection corresponding to FNIT FEAT Gaussian highpass, mean preserved."""
    n=x.shape[1]
    sigma=50./tr
    t=torch.arange(n,dtype=torch.float64,device=D)
    dt=t-t[:,None]
    w=torch.exp(-.5*(dt/sigma).square())*(dt.abs()<=int(3*sigma))
    a=(w*dt).sum(1,keepdim=True)
    c=(w*dt.square()).sum(1,keepdim=True)
    projection=w*(c-a*dt)/(c*w.sum(1,keepdim=True)-a.square())
    y=x.double()
    y-=(y-y.mean(1,keepdim=True))@projection.T
    y+=x.double().mean(1,keepdim=True)-y.mean(1,keepdim=True)
    return y.float()

def denoise(x,mix,noise):
    y=x.double()
    m=mix-mix.mean(0)
    coef=torch.linalg.pinv(m,rtol=1.e-8)@(y-y.mean(1,keepdim=True)).T
    return (y-(m[:,noise]@coef[noise]).T).float()
