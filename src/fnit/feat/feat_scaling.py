"""Estimate a single FEAT-style scaling factor from a 4D BOLD acquisition."""
from __future__ import annotations
import math
import torch
import numpy as np
from fnit.flirt.core import _robust_limits, _serial_float64_sum
from fnit.connectome.masks import maskfilter_six_connected
from fnit.sienax._skull import (ensure, topology, dot, one_ring, spacing,
                               fold_score, half_steps)

def bet_limits(image):
    """NEWIMAGE 2203.11 rounds histogram offsets before adding the float32 minimum.

    The FNIT FLIRT helper rounds after the addition. Both yield the same
    thresholds for a zero minimum. Preserve that helper for the common zero
    background case and narrow only the bin offsets for nonzero backgrounds.
    """
    lo,hi=_robust_limits(image)
    mn,mx=torch.stack(torch.aminmax(image)).cpu().numpy()
    width=float(mx-mn)/1000
    if mn!=0 and width>0 and hi-lo>=100*width:
        low,high=[round((x-float(mn))/width) for x in (lo,hi)]
        lo,hi=[float(mn+np.float32(index*width)) for index in (low,high)]
    return lo,hi


def initial_shape(image,voxel,*,centre=None):
    """Build the initial surface, optionally around an updated voxel centre."""
    lo,hi=bet_limits(image)
    ensure(hi>lo,"Empty intensity range")
    threshold=lo+.1*(hi-lo)
    bright=image.double()>threshold
    dx,dy,dz=voxel.tolist()
    r=(.75*int(bright.sum())*dx*dy*dz/math.pi)**(1/3)
    ensure(r>0 and min(np.asarray(image.shape)*np.asarray(voxel.tolist()))>r,"Required whole-brain field of view")
    axes=[torch.arange(n,device=image.device,dtype=torch.float64) for n in image.shape]
    if centre is None:
        w=torch.where(bright,image.double().clamp(max=hi)-lo,0.)
        # FLIRT already provides a serial accumulation routine for scalar COGs.
        # Preserve x-fastest summation at the four reductions that seed BET.
        nonzero=bright.permute(2,1,0).nonzero().flip(-1)
        weights=w[tuple(nonzero.T)]
        total=_serial_float64_sum(weights.cpu().numpy())
        centre=w.new_tensor([_serial_float64_sum((weights*v*step).cpu().numpy())/total
                             for v,step in zip(nonzero.T,voxel)])
    else:
        centre=centre*voxel
    xx,yy,zz=[(x*voxel[k]-centre[k]).square() for k,x in enumerate(axes)]
    region=(xx[:,None,None]+yy[None,:,None]+zz[None,None,:])<r*r
    pool=image[region&(image>lo)&(image<hi)]
    mid=float(pool.kthvalue(pool.numel()//2).values) if pool.numel()>=2 else hi
    points,faces,rings=[torch.as_tensor(x,device=image.device) for x in topology()]
    meta=dict(robust_min=lo,robust_max=hi,threshold=threshold,inner_median=mid,
              centre_scaled_mm=centre.tolist(),radius_mm=r)
    return centre+(.5*r)*((points+centre)-centre),faces,rings,meta


def evolve(image,p0,faces,rings,meta,voxel,*,fraction=.30,curvature_tanh=torch.tanh):
    """Synchronous surface updates with optional T1 curvature rounding."""
    lo=meta["robust_min"]
    inner=meta["inner_median"]
    threshold=meta["threshold"]
    low,high=1./10,1./3.33
    pivot=(high+low)*.5
    gain=6./(high-low)
    device=p0.device
    neighbours=rings[...,0]
    degree=(neighbours!=torch.arange(len(p0),device=device)[:,None]).sum(1).double()
    p=p0.clone()
    edge=spacing(p,neighbours,degree)
    limit=torch.tensor(image.shape,device=device)
    width=torch.tensor([image.shape[1]*image.shape[2],image.shape[2],1],device=device)
    data=image.double().flatten()
    inside_factor=torch.ones((),device=device,dtype=p.dtype)

    def step():
        mean,direction=one_ring(p,rings,faces,degree)
        depth=dot(direction,mean)
        projection=depth[:,None]*direction
        curvature=2*dot(projection,direction).abs()/edge.square()
        bend=.5*(1+curvature_tanh(gain*(curvature-pivot)))
        bend=torch.where(depth>0,(bend*inside_factor).clamp_max(1.),bend)
        first=(p-direction)/voxel+.5
        increment=direction/voxel
        samples=[first]
        for _ in range(5):
            samples.append(samples[-1]-increment)
        ix=torch.stack(samples+[first-6.*increment],1).long()
        valid=((ix>=0)&(ix<limit)).all((1,2))
        sample=data[(ix.clamp_min(0).minimum(limit-1)*width).sum(-1)]
        floor=sample.amin(1).clamp(max=inner).clamp_min(lo)
        ceiling=sample[:,:2].amax(1).clamp_min(threshold).clamp_max(inner)
        contrast=ceiling-lo
        cutoff=contrast*(fraction**.275)+lo
        force=2*(floor-cutoff)/torch.where(contrast>0,contrast,1.)
        regular=.5*(mean-projection)+bend[:,None]*projection
        update=torch.where(valid,force,0.)*(.05*edge)
        p.add_(regular+direction*update[:,None])

    # The graph contains a single synchronous deformation step, mesh state,
    # spacing and the retry smoothing factor are read again at each replay.
    run_step=step
    if device.type=="cuda":
        warm=torch.cuda.Stream()
        warm.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(warm):
            step()
        torch.cuda.current_stream().wait_stream(warm)
        graph=torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            step()
        run_step=graph.replay
    scores=[]
    for attempt in range(11):
        p.copy_(p0)
        inc=10.**(attempt+1) if attempt else 1.
        inside_factor.fill_(inc)
        for i in range(1000):
            if i==50 or i%100==0:
                edge.copy_(spacing(p,neighbours,degree))
            if attempt and i>750:
                inside_factor.fill_(4.*(1.-i/1000.)*(inc-1.)+1.)
            run_step()
        scores.append(fold_score(p,p0,neighbours,degree))
        if scores[-1]<=4000:
            break
    meta.update(fold_scores=scores,passes=len(scores),final_edge_mm=float(edge))
    ensure(scores[-1]<=4000,"Persistent intersections in BET mesh: "+str(scores))
    return p



def rasterize(p,faces,voxel,shape):
    # Rescale physical coordinates by the minimum spacing for half-step sampling.
    scale=voxel.min()
    limit=torch.tensor(shape,device=p.device)
    barrier=torch.zeros(shape,dtype=torch.bool,device=p.device)
    for chunk in faces.split(700):
        a,b,c=(p[chunk]/scale).unbind(1)
        endpoint,bundle=half_steps(b,a)
        ray,_=half_steps(c[bundle],endpoint)
        ix=(ray*scale/voxel+.5).floor().long()
        ix=ix[((ix>=0)&(ix<limit)).all(1)]
        barrier[tuple(ix.T)]=True
    seed=(p.mean(0)/voxel).long()
    ensure(((seed>=0)&(seed<limit)).all(),"BET centre outside grid")
    filled=torch.zeros_like(barrier)
    filled[tuple(seed)]=True
    while True:
        before=filled
        for _ in range(8):
            filled=maskfilter_six_connected(filled,"dilate",passes=1)&~barrier
        if torch.equal(before,filled):
            break
    mask=filled|barrier
    ensure(mask.any() and not mask.all(),"Open or empty surface in BOLD mask")
    return mask



def _percentile(values, fraction, *, zero_count=0):
    """NEWIMAGE empirical order statistic with implicit masked zeros."""
    n = values.numel() + zero_count
    rank = int(n*fraction)
    if zero_count:
        neg = int((values < 0).sum())
        if neg <= rank < neg + zero_count:
            return 0.
        if rank >= neg + zero_count:
            rank -= zero_count
    return float(values.reshape(-1).kthvalue(rank+1).values)


@torch.no_grad()
def feat_scaling(data, affine):
    """Estimate the FEAT multiplier without changing data or the analysis mask.

    data: finite float32 CUDA tensor [X,Y,Z,T] in native orientation before masking.
    affine: 4x4 voxel-to-world matrix, in mm. Returns (QC dict, BET mask, strict mask).
    The last two outputs are boolean CUDA tensors on the input grid.
    """
    ensure(data.is_cuda and data.ndim == 4 and data.size(-1)>1 and data.dtype==torch.float32,
           "Expected float32 4D CUDA data")
    ensure(data.isfinite().all(),"Nonfinite BOLD")
    matrix = np.asarray(affine,dtype=np.float64)
    ensure(matrix.shape == (4,4) and np.isfinite(matrix).all() and
           abs(np.linalg.det(matrix[:3,:3])) > 1.e-8, "Invalid voxel-to-world matrix")
    voxel = torch.as_tensor(np.linalg.norm(matrix[:3,:3],axis=0),device=data.device)
    flip = np.linalg.det(matrix[:3,:3])>0
    image = data.sum(dim=-1,dtype=torch.float64).div_(data.shape[-1]).float()
    if flip:
        image = image.flip(0)
    p0,faces,rings,meta = initial_shape(image,voxel)
    vertices = evolve(image,p0,faces,rings,meta,voxel)
    mask = rasterize(vertices,faces,voxel,image.shape)
    if flip:
        mask = mask.flip(0)
    values = data[mask]
    zeros = data.numel()-values.numel()
    p02 = _percentile(values,.02,zero_count=zeros)
    p98 = _percentile(values,.98,zero_count=zeros)
    ensure(p98>p02,"Empty FEAT range")
    threshold = p02+.1*(p98-p02)
    strict = torch.zeros_like(mask)
    minimum = values.amin(-1)
    strict[mask] = (minimum>=threshold)&(minimum>0)
    del values
    ensure(strict.any(),"Empty FEAT reference mask")
    median = _percentile(data[strict],.5)
    ensure(median>0,"Invalid FEAT reference median")
    stats = dict(method="FEAT_10000_over_strict_mask_median",bet_fraction=.30,
                 p02=p02,p98=p98,threshold=threshold,median=median,
                 multiplier=10000./median,strict_mask_voxels=int(strict.sum()),
                 bet_voxels=int(mask.sum()),n_volumes=data.shape[-1],surface=meta)
    return stats,mask,strict

