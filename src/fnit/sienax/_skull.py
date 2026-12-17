"""Skull-based head-size estimation and rigid refinement on a 1 mm T1 MRI grid."""
from __future__ import annotations

import functools
import hashlib
import itertools
import json
import math
from pathlib import Path
import time

import nibabel as nb
import numpy as np
import torch
import torch.nn.functional as F

from fnit.flirt.core import (_DefaultFLIRTEngine, _robust_limits, _serial_float64_sum,
                              fsl_affine_from_parameters, fsl_parameters_from_affine)

DEVICE="cuda:0"
ATLAS={
    "brain":(414185,"09c925ad165dfbe6b41b572876d67e9bbf8c5e26517e7817f9b43a8256227f53"),
    "skull":(17658,"84d81cf10fba646d97f137e07736b16bd2d3a514f5f816fae0c4ca849eb131c0"),
}
SOURCES=("T1_iso.nii.gz","T1_brain_pre.nii.gz")
TISSUES=("pgrey","vcsf","grey","white","brain")


def ensure(ok,msg):
    if not ok:
        raise ValueError(msg)


def digest(path):
    h=hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda:stream.read(4194304),b""):
            h.update(block)
    return h.hexdigest()


def save(path,payload):
    tmp=path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload,indent=2,allow_nan=False)+"\n")
    tmp.replace(path)


def norm(v):
    return torch.linalg.vector_norm(v,dim=-1)


@functools.lru_cache(maxsize=1)
def topology():
    """Build a unit icosphere, directed one-rings and triangle raster order."""
    # The chosen axes fix the sampling lattice. The corner from which rays
    # enter each facet matters for the discrete 0.5-mm rasterization.
    phi=round((1+math.sqrt(5))/2/math.sqrt((1+math.sqrt(5))**2/4+1),10)
    small=round(1/math.sqrt((1+math.sqrt(5))**2/4+1),10)
    points=np.array([np.roll([phi*i,small*j,0.],k) for k in range(3)
                     for i,j in itertools.product((-1,1),repeat=2)])
    points=points[[3,1,0,2,11,9,8,10,7,5,4,6]]
    faces=[]
    for ids in itertools.combinations(range(12),3):
        tri=points[list(ids)]
        if np.max(np.linalg.norm(tri-np.roll(tri,1,axis=0),axis=1))>1.06:
            continue
        axes=(tri==0).argmax(1)
        modes=np.bincount(axes,minlength=3)
        if modes.max()==1:
            key=0 if (tri[:,:2].sum(0)>0).all() else 1
            i=int(np.where(axes==key)[0][0])
        else:
            key=int(modes.argmax())
            flag=(tri[:,2]>0,tri[:,0]>0,tri[:,0]*tri[:,1]>0)[key]
            i=int(np.where((axes==key)&flag)[0][0])
        a,b,c=np.roll(ids,-i).tolist()
        if np.dot(np.cross(points[c]-points[a],points[b]-points[a]),points[a])<0:
            b,c=c,b
        # Preserve facet traversal: the three opposite-edge families,
        # then the eight corner facets, ordered by octant.
        centre=tri.sum(0)
        if modes.max()==1:
            block=3
            ordering=tuple((centre<0).tolist())
        else:
            block=(key-1)%3
            first,second=((2,1),(0,2),(1,0))[block]
            ordering=tuple((centre[[first,second]]<0).tolist())
        faces.append((block,ordering,(a,b,c)))
    faces=[v[2] for v in sorted(faces)]
    for _ in range(4):
        faces=np.asarray(faces)
        sides=np.sort(np.stack((faces,np.roll(faces,-1,axis=1)),axis=-1),axis=2)
        edges,first,reverse=np.unique(sides[:,[1,2,0]].reshape(-1,2),axis=0,
                                      return_index=True,return_inverse=True)
        order=first.argsort()
        edges=edges[order]
        bc,ca,ab=order.argsort()[reverse].reshape(-1,3).T+len(points)
        a,b,c=faces.T
        faces=np.stack([(ab,bc,ca),(ca,a,ab),(bc,c,ca),(ab,b,bc)],axis=-1).transpose(1,2,0).reshape(-1,3)
        points=np.vstack((points,points[edges].mean(1)))
        points*=1./np.sqrt(np.square(points).sum(1,keepdims=True))
    ensure(points.shape==(2562,3) and faces.shape==(5120,3),"Icosphere topology")
    rings=[{} for _ in points]
    incident=[[] for _ in points]
    for it,tri in enumerate(faces):
        for a,b,c in (tri,np.roll(tri,1),np.roll(tri,2)):
            incident[a].append(it)
            for neighbour in (b,c):
                rings[a].pop(neighbour,None)
                rings[a][neighbour]=True
    indices=np.zeros((len(points),6,2),dtype=np.int64)
    for i,ring in enumerate(rings):
        indices[i,:,0]=i
        indices[i,:,1]=len(faces)
        indices[i,:len(ring),0]=list(ring)
        indices[i,:len(ring),1]=incident[i]
    ensure(all(len(r) in (5,6) for r in rings),"Bad one-ring")
    return points,faces,indices


def initial_shape(image):
    lo,hi=_robust_limits(image)
    ensure(hi>lo,"Empty intensity range")
    threshold=lo+.1*(hi-lo)
    bright=image.double()>threshold
    r=(.75*int(bright.sum())/math.pi)**(1/3)
    ensure(r>0 and min(image.shape)>r,"Expected whole-head 1 mm image")
    w=torch.where(bright,image.double().clamp(max=hi)-lo,0.)
    axes=[torch.arange(n,device=image.device,dtype=torch.float64) for n in image.shape]
    # FLIRT already provides a serial accumulation routine for scalar COGs.
    # Preserve x-fastest summation at the four reductions that seed BET.
    nonzero=bright.permute(2,1,0).nonzero().flip(-1)
    weights=w[tuple(nonzero.T)]
    total=_serial_float64_sum(weights.cpu().numpy())
    centre=w.new_tensor([_serial_float64_sum((weights*v).cpu().numpy())/total
                         for v in nonzero.T])
    xx,yy,zz=[(x-centre[k]).square() for k,x in enumerate(axes)]
    region=(xx[:,None,None]+yy[None,:,None]+zz[None,None,:])<r*r
    pool=image[region&(image>lo)&(image<hi)]
    mid=float(pool.kthvalue(pool.numel()//2).values) if pool.numel()>=2 else hi
    points,faces,rings=[torch.as_tensor(x,device=image.device) for x in topology()]
    meta=dict(robust_min=lo,robust_max=hi,threshold=threshold,inner_median=mid,
              centre_scaled_mm=centre.tolist(),radius_mm=r)
    return centre+(.5*r)*((points+centre)-centre),faces,rings,meta


def ordered_sum(x):
    a,b,c,d,e,f=x.unbind(1)
    return a+b+c+d+e+f


def dot(a,b):
    x,y,z=(a*b).unbind(-1)
    return x+y+z


def one_ring(p,edges,faces,degree):
    a,b,c=p[faces].unbind(1)
    left,right=c-a,b-a
    normal=left.roll(2,1)*right.roll(1,1)-left.roll(1,1)*right.roll(2,1)
    total=ordered_sum(F.pad(normal,(0,0,0,1))[edges[...,1]])
    samples=p[edges[...,0]]
    neighbour_sum=ordered_sum(samples.masked_fill((edges[...,1]==len(faces))[...,None],0.))
    delta=neighbour_sum/degree[:,None]-p
    return delta,total/dot(total,total).sqrt().clamp_min(1.e-14)[:,None]


def spacing(p,neighbours,degree):
    delta=p[neighbours]-p[:,None]
    means=ordered_sum(dot(delta,delta).sqrt())/degree
    return means.new_tensor(_serial_float64_sum(means.cpu().numpy())/len(means))


def fold_score(p,p0,neighbours,degree):
    length=spacing(p,neighbours,degree)
    original=spacing(p0,neighbours,degree)
    dist=torch.cdist(p,p,compute_mode="donot_use_mm_for_euclid_dist")
    near=dist<length
    near.fill_diagonal_(False)
    near.scatter_(1,neighbours,False)
    a,b=near.nonzero(as_tuple=True)
    return float((dist[a,b]/length-norm(p0[a]-p0[b])/original).square().sum())


def evolve(image,p0,faces,rings,meta):
    """Synchronous surface updates, plus higher-curvature retries on folding."""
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
        bend=.5*(1+torch.tanh(gain*(curvature-pivot)))
        bend=torch.where(depth>0,(bend*inside_factor).clamp_max(1.),bend)
        first=p-direction+.5
        samples=[first]
        for _ in range(5):
            samples.append(samples[-1]-direction)
        ix=torch.stack(samples+[first-6.*direction],1).long()
        valid=((ix>=0)&(ix<limit)).all((1,2))
        sample=data[(ix.clamp_min(0).minimum(limit-1)*width).sum(-1)]
        floor=sample.amin(1).clamp(max=inner).clamp_min(lo)
        ceiling=sample[:,:2].amax(1).clamp_min(threshold).clamp_max(inner)
        contrast=ceiling-lo
        cutoff=contrast*(.5**.275)+lo
        force=2*(floor-cutoff)/torch.where(contrast>0,contrast,1.)
        regular=.5*(mean-projection)+bend[:,None]*projection
        update=torch.where(valid,force,0.)*(.05*edge)
        p.add_(regular+direction*update[:,None])

    # The graph contains a single synchronous deformation step; mesh state,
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
    return p,one_ring(p,rings,faces,degree)[1]


def half_steps(start,end):
    """Sample straight segments every half millimetre, including the origin."""
    delta=end-start
    length=norm(delta)
    k=torch.arange(int(2*float(length.max()))+1,device=start.device,dtype=start.dtype)*.5
    valid=k[None,:]<=length[:,None]
    source,d=valid.nonzero(as_tuple=True)
    return start[source]+F.normalize(delta,dim=-1)[source]*k[d,None],source


def seeds(image,p,faces,rings):
    """Rasterize the brain surface, assigning eligible vertices by one-ring distance."""
    limit=torch.tensor(image.shape,device=image.device)
    surface=torch.zeros_like(image,dtype=torch.bool)
    for chunk in faces.split(768):
        a,b,c=p[chunk].unbind(1)
        end,index=half_steps(b,a)
        ray,_=half_steps(c[index],end)
        idx=(ray+.5).floor().long()
        idx=idx[((idx>=0)&(idx<limit)).all(1)]
        surface[tuple(idx.T)]=True
    neighbours=p[rings[...,0]]
    radius=(norm(neighbours-p[:,None,:]).amax(1)*.5).ceil().long()
    points,owners=[],[]
    for r in radius.unique().tolist():
        vertices=(radius==r).nonzero(as_tuple=True)[0]
        d=torch.arange(-r,r+1,device=image.device)
        box=torch.cartesian_prod(d,d,d)
        for batch in vertices.split(max(1,600000//len(box))):
            ix=p[batch].floor().long()[:,None,:]+box[None,:,:]
            valid=((ix>=0)&(ix<limit)).all(-1)
            valid&=surface[tuple(ix.clamp_min(0).minimum(limit-1).unbind(-1))]
            i,j=valid.nonzero(as_tuple=True)
            pos,vid=ix[i,j].double(),batch[i]
            eligible=norm(pos-p[vid])<=norm(pos[:,None,:]-neighbours[vid]).amin(1)
            points.append(pos[eligible])
            owners.append(vid[eligible])
    return torch.cat(points),torch.cat(owners)


def skull_edges(image,anchors,directions,meta):
    """Select the first positive gradient peak beyond the estimated bone trough."""
    result=torch.zeros_like(image)
    distance=torch.arange(-3,30,.5,device=image.device,dtype=torch.float64)
    shape=torch.tensor(image.shape,device=image.device)
    idx=torch.arange(len(distance),device=image.device)
    data=image.double()[None,None]
    for base,n in zip(anchors.split(12000),directions.split(12000)):
        xyz=base[:,None]+distance[None,:,None]*n[:,None]
        valid=((xyz>=0)&(xyz<shape)).all(2)
        grid=(2*xyz/(shape-1)-1).flip(-1)[None,None]
        vals=F.grid_sample(data,grid,mode="bilinear",padding_mode="zeros",
                           align_corners=True)[0,0,0]
        peak,far=vals[:,6:].max(1)
        far=far+6
        score=distance/30-vals/(meta["robust_max"]-meta["robust_min"])
        score.masked_fill_(~(valid&(idx[None,:]<far[:,None])),-torch.inf)
        bottom=score.argmax(1)
        # The first difference spans 1 mm, subsequent differences span 0.5 mm.
        prev=(idx-1).expand_as(vals)-(idx[None,:]==bottom[:,None]+2).long()
        slope=vals-vals.gather(1,prev.clamp_min(0))
        usable=valid&(idx[None,:]>=bottom[:,None]+2)&(idx[None,:]<far[:,None])
        slope.masked_fill_(~usable,0.)
        prior=slope.cummax(1).values.roll(1,dims=1)
        failed=(slope>0)&(slope<=prior)
        slope.masked_fill_(failed.long().cumsum(1)>0,0.)
        best,location=slope.max(1)
        use=(best>0)&(peak>meta["threshold"])
        selected=xyz[use,location[use]].long()
        result[tuple(selected.T)]=100.
    return result


def skull_image(im):
    data=torch.as_tensor(np.ascontiguousarray(im.dataobj,dtype=np.float32),device=DEVICE)
    ensure(data.isfinite().all(),"Nonfinite T1")
    flip=np.linalg.det(im.affine[:3,:3])>0
    if flip:
        data=data.flip(0)
    p0,faces,rings,qc=initial_shape(data)
    vertices,directions=evolve(data,p0,faces,rings,qc)
    points,owners=seeds(data,vertices,faces,rings)
    result=skull_edges(data,points,directions[owners],qc)
    qc.update(surface_seeds=len(points),skull_voxels=int(torch.count_nonzero(result)),
              radiological_flip=bool(flip))
    ensure(qc["skull_voxels"]>0,"No skull candidates")
    if flip:
        result=result.flip(0)
    skull=nb.Nifti1Image(result.cpu().numpy().astype(np.int16),im.affine)
    skull.header.set_xyzt_units("mm","sec")
    return skull,qc



def load_atlas(assets,name):
    path=assets/f"MNI152_T1_2mm_{name}.nii.gz"
    size,sha=ATLAS[name]
    ensure(path.stat().st_size==size and digest(path)==sha,"Wrong atlas "+str(path))
    im=nb.load(path)
    expected=np.array([[-2,0,0,90],[0,2,0,-126],[0,0,2,-72],[0,0,0,1]])
    ensure(im.shape==(91,109,91) and np.allclose(im.affine,expected,atol=.001),
           "Wrong atlas grid")
    return im


def engine(moving,reference,init=None):
    return _DefaultFLIRTEngine(
        np.ascontiguousarray(moving.dataobj,dtype=np.float32),
        np.ascontiguousarray(reference.dataobj,dtype=np.float32),
        moving.affine,reference.affine,moving.header.get_zooms()[:3],
        reference.header.get_zooms()[:3],device=DEVICE,initial_matrix=init,
        execution="cuda_fast",candidate_batch_size=24,memory_budget_gb=2.5)


def affine_finish(reg,start):
    best=reg._schedule_optimize(start,7,4)
    reg.bound_guess=(1.,)
    best=reg._schedule_optimize(best,9,1)
    best=reg._schedule_optimize(best,12,2)
    return best[0][1]@reg.initial_matrix


def pairreg1(brain,atlas):
    """Brain search. The pairreg1 schedule ends at 2 mm."""
    reg=engine(brain,atlas)
    reg.set_scale(8)
    post,pre=reg.angular_candidates(12)
    reg.set_scale(4)
    ordered=sorted(zip(reg._schedule_measure(post),reg._schedule_measure(pre)),key=lambda c:c[0][0])
    starts=[p[j] for j in (0,1) for p in ordered[:3]]+[(0.,np.eye(4))]
    shortlisted=reg._sort(reg._schedule_optimize(starts,7,4))[:4]
    samples=[fsl_parameters_from_affine(aff,reg.level.centre)+delta
             for delta in reg._schedule_perturbations() for _,aff in shortlisted]
    extra=[(0.,a) for a in reg._parameter_matrices(samples,12)]
    pool=reg._sort(shortlisted+reg._optimize(extra,7,4))
    reg.set_scale(2)
    return affine_finish(reg,reg._sort(reg._schedule_measure(pool))[:1])


def pairreg2(skull,atlas,matrix):
    """Skull-based scale and skew at 2 mm, initialized by the brain fit."""
    reg=engine(skull,atlas,matrix)
    reg.set_scale(2)
    return affine_finish(reg,[(0.,np.eye(4))])


def fixscaleskew(brain,skull):
    origin=np.zeros(3)
    vec=fsl_parameters_from_affine(brain,origin)
    vec[6:]=fsl_parameters_from_affine(skull,origin)[6:]
    return fsl_affine_from_parameters(torch.from_numpy(vec),torch.from_numpy(origin)).numpy()


def pairreg3(brain,atlas,matrix):
    """Only the six rigid residual parameters can vary in pairreg3."""
    reg=engine(brain,atlas,matrix)
    reg.set_scale(2)
    identity=(0.,np.eye(4))
    candidates=reg._schedule_optimize([identity],6,4)
    reg.bound_guess=(1.,)
    for niter in (2,1):
        candidates=reg._schedule_optimize(candidates,6,niter)
    reg.set_scale(1)
    refined=reg._schedule_optimize(candidates+[identity],6,1)
    return reg._sort(refined)[0][1]@matrix


def load_tissue(path,anat):
    qc=json.loads(path.with_name("tissue_qc.json").read_text())
    tissue=json.loads(path.read_text())
    ensure(qc["fields"]==tissue and not qc["head_size_scaling"] and qc["units"]=="mm3",
           "Tissue QC mismatch")
    ensure(all((anat/k).is_file() and digest(anat/k)==h for k,h in qc["input_hashes"].items()),
           "Tissue maps from a different visit or processing version")
    ensure(set(tissue).issubset(set(TISSUES)) and all(math.isfinite(t) and t>0 for t in tissue.values()),
           "Expected unnormalised tissue fields")
    return tissue


def configure():
    ensure(torch.cuda.is_available(),"CUDA is required")
    torch.cuda.set_device(0)
    torch.backends.cuda.matmul.allow_tf32=True
    torch.backends.cudnn.allow_tf32=True
    torch.set_num_threads(2)
    torch.cuda.set_per_process_memory_fraction(min(.95,5.0e9/torch.cuda.get_device_properties(0).total_memory))


@torch.no_grad()
def run_skull(anat,assets,out,tissue=None):
    """Read pre-bias T1 and brain volumes from a single aligned FNIT visit."""
    anat,assets,out=map(Path,(anat,assets,out))
    ensure(out.resolve()!=anat.resolve(),"Use a distinct output directory")
    out.mkdir(parents=True,exist_ok=True)
    start=time.monotonic()
    configure()
    torch.cuda.reset_peak_memory_stats()
    stats={}
    def timed(name,op,*args):
        t=time.monotonic()
        result=op(*args)
        torch.cuda.synchronize()
        stats[name]=time.monotonic()-t
        print(name,round(stats[name],4),"s",flush=True)
        return result

    volumes=load_tissue(Path(tissue),anat) if tissue else {}
    head,brain=[nb.load(anat/key) for key in SOURCES]
    ensure(head.ndim==3 and brain.shape==head.shape and
           np.allclose(head.affine,brain.affine,atol=.001,rtol=0) and
           np.allclose(head.header.get_zooms(),1.,atol=.0001,rtol=0) and
           np.allclose(brain.header.get_zooms(),1.,atol=.0001,rtol=0),
           "Use the same full-brain 1 mm working grid for both inputs")
    ensure(np.isfinite(np.asarray(brain.dataobj)).all(),"Nonfinite pre-bias brain")
    brain_ref=load_atlas(assets,"brain")
    skull_ref=load_atlas(assets,"skull")
    hash_inputs={k:digest(anat/k) for k in SOURCES}
    skull,bet=timed("bet",skull_image,head)
    nb.save(skull,out/"brain_skull.nii.gz")
    first=timed("pairreg1",pairreg1,brain,brain_ref)
    second=timed("pairreg2",pairreg2,skull,skull_ref,first)
    fixed=timed("fixscaleskew",fixscaleskew,first,second)
    last=timed("pairreg3",pairreg3,brain,brain_ref,fixed)
    for name,matrix in zip(("pairreg1","pairreg2","fixed","pairreg3"),(first,second,fixed,last)):
        ensure(np.isfinite(matrix).all() and np.linalg.det(matrix[:3,:3])>0,
               "Invalid affine "+name)
        np.savetxt(out/(name+".mat"),matrix,fmt="%.14g")
    # The absolute QR diagonal gives the three scales of this orientation-preserving transform.
    scales=np.abs(np.linalg.qr(last[:3,:3])[1].diagonal())
    factor=float(scales.prod())
    determinant=float(np.linalg.det(second[:3,:3]))
    ensure(abs(factor-determinant)<1.e-5,"Skull scale changed during the rigid refinement")
    fields={"vscale":factor,"normalised_mm3":{k:v*factor for k,v in volumes.items()}}
    stats["total"]=time.monotonic()-start
    qc=dict(grid_mm=1.,cpu_auxiliary="icosphere topology, ordered scalar reductions, FLIRT orchestration and small affine algebra",method="FNIT 1 mm T1 BET skull search and three pairreg schedules",
            input_hashes=hash_inputs,template_sha256={k:v[1] for k,v in ATLAS.items()},
            source_sha256=digest(Path(__file__)),tissue_sha256=digest(Path(tissue)) if tissue else None,
            bet=bet,scales=scales.tolist(),skull_determinant=determinant,
            rigid_determinant_error=abs(determinant-factor),fields=fields,seconds=stats,
            peak_allocated_bytes=torch.cuda.max_memory_allocated(),
            peak_reserved_bytes=torch.cuda.max_memory_reserved(),device=torch.cuda.get_device_name(0))
    save(out/"skull_qc.json",qc)
    save(out/"skull.json",fields)
    print("Skull factor",factor,flush=True)
    return fields
