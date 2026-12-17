"""Compare two RAS conversions from identical frozen FNIRT coefficients.

The manifest has one row per T1. Only relative, LAS, unit-mm target grids
are accepted for this matched-coefficient validation.
"""
from __future__ import annotations
import argparse,csv,hashlib,json,time
from pathlib import Path

import nibabel as nb
import numpy as np
import torch

from fnit.fnirt._cuda import available
from fnit.fnirt.io import load_fsl_coefficients
from fnit.fnirt.registration import (
    _radiological_grid,_pull_ras_from_voxels,_fsl_displacement_coordinates,_coordinate_grid,
)
from fnit.fnirt.spline import expand_coefficients,spline_bases
from fnit._world_resampling import resample_world_image


def digest(path):
    h=hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda:stream.read(1<<20),b""):
            h.update(chunk)
    return h.hexdigest()


def previous(points,moving,fixed):
    """Frozen FP32 einsum used in the previous output conversion."""
    axes=tuple(torch.arange(n,device=points.device,dtype=points.dtype) for n in points.shape[1:])
    reference=torch.as_tensor(np.array(fixed,dtype=np.float32,copy=True),device=points.device)
    source=torch.as_tensor(np.array(moving,dtype=np.float32,copy=True),device=points.device)
    target=_coordinate_grid(reference,axes)
    mapped=(torch.einsum("ij,jxyz->ixyz",source[:3,:3],points)+source[:3,3,None,None,None])
    return (mapped-target).movedim(0,-1)


def replay(source,target,coefficients,device):
    _,moving,_=_radiological_grid(np.empty((source.shape[0],0,0)),source.affine)
    fixed=target.affine
    if not np.allclose(fixed[:3,:3],np.diag([-1.,1.,1.]),atol=1e-6,rtol=0):
        raise ValueError("This benchmark uses 1 mm LAS reference grids")
    parsed=load_fsl_coefficients(coefficients)
    if tuple(parsed.field_shape)!=target.shape or parsed.field_voxel_sizes!=(1.,1.,1.):
        raise ValueError("Wrong coefficient lattice")
    bases=spline_bases(parsed.field_shape,parsed.knot_spacing,parsed.field_voxel_sizes,
                       device=device,dtype=torch.float64)
    parameters=torch.as_tensor(parsed.coefficients,dtype=torch.float64,device=device).movedim(-1,0)
    field=expand_coefficients(parameters,bases).float()
    affine=torch.as_tensor(parsed.affine_forward,device=device,dtype=torch.float64)
    mm_to_vox=torch.diag(torch.tensor([1./v for v in source.header.get_zooms()[:3]]+[1.],
                                     device=device,dtype=torch.float32))
    return _fsl_displacement_coordinates(field,torch.linalg.inv(affine),mm_to_vox),moving,fixed


def measure(functions,args,repetitions):
    for fn in functions:
        fn(*args)
    torch.cuda.synchronize()
    result=[[],[]]
    for ix in (0,1,1,0,1,0,0,1):
        torch.cuda.synchronize()
        tic=time.perf_counter_ns()
        for _ in range(repetitions):
            functions[ix](*args)
        torch.cuda.synchronize()
        result[ix].append((time.perf_counter_ns()-tic)*1e-6/repetitions)
    return [float(np.median(values)) for values in result]


def quality(pull,mask,truth,owned,exact):
    measured=pull[mask].double()
    result={}
    for label,reference in (("numeric",exact),("dense",owned),("external",truth)):
        error=(measured-reference).norm(dim=1)
        result.update({label+"_mean_mm":float(error.mean()),label+"_p95_mm":float(torch.quantile(error,.95)),
                       label+"_max_mm":float(error.max())})
    # LAS 1 mm. Left-multiplying RAS offsets by inverse(target linear)
    # gives the same determinant as the derivative in world coordinates.
    radiological=pull.double()
    radiological[...,0].neg_()
    dx,dy,dz=torch.gradient(radiological,dim=(0,1,2),edge_order=1)
    dx[...,0]+=1
    dy[...,1]+=1
    dz[...,2]+=1
    det=(torch.linalg.cross(dx,dy,dim=-1)*dz).sum(-1)
    result.update(negative_global=int((det<=0).sum()),negative_in_mask=int((det[mask]<=0).sum()),
                  jac_min=float(det.min()),jac_brain_min=float(det[mask].min()))
    return result


def resample(source,target,pull,device):
    displacement=nb.Nifti1Image(pull.detach().cpu().numpy(),target.affine)
    return resample_world_image(source,target,np.eye(4),pre_affine_pull_ras=displacement,
                                device=device,interpolation="spline",boundary="periodic")


def corr(a,b):
    x,y=a-a.mean(),b-b.mean()
    return float((x*y).sum()/(x.norm()*y.norm()))


@torch.no_grad()
def assess(files,device,repetitions,order):
    def load(key):
        return nb.load(files[key])
    source,target=load("source"),load("reference")
    if any(im.ndim!=3 for im in (source,target)):
        raise ValueError("3D T1 and reference required")
    def tensor(key,vector=False):
        obj=load(key)
        if obj.shape!=target.shape+((3,) if vector else ()) or not np.allclose(obj.affine,target.affine):
            raise ValueError(key+" is not on target grid")
        return torch.as_tensor(np.asarray(obj.dataobj,dtype=np.float32),device=device)
    mask=tensor("mask")>.5
    if not mask.any():
        raise ValueError("Empty brain mask")
    torch.cuda.reset_peak_memory_stats()
    args=replay(source,target,files["coefficients"],device)
    pts,moving,fixed=args
    functions=[previous,_pull_ras_from_voxels]
    elapsed=measure(functions,args,repetitions)
    pulls=[method(*args) for method in functions]
    # Freeze the candidate outputs before opening any external validation images.
    moved=[None,None]
    interpolation=[None,None]
    for index in (order%2,1-order%2):
        torch.cuda.synchronize()
        tic=time.perf_counter()
        moved[index]=resample(source,target,pulls[index],device)
        torch.cuda.synchronize()
        interpolation[index]=time.perf_counter()-tic
    assert torch.backends.cuda.matmul.allow_tf32
    indices=mask.nonzero().double()
    arrays=[torch.as_tensor(m,dtype=torch.float64,device=device) for m in (moving,fixed)]
    world=indices@arrays[1][:3,:3].T+arrays[1][:3,3]
    def transform(coords):
        return coords@arrays[0][:3,:3].T+arrays[0][:3,3]-world
    def decode(key):
        zoom=torch.as_tensor(source.header.get_zooms()[:3],device=device,dtype=torch.float64)
        return transform((indices+tensor(key,True)[mask])/zoom)
    truth,owned=decode("fsl_warp"),decode("dense")
    exact=transform(pts.movedim(0,-1)[mask].double())
    saved=tensor("saved_pull",True)[mask].double()
    original=tensor("fsl_moved")[mask].double()
    results={}
    for index,label in enumerate(("before","after")):
        data=quality(pulls[index],mask,truth,owned,exact)
        values=torch.as_tensor(np.asarray(moved[index].dataobj,dtype=np.float32),device=device)[mask].double()
        delta=values-original
        data.update(ms=elapsed[index],resample_s=interpolation[index],image_r=corr(values,original),
                    image_mae=float(delta.abs().mean()),image_rmse=float(delta.square().mean().sqrt()))
        results[label]=data
    results["old_replay_mae_mm"]=float((pulls[0][mask].double()-saved).norm(dim=1).mean())
    results["n_voxels"]=int(mask.sum())
    results["peak_bytes"]=int(torch.cuda.max_memory_allocated())
    results["coefficient_sha"]=digest(files["coefficients"])
    return results


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--manifest",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--repetitions",type=int,default=12)
    args=parser.parse_args()
    if args.repetitions<1:raise ValueError("positive repetitions required")
    device=torch.device("cuda:0")
    torch.cuda.set_device(device)
    torch.cuda.set_per_process_memory_fraction(min(.95,11.7e9/torch.cuda.get_device_properties(device).total_memory),device)
    torch.backends.cuda.matmul.allow_tf32=True
    torch.backends.cudnn.allow_tf32=True
    torch.set_num_threads(2)
    if not available(device):raise RuntimeError("This GPU benchmark requires the FNIRT NVRTC path")
    with args.manifest.open(encoding="utf-8",newline="") as stream:
        rows=list(csv.DictReader(stream,delimiter="\t"))
    if not rows:raise ValueError("Empty manifest")
    args.out.mkdir(parents=True,exist_ok=True)
    cases=[]
    for i,item in enumerate(rows):
        files={k:args.manifest.parent/v for k,v in item.items()}
        info=assess(files,device,args.repetitions,i)
        print(i+1,info,flush=True)
        cases.append(info)
        (args.out/"cases.json").write_text(json.dumps(cases,indent=2,allow_nan=False)+"\n")
        torch.cuda.empty_cache()
    summary=dict(n=len(cases),torch_version=str(torch.__version__),device=torch.cuda.get_device_name(device),
                 peak_GB=max(case["peak_bytes"] for case in cases)/1e9,
                 voxels_per_case=[c["n_voxels"] for c in cases],
                 old_replay_mae_mm=float(np.mean([c["old_replay_mae_mm"] for c in cases])))
    for key in cases[0]["before"]:
        pair=np.array([[c[k][key] for k in ("before","after")] for c in cases])
        sign=1 if key in ("jac_min","jac_brain_min","image_r") else -1
        summary[key]=dict(before=float(pair[:,0].mean()),after=float(pair[:,1].mean()),
                          pre_max=float(pair[:,0].max()),post_max=float(pair[:,1].max()),
                          pre_min=float(pair[:,0].min()),post_min=float(pair[:,1].min()),
                          better=int((sign*(pair[:,1]-pair[:,0])>0).sum()))
    (args.out/"summary.json").write_text(json.dumps(summary,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":main()
