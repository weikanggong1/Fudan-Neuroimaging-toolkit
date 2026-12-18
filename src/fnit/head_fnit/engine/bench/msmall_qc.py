"""Independent checks of an existing registered series. Only derived QC goes to --out."""
import argparse
import json
from pathlib import Path
import numpy as np
import nibabel as nb
import torch
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt, colors
from matplotlib.collections import PolyCollection
from bip_msmall_runtime import write
from func import check, D
from func_surface import geometry


def draw(ax,xyz,faces,y,hemi,cmap,vmin,vmax):
    faces = faces.cpu().numpy()
    xyz,y = xyz.cpu().numpy(),y.cpu().numpy()
    sign = 1 if hemi=="R" else -1
    triangles = xyz[faces]
    depth = sign*triangles[...,0].mean(1)
    zorder = np.argsort(depth)
    plane = triangles[zorder][...,[1,2]].copy()
    plane[...,0] *= -sign
    colormap = matplotlib.colormaps[cmap].copy()
    colormap.set_bad("#c6cbd3")
    collection=PolyCollection(plane,cmap=colormap,norm=colors.Normalize(vmin,vmax),linewidths=0,
                              antialiased=False,edgecolors="none",rasterized=True)
    collection.set_array(np.ma.masked_invalid(y[faces].mean(1)[zorder]))
    ax.add_collection(collection)
    ax.set_aspect('equal')
    ax.autoscale()
    ax.set_axis_off()
    return collection


@torch.no_grad()
def check_head(msmall,func,out):
    out.mkdir(exist_ok=True,parents=True)
    torch.cuda.set_per_process_memory_fraction(min(.9, 1.7e9/torch.cuda.get_device_properties(0).total_memory))
    torch.backends.cuda.matmul.allow_tf32=True
    x = nb.load(func/"surface/rest.91k.dtseries.nii")
    y = nb.load(msmall/"surface/rest.91k.dtseries.nii")
    check(x.shape==y.shape and x.header.get_axis(1)==y.header.get_axis(1)
          and x.header.get_axis(0)==y.header.get_axis(0),"Mixed grid, frames or TR")
    axis=x.header.get_axis(1)
    reference = torch.as_tensor(x.get_fdata(dtype=np.float32).T,device=D)
    moved = torch.as_tensor(y.get_fdata(dtype=np.float32).T,device=D)
    subcortex=torch.as_tensor(axis.volume_mask,device=D)
    check(torch.equal(reference[subcortex],moved[subcortex]),"Altered subcortical signal")
    del subcortex
    report=dict(frames=x.shape[0],grayordinates=x.shape[1],subcortical_unchanged=int(axis.volume_mask.sum()),
        note="Surface time correlation measures the effect of registration relative to the legacy FS bridge. No external gold standard.")
    fig,axes=plt.subplots(2,3,figsize=(11.7,5.8),layout="constrained")
    contrast=json.loads((msmall/'L.ratio.json').read_text())['contrast']
    titles=[f"T1w / {contrast} in native cortex" ,"Displacement on r=100 sphere","Time-course r vs. FS bridge"]
    for ax,title in zip(axes[0],titles):
        ax.set_title(title,fontsize=11,color="#23374e")
    for i,h in enumerate("LR"):
        name = "CIFTI_STRUCTURE_CORTEX_"+("LEFT" if h=="L" else "RIGHT")
        cortex = axis.name==name
        vertex=torch.as_tensor(axis.vertex[cortex].astype(np.int64),device=D)
        local=torch.as_tensor(cortex,device=D)
        a,b=reference[local],moved[local]
        a-=a.mean(1,keepdim=True)
        b-=b.mean(1,keepdim=True)
        norm=a.norm(dim=1)*b.norm(dim=1)
        valid=norm>0
        r=(a[valid]*b[valid]).sum(1)/norm[valid]
        whole=r.new_full((32492,),torch.nan)
        whole[vertex[valid]]=r
        sr = msmall/"surface/native"
        old,f1=geometry(msmall/f"MSMSulc/solver/{h}.sphere.MSMSulc.native.surf.gii")
        new,f2=geometry(sr/f"{h}.sphere.MSMAll_DeDrift.native.surf.gii")
        mid,f3=geometry(func/f"surface/native/{h}.mid.surf.gii")
        low,tri=geometry(msmall/f"surface/fsLR32k/{h}.mid.surf.gii")
        check(torch.equal(f1,f2) and torch.equal(f2,f3),"Changed native topology")
        triangles=new[f2]
        signed=(torch.linalg.cross(triangles[:,1]-triangles[:,0],triangles[:,2]-triangles[:,0])*triangles[:,0]).sum(1)
        folds=int(torch.minimum((signed<=0).sum(),(signed>=0).sum()))
        check(folds==0,"Remaining surface fold")
        dist=(old-new).norm(dim=1)
        ratio=torch.as_tensor(nb.load(msmall/f"{h}.T1w_div_{contrast}.shape.gii").darrays[0].data,device=D)
        ratio=torch.where(ratio>0,ratio,torch.nan)
        lo,hi=torch.quantile(ratio[ratio.isfinite()],ratio.new_tensor([.03,.97])).tolist()
        report[h]=dict(cortical=int(local.sum()), non_constant=int(valid.sum()), final_folds=folds,
                chord_mean=float(dist.mean()),chord_p95=float(torch.quantile(dist,.95)),chord_max=float(dist.max()),
                temporal_r_median=float(r.median()),temporal_r_mean=float(r.mean()))
        for j,params in enumerate([(mid,f3,ratio,"viridis",lo,hi),(mid,f3,dist,"magma",0,25),
                                   (low,tri,whole,"coolwarm",0,1)]):
            geom,fac,val,cm,left,right=params
            color=draw(axes[i,j],geom,fac,val,h,cm,left,right)
            fig.colorbar(color,ax=axes[i,j],shrink=.66,pad=.01,aspect=18)
        axes[i,0].text(.01,.93,h,transform=axes[i,0].transAxes,
                        fontweight="bold",fontsize=14,color="#1e3650")
    fig.suptitle("HEAD   |   Individual MSMAll registration    •    %d frames" % x.shape[0],fontsize=14)
    fig.savefig(out/"cortical_qc.png",dpi=185)
    plt.close(fig)
    report["peak_allocated_gb"]=torch.cuda.max_memory_allocated()/1e9
    write(out/"cortical_qc.json",report)
    print(json.dumps(report),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("msmall","func","out"):
        p.add_argument("--"+key,type=Path,required=True)
    args=p.parse_args()
    check_head(args.msmall,args.func,args.out)
