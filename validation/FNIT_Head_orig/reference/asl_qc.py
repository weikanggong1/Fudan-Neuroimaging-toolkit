"""Brain-only ASL registration overlay and signed signal by delay in native T1 space."""
import argparse
import os
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import nibabel as nb
import numpy as np

from mni_asl import nii, check_grid, read_json, save_json, require, sha


def assess(out, qc):
    out=Path(out).resolve()
    qc=Path(qc)
    qc.mkdir(parents=True,exist_ok=True)
    reg=out/'asl_reg'
    meta=read_json(reg/'qc.json')
    require(meta.get('pass') is True,'ASL registration was not accepted')
    require(meta['input_sha256']['qc.json']==sha(out/'asl/qc.json'),
            'Native ASL metadata changed. Review registration and PLDs before plotting.')
    native=read_json(out/'asl/qc.json')
    scanner=native.get('mode')=='scanner'
    delays=meta['pld_s']
    ref=nb.load(nii(out/'anat','T1_brain'))
    require(ref.ndim==3,'Expected 3D T1 brain')
    def image(path,series=False):
        obj=nb.load(path)
        check_grid(obj,ref,path.name)
        obj=nb.as_closest_canonical(obj)
        data=obj.get_fdata(dtype=np.float32,caching='unchanged')
        require(np.isfinite(data).all(),path.name)
        if series:
            if data.ndim==3:
                data=data[...,None]
            require(data.ndim==4 and data.shape[-1]==len(delays),'Mismatch between ASL volumes and PLDs')
        else:
            require(data.ndim==3,'Expected 3D '+path.name)
        return data

    t1=image(nii(out/'anat','T1_brain'))
    mask=image(nii(out/'anat','T1_mask'))>.5
    asl=image(nii(reg,'reference_to_T1'))
    asl_mask=image(nii(reg,'mask_to_T1'))>.5
    valid=image(nii(reg,'valid_brain_to_T1'))>.5
    require(valid.any() and np.array_equal(valid,asl_mask & mask),'ASL/T1 coverage changed')
    require(int(valid.sum())==meta['valid_t1_voxels'],'ASL/T1 QC count changed')
    delta=image(nii(reg,'deltam_to_T1'),True)
    report=dict(reference_type=meta['reference_type'],selected=meta['selected'],
                signal=native.get('signal','delta-M in input units'),
                candidates=meta['candidates'],warnings=meta['warnings'],delays=[],
                t1_intersection_voxels=int(valid.sum()),quantitative=meta['quantitative'])
    for i,d in enumerate(delays):
        x=delta[...,i][valid]
        report['delays'].append(dict(volume_index=i,pld_s=d,median=float(np.median(x)),
                  mean=float(x.mean(dtype=np.float64)),negative_fraction=float((x<0).mean()),
                  nonzero_fraction=float((x!=0).mean()),p05=float(np.percentile(x,5)),
                  p95=float(np.percentile(x,95))))
    # Slice positions are chosen from shared coverage, never the full head.
    counts=valid.sum(axis=(0,1))
    slices=np.searchsorted(np.cumsum(counts),counts.sum()*np.array([.10,.29,.5,.71,.9]))
    report['canonical_slice_indices']=slices.tolist()
    t1[~mask]=0
    asl[~valid]=0
    delta[~valid,:]=0
    def limits(values):
        lo,hi=np.percentile(values,[.5,99.5])
        return (float(lo),float(hi)) if hi>lo else (float(lo)-1.,float(hi)+1.)
    dlim=float(np.percentile(np.abs(delta[valid,:]),99))
    if dlim<=0:
        dlim=float(np.max(np.abs(delta))) or 1.
    kind={'M0':'M0','control':'Control mean','verified':'Verified ASL'}[meta['reference_type']]
    rows=[('T1 brain','ASL footprint',t1,mask,'gray',limits(t1[mask])),
          (kind,'Registered reference',asl,valid,'gray',limits(asl[valid]))]
    for i,d in enumerate(delays):
        delay='PLD unknown' if d is None else 'PLD %g s'%d
        title='ASL subtraction' if scanner and len(delays)==1 else 'ΔM %02d'%(i+1)
        rows.append((title,delay,delta[...,i],valid,'RdBu_r',(-dlim,dlim)))
    for key,title,unit in [('perfusion','Perfusion','Relative intensity'),
                           ('vendor_cbf','Vendor ASLcbf','Units unverified'),
                           ('cbf','CBF','mL/100g/min'),('att','ATT','s')]:
        if key not in meta['images']:
            continue
        values=image(nii(reg,key+'_to_T1'))
        values[~valid]=0
        lim=limits(values[valid])
        cmap='viridis'
        if key=='perfusion':
            bound=max(abs(lim[0]),abs(lim[1]))
            lim=(-bound,bound)
            cmap='RdBu_r'
        rows.append((title,unit,values,valid,cmap,lim))
    spacing=nb.as_closest_canonical(ref).header.get_zooms()[:3]
    aspect=float(spacing[1]/spacing[0])
    xy=[np.flatnonzero(np.any(mask,axis=d)) for d in [(1,2),(0,2)]]
    box=[(int(v[0])-4,int(v[-1])+4) for v in xy]
    white='#eef4fb'
    muted='#abc0d4'
    mint='#57dccc'
    amber='#ffd270'
    base='#0b1624'
    fig=plt.figure(figsize=(13,1.86*len(rows)+1.35),facecolor=base)
    grid=fig.add_gridspec(len(rows),7,left=.025,right=.946,bottom=.56/fig.get_figheight(),
            top=1-.94/fig.get_figheight(),wspace=.08,hspace=.075,
            width_ratios=(1.45,1,1,1,1,1,.065))
    q=meta['selected']
    fig.text(.027,1-.29/fig.get_figheight(),'ASL registration and perfusion in T1 space',
             color=white,fontsize=16,weight='bold')
    fig.text(.027,1-.57/fig.get_figheight(),
             f"{meta['chosen']}    |    Dice {q['dice']:.3f}    |    T1 coverage {q['t1_coverage']:.1%}"
             f"    |    Correction {q['center_shift_mm']:.1f} mm, {q['rotation_deg']:.1f}°",
             color=muted,fontsize=11)
    for i,(title,detail,data,support,cmap,lim) in enumerate(rows):
        lab=fig.add_subplot(grid[i,0])
        lab.set_axis_off()
        lab.text(.01,.56,title,color=white,weight='bold',fontsize=11,transform=lab.transAxes)
        lab.text(.01,.38,detail,color=muted,fontsize=9.5,transform=lab.transAxes)
        for j,k in enumerate(slices):
            ax=fig.add_subplot(grid[i,j+1])
            ax.set_axis_off()
            plane=np.ma.masked_where(~support[:,:,k].T,data[:,:,k].T)
            ax.imshow(np.zeros_like(data[:,:,k].T),origin='lower',cmap='gray',aspect=aspect)
            art=ax.imshow(plane,origin='lower',aspect=aspect,cmap=cmap,
                          vmin=lim[0],vmax=lim[1],interpolation='nearest')
            ax.contour(mask[:,:,k].T,[.5],colors=[mint],linewidths=.55)
            if i<2:
                ax.contour(asl_mask[:,:,k].T,[.5],colors=[amber],linewidths=.7)
            ax.set_xlim(*box[0])
            ax.set_ylim(*box[1])
            if i==0:
                ax.set_title(f'Slice {k}',fontsize=9.5,color=white,pad=3)
                ax.text(.02,.90,'L',color=white,transform=ax.transAxes,fontsize=8)
        bar=fig.colorbar(art,cax=fig.add_subplot(grid[i,6]),ticks=[lim[0],np.mean(lim),lim[1]],format='%.3g')
        bar.outline.set_visible(False)
        bar.ax.tick_params(labelsize=7,colors=muted,length=2)
    fig.text(.026,.22/fig.get_figheight(),'Mint • T1 mask     Gold • ASL mask     ΔM • signed uncalibrated intensity with a shared scale across delays',
             color=muted,fontsize=9.5)
    fig.savefig(qc/'asl_qc.png',dpi=135,facecolor=base)
    plt.close(fig)
    save_json(qc/'asl_qc.json',report)
    print('ASL QC',len(delays),'delay maps',q['dice'],flush=True)


if __name__=='__main__':
    os.umask(0o077)
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',required=True,type=Path)
    p.add_argument('--qc',required=True,type=Path)
    args=p.parse_args()
    assess(args.out,args.qc)
