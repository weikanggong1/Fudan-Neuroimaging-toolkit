"""Resting SBRef to anatomy residual alignment and QC."""
import measurement_schema as ms
from pathlib import Path
import argparse,time
import torch, nibabel as nb
from anat import get_tensor, dump
from anat_extended import measurecost1
from export import read

def run(out,anat):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    start=time.perf_counter()
    ref=nb.load(anat/'T1_brain.nii.gz')
    wm=get_tensor(nb.load(anat/'wmseg.nii.gz'))>.5
    mask=nb.load(anat/'T1_mask.nii.gz')
    src=nb.load(out/'func2t1.nii.gz')
    if not (ref.shape==src.shape and torch.allclose(torch.tensor(ref.affine),torch.tensor(src.affine),atol=.001)):
        raise ValueError('SBRef to anatomy mismatch')
    cost=measurecost1(src,ref,mask)
    x,y,m=get_tensor(src),get_tensor(ref),get_tensor(mask)>.5
    z=int(torch.where(m)[2].float().mean())
    fig,axes=plt.subplots(2,4,figsize=(12,6),layout='constrained',facecolor='#101920')
    for i,(v,t) in enumerate([(y,'T1w'),(x,'Corrected SBRef')]):
        top=float(torch.quantile(v[m],.99))
        for j,k in enumerate([z-28,z-12,z+6,z+24]):
            ax=axes[i,j]
            ax.imshow(torch.where(m[:,:,k],v[:,:,k],torch.nan).T.cpu().numpy(),origin='lower',vmin=0,vmax=top,cmap='gray')
            ax.contour(wm[:,:,k].T.cpu().numpy(),[.5],linewidths=.38,colors='#ffbb5d')
            ax.set_title(f'{t}   z={k}',color='white',fontsize=11)
            ax.set_axis_off()
    fig.savefig(out/'alignment.png',dpi=120);plt.close(fig)
    summary={ms.key(856):float(cost),'brain_coverage':float((m&(x>0)).sum()/m.sum()),
             'seconds':time.perf_counter()-start,'peak_bytes':torch.cuda.max_memory_allocated()}
    vals=read(out/'idps.json')
    summary['echo_time_ms']=vals.pop('echo_time_ms',None)
    vals[ms.key(856)]=float(cost)
    dump(out/'alignment_qc.json',summary)
    dump(out/'idps.json',vals)
    print(summary)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ['out','anat']:p.add_argument('--'+k,type=Path,required=True)
    a=p.parse_args()
    torch.cuda.set_per_process_memory_fraction(min(.95,6.e9/torch.cuda.get_device_properties(0).total_memory))
    torch.backends.cuda.matmul.allow_tf32=True
    torch.backends.cudnn.allow_tf32=True
    run(a.out,a.anat)
