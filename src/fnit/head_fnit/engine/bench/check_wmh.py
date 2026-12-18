"""Inspect BIANCA sensitivity within the native inclusion mask on the same scans."""
import torch,os,json,sys,csv,nibabel as nb,numpy as np
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from summarize import table
def check(anat,out):
    out.mkdir(parents=True,exist_ok=True)
    def x(label):
        return torch.as_tensor(np.ascontiguousarray(nb.load(anat/(label+'.nii.gz')).dataobj,dtype=np.float32),device='cuda')
    t=x('T1_brain');mask=x('T1_mask')>.5;f=x('FLAIR_brain');inc=x('T1_bianca_mask')>.5
    w=x('T1_brain_pve_2');p=x('bianca_probability')
    pred=x('WMH_mask')>.5
    assert torch.equal(pred,(p>=.8)&inc)
    records=[]
    for k in [.5,.7,.8,.85,.9,.95,.975,1.]:
        m=inc&(p>=k)
        records.append(dict(threshold=k,voxels=int(m.sum()),fraction_inclusion=float(m.sum()/inc.sum()),
                            fraction_brain=float(m.sum()/mask.sum()),wm_pve_median=float(w[m].median()) if m.any() else None))
    table(out/'wmh_thresholds.csv',records)
    records=[]
    for label,m in [('brain',mask),('included',inc),('WMH',pred),('remaining',inc&~pred)]:
        for key,v in [('T1w',t),('FLAIR',f),('WM_PVE',w)]:
            z=v[m]
            if not len(z):continue
            records.append(dict(region=label,measure=key,n=len(z),mean=float(z.mean()),sd=float(z.std()),median=float(z.median())))
    table(out/'wmh_signal.csv',records)
    fig,axes=plt.subplots(3,5,figsize=(14,8),layout='constrained',facecolor='#151e26')
    centroid=int(torch.where(mask)[2].float().mean())
    for j,k in enumerate(range(centroid-32,centroid+48,16)):
        for i,(label,v) in enumerate([('T1w',t),('FLAIR',f),('BIANCA',f)]):
            a=axes[i,j]
            a.imshow(v[:,:,k].T.cpu().numpy(),origin='lower',vmin=0,vmax=float(v[mask].quantile(.999)),cmap='gray')
            if i==2:
                a.contour(inc[:,:,k].T.cpu().numpy(),levels=[.5],linewidths=.25,colors='#52c3ed')
                a.imshow(torch.where(pred[:,:,k],1.,torch.nan).T.cpu().numpy(),origin='lower',vmin=0,vmax=1,cmap='autumn_r',alpha=.65)
            a.set_title(f'{label}    z={k}',color='white',fontsize=10)
            a.set_axis_off()
    fig.savefig(out/'wmh_native.png',dpi=128);plt.close(fig)
if __name__=='__main__':
    torch.cuda.set_per_process_memory_fraction(.045)
    check(Path(sys.argv[1])/'anat',Path(sys.argv[2]))

