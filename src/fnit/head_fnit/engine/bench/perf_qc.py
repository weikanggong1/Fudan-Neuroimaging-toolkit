"""Review perfusion maps at MNI 1 mm and compare available matched reference images."""
from pathlib import Path
import argparse, json, csv
import torch, nibabel as nb
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from mni import arr,match,check,digest
from export import read
from summarize import table

def compare(work,reference,out):
    out.mkdir(exist_ok=True,parents=True)
    d=work/'mni/perf'
    series={x['label']:work/x['file'] for x in read(d/'manifest.json')['files']}
    meta=read(work/'perf/fit_qc.json')
    standard=nb.load(series['M0'])
    def data(p):
        im=nb.load(p)
        check(match(im,standard) and im.shape==(182,218,182),str(p))
        x=arr(im)
        check(x.isfinite().all(),str(p))
        return x
    mask=data(series['registrationSupport'])>.5
    valid=data(series['valid'])>.5
    support=mask
    paired=False
    rows=[]
    comparisons=[]
    if reference and (reference/'mni/asl').is_dir():
        def find(key):
            found=list((reference/'mni/asl').glob('*_desc-'+key+'_*.nii.gz'))
            check(len(found)<=1,key)
            return found[0] if found else None
        cov=find('ASLCoverage')
        if cov:
            check(cov.name.startswith(series['M0'].name.split('_space')[0]+'_space-'),'Subject mismatch')
            other=data(cov)>.5
            support=mask&other;paired=True
            rows.append(dict(label='coverage',fnit_voxels=int(mask.sum()),original_voxels=int(other.sum()),voxels=int(support.sum()),
                       dice=float(2*support.sum()/(mask.sum()+other.sum()))))
            comparisons=[('M0','ASLReference')]
            if meta['signal']=='vendor':
                comparisons+=[('meanDeltaM','ASLDeltaM01'),('scannerCBF','ASLVendorCBF')]
            else:
                for i,pld in enumerate(meta['pld_s']):
                    comparisons.append(('deltaMPLD'+str(round(pld*1000))+'ms',f'ASLDeltaM{i+1:02d}'))
    for key,other in comparisons:
        original=find(other)
        if not original:continue
        a=data(series[key])[support].double();b=data(original)[support].double()
        r=float(torch.corrcoef(torch.stack([a,b]))[0,1])
        rows.append(dict(label=key,voxels=a.numel(),r=r,mae=float((a-b).abs().mean()),bias=float((a-b).mean()),
                         rmse=float((a-b).square().mean().sqrt()),source=original.name,sha256=digest(original)))
        print(key,r,rows[-1]['mae'],flush=True)
    if paired:
        table(out/'asl_MNI1.csv',rows)
        print('common support',rows[0],flush=True)
    show=[('M0','Aligned M0','gray'),('meanDeltaM','Mean control minus label' if meta['signal']!='vendor' else 'Scanner subtraction','inferno')]
    if meta['signal']=='vendor':show.append(('scannerCBF','Scanner CBF image, stored units','magma'))
    else:
        s='conditional' if not meta['calibrated'] else 'verified'
        att='verified' if meta.get('att_verified',meta['calibrated']) else 'conditional'
        show.extend([(s+meta['signal'],'Relative perfusion, signal/s' if s=='conditional' else 'CBF, mL/100g/min','inferno'),
                     (att+'ATT',att+' ATT, s','viridis'),(s+'R2','R² on delay means','plasma'),(s+'Reliable','Strict fit mask','gray')])
    fig,axes=plt.subplots(len(show),1,figsize=(12,2.3*len(show)),layout='constrained',facecolor='#111923')
    for (k,label,cm),axis in zip(show,axes):
        v=data(series[k])
        area=mask if k in ['M0','meanDeltaM','scannerCBF'] else valid
        v[~area]=0
        hi=1. if k.endswith(('R2','Reliable')) else float(v[area].quantile(.99))
        slices=torch.cat([torch.rot90(v[...,i]) for i in (54,70,86,102,118)],1).cpu().numpy()
        graph=axis.imshow(slices,cmap=cm,vmin=0,vmax=hi,interpolation='nearest')
        axis.set_axis_off()
        axis.set_title(label,loc='left',fontsize=10,color='white')
        bar=fig.colorbar(graph,ax=axis,fraction=.02,pad=.012)
        bar.ax.tick_params(colors='white',labelsize=8)
    fig.suptitle('HEAD  /  FNIT    •    ASL    /    MNI152, 1 mm    /    '+('unverified calibration' if not meta['calibrated'] else 'calibrated'),color='white')
    fig.savefig(out/'asl_maps_MNI1.png',dpi=145);plt.close(fig)

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    for k in ('work','reference','out'):ap.add_argument('--'+k,type=Path,required=k!='reference')
    torch.set_num_threads(2)
    torch.cuda.set_per_process_memory_fraction(min(.95,4e9/torch.cuda.get_device_properties(0).total_memory))
    compare(**vars(ap.parse_args()))
