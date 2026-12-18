"""FNIT internal validation of zero-referenced QSM, in ppb."""
import torch,numpy as np,nibabel as nb, argparse
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pathlib import Path
from mni import arr,check,digest
from export import read
from summarize import table
from qsm_csf import centre

def check_csf(work,out):
    out.mkdir(exist_ok=True,parents=True)
    g=work/'gre'
    d=read(g/'qsm_reference.json')
    from qsm_units import check_reference
    check_reference(g,d)
    def readvol(key):return arr(nb.load(g/(key+'.nii.gz')))
    x=readvol('QSM_vendor');y=readvol('QSM_csf')
    mask=readvol('QSM_reference_mask_to_T1')>.5
    valid=readvol('QSM_support_mask')>.5
    raw_t1=readvol('QSM_raw_spline_to_T1')
    check(int(mask.sum())==d['reference_voxels'] and (raw_t1[mask]!=0).all(),'CSF support')
    raw,_=centre(raw_t1[mask])
    zero,_=centre(raw_t1[mask].double()-raw)
    error=(x[valid].double()-y[valid].double()-float(raw)).abs().max()
    check(abs(float(zero))<1e-4 and abs(float(raw)-d['offset'])<1e-5 and float(error)<.002 and (y[~valid]==0).all(),'CSF subtraction failed')
    fields=read(g/'idps.json')
    rows=[]
    for k,values in d['fields'].items():
        check(values['after']==fields[k] and values['before'] is not None,k)
        rows.append(dict(field_id=k,**values,offset=d['offset'],units='ppb'))
    check(len(rows)==16,'Expected 16 regions')
    table(out/'qsm_csf.csv',rows)
    print('CSF',len(rows),d['reference_voxels'],float(raw),float(zero),float(error),max(abs(v['interpolation_difference']) for v in rows),flush=True)
    x,y=raw_t1,readvol('QSM_csf_to_T1')
    k=int(mask.sum((0,1)).argmax())
    fig,axes=plt.subplots(1,3,figsize=(12,4.2),layout='constrained')
    for a,z,label in zip(axes,[x,y],['Vendor map (ppb)','CSF-referenced map (ppb)']):
        a.imshow(z[:,:,k].T.flip(0).cpu().numpy(),cmap='gray',vmin=-110,vmax=160)
        a.contour(mask[:,:,k].T.flip(0).cpu().numpy(),levels=[.5],colors=['#FFAA31'],linewidths=.8)
        a.set_axis_off();a.set_title(label)
    ax=axes[2]
    for v,label,c in zip((x,y),('Original','Referenced'),('#778397','#087F71')):
        ax.hist(v[mask].cpu().numpy(),bins=60,range=(-110,160),density=True,histtype='step',lw=1.6,label=label,color=c)
    ax.axvline(0,ls=':',color='black');ax.axvline(float(raw),ls='--',color='#C6720C')
    ax.set_xlabel('QSM (ppb)');ax.set_title('Lateral ventricles');ax.legend(frameon=False)
    fig.suptitle('QSM    /    CSF reference %.3f ppb    /    %d voxels    /    slice %d'%(float(raw),int(mask.sum()),k))
    fig.savefig(out/'qsm_csf.png',dpi=150);plt.close(fig)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    for key in ('work','out'):parser.add_argument('--'+key,type=Path,required=True)
    torch.set_num_threads(2)
    torch.cuda.set_per_process_memory_fraction(min(.95,6e9/torch.cuda.get_device_properties(0).total_memory))
    check_csf(**vars(parser.parse_args()))
