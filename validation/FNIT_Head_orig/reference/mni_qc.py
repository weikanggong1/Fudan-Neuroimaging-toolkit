"""Compare MNI maps at shared millimetre coordinates on their native export grids."""
from pathlib import Path
import argparse, csv, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import nibabel as nb

def main(out,qc):
    root=out/'mni'
    with (root/'voxelwise.tsv').open() as f:
        entries={r['label'].lower():r for r in csv.DictReader(f,delimiter='\t')}
        files={k:root/r['relative_path'] for k,r in entries.items()}
    unit=entries.get('qsm',{}).get('units','')
    qsm_title='QSM (ppb)' if unit=='ppb' else 'QSM (unverified)'
    show=[('T1w','T1w','gray',None),('T2w','T2w','gray',None),('FLAIR','FLAIR','gray',None),
          ('SWI','SWI','gray',None),('QSM',qsm_title,'gray',(-85,120)),
          ('T2star','T2* (ms)','viridis',(0.,70.)),('R2star','R2* (1/s)','magma',(0.,75.)),
          ('ASLReference','ASL reference','gray',None),('ASLDeltaM01','ASL difference 1','magma',None),
          ('ASLCBF','CBF','magma',None),('ASLATT','ATT','viridis',None),
          ('dwiB0','Diffusion b0','gray',None),('dwiFA','FA','magma',(0.,.8)),
          ('noddiICVF','ICVF','viridis',(0.,1.)),('MeanBOLD','Mean resting BOLD','gray',None)]
    rows=[s for s in show if s[0].lower() in files]
    if not rows:raise ValueError('No MNI maps')
    fg='#eef4ff';bg='#101b28';muted='#9dc0d1';zs=[-18,0,12,30,54]
    fig=plt.figure(figsize=(11.5,len(rows)*1.81+1.15),facecolor=bg,layout='constrained')
    axes=fig.subplots(len(rows),len(zs)+1,width_ratios=[1.26,1,1,1,1,1],squeeze=False)
    fig.suptitle('HEAD    /    MNI152    •    Voxelwise alignment     ',fontsize=16,weight='bold',color=fg)
    for i,(label,title,cm,limits) in enumerate(rows):
        im=nb.load(files[label.lower()])
        data=im.get_fdata(dtype=np.float32)
        mm=int(im.header.get_zooms()[0])
        fsl=Path(os.environ['FSLDIR'])/'data/standard'
        atlas=nb.load(fsl/f'MNI152_T1_{mm}mm_brain_mask.nii.gz').get_fdata(dtype=np.float32)
        if limits is None:limits=np.percentile(data[(data>0)&(atlas>0)],[.5,99.7])
        ax=axes[i,0]
        ax.axis('off')
        ax.text(.02,.58,title,size=11,weight='bold',color=fg)
        ax.text(.02,.4,f'{mm} mm   |   '+ ' × '.join(map(str,im.shape)),size=9,color=muted)
        for j,z in enumerate(zs,1):
            k=int((z+72)/mm)
            ax=axes[i,j]
            ax.set_facecolor(bg);ax.set_axis_off()
            ax.imshow(np.fliplr(data[:,:,k].T),cmap=cm,origin='lower',vmin=limits[0],vmax=limits[1])
            ax.contour(np.fliplr(atlas[:,:,k].T),[.5],colors=['#51e6ce'],linewidths=.5,alpha=.8)
            if i==0:
                ax.set_title(f'z = {z} mm',size=10,color=muted)
                ax.text(.01,.89,'L',size=9,transform=ax.transAxes,color=fg)
                ax.text(.93,.89,'R',size=9,transform=ax.transAxes,color=fg)
            ax.set_xlim(9/mm,171/mm)
            ax.set_ylim(11/mm,201/mm)
    fig.supxlabel('Mint outline   /   FSL MNI152 brain mask at each image resolution       •       Left is on image left',size=10,color=muted)
    qc.mkdir(exist_ok=True,parents=True)
    fig.savefig(qc/'mni_alignment.png',dpi=120)
    plt.close(fig)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ['out','qc']:p.add_argument('--'+k,required=True,type=Path)
    a=p.parse_args()
    main(a.out,a.qc)
