"""Isolated TOF/T1 visual check and strict acquired FoV in T1 using RAS geometry."""
from pathlib import Path
from argparse import ArgumentParser
import json,numpy as np,nibabel as nib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from reference import axes,sha


def support(shape,src_shape,pull):
    ijk=np.ogrid[tuple(slice(0,n) for n in shape)]
    inside=np.ones(shape,bool)
    for coeff,n in zip(pull[:3],src_shape):
        c=coeff[3]+sum(x*w for x,w in zip(ijk,coeff[:3]))
        inside&=(c>=0)&(c<=n-1)
    return inside


def main():
    p=ArgumentParser()
    p.add_argument('directory',type=Path)
    args=p.parse_args()
    d=args.directory
    request=json.loads((d/'reference.json').read_text())
    src,tgt=map(lambda k:nib.load(request[k]['path']),['source','target'])
    bm=nib.load(Path(request['target']['path']).parent/'T1_mask.nii.gz')
    ref=nib.load(d/'TOF_to_T1.nii.gz')
    assert sha(d/'TOF_to_T1.nii.gz')==request['result']['sha256']
    for m in bm,ref:
        assert tgt.shape==m.shape and np.allclose(tgt.affine,m.affine,atol=1e-4)
    world=np.loadtxt(d/'TOF_to_T1_RAS.mat')
    mat=np.loadtxt(d/'TOF_to_T1.mat')
    pull=np.linalg.inv(world@src.affine)@tgt.affine
    assert np.allclose(pull,np.linalg.inv(mat@axes(src))@axes(tgt),rtol=0.,atol=1.e-6)
    acquired=support(tgt.shape,src.shape,pull)
    b=np.asarray(bm.dataobj)>0
    a=np.asarray(ref.dataobj,dtype=np.float32)
    t=np.asarray(tgt.dataobj,dtype=np.float32)
    assert b.any() and np.isfinite(a).all() and np.isfinite(t).all()
    valid=b&acquired
    x=tgt.header.copy()
    x.set_data_dtype(np.uint8)
    x['cal_min']=0
    x['cal_max']=1
    outfile=d/'TOF_to_T1_fov.nii.gz'
    nib.save(nib.Nifti1Image(acquired.astype(np.uint8),tgt.affine,x),outfile)
    assert np.array_equal(np.asarray(nib.load(outfile).dataobj),acquired)
    report=dict(strict_FOV='0 <= pulled source voxel center <= n-1 in every dimension, no extension or padding',
                t1_voxels=int(b.size),brain_voxels=int(b.sum()),acquired_voxels=int(acquired.sum()),
                acquired_brain_voxels=int(valid.sum()),brain_fraction=valid.sum()/float(b.sum()),
                outside_positive_voxels=int(((~acquired)&(a>0)).sum()),outside_min=float(a[~acquired].min()),
                outside_max=float(a[~acquired].max()),angle_deg=float(np.degrees(np.arccos(np.clip((np.trace(world[:3,:3])-1)/2,-1,1)))),
                strict_fov_sha256=sha(outfile))
    def ras(vol):
        return np.asarray(nib.as_closest_canonical(nib.Nifti1Image(vol.astype(np.float32),tgt.affine)).dataobj)
    t,a,b,valid,acquired=map(ras,(t,a,b,valid,acquired))
    b=b>0
    valid=valid>0
    a[acquired==0]=0
    nz=(valid.sum((0,1))>valid.sum((0,1)).max()*.25).nonzero()[0]
    slices=np.quantile(nz,[.19,.37,.59,.8]).round().astype(int)
    report['RAS_display_axial_indices']=slices.tolist()
    vma=np.percentile(a[valid],99.93)
    vmt=np.percentile(t[b],99.9)
    low=np.percentile(a[valid],99.35)
    fig,axs=plt.subplots(4,4,figsize=(10.6,12.8),facecolor='#101923')
    for col,z in enumerate(slices):
        sl=slice(max(z-5,0),min(z+6,a.shape[-1]))
        mip=a[:,:,sl].max(-1)
        for row,im in enumerate((t[:,:,z],a[:,:,z],mip,t[:,:,z])):
            ax=axs[row,col]
            ax.imshow(im.T,cmap='gray',origin='lower',vmin=0,vmax=vmt if row in (0,3) else vma,interpolation='nearest')
            if row==3:
                overlay=np.clip((mip-low)/max(vma-low,1e-6),0,1).T
                ax.imshow(overlay,cmap='autumn',vmin=0,vmax=1,alpha=np.sqrt(overlay)*.95,origin='lower',interpolation='nearest')
            if row in (0,1):
                if b[:,:,z].any():ax.contour(b[:,:,z].T,[.5],colors=['#44e6ff'],linewidths=.48)
                if not acquired[:,:,z].all():ax.contour(acquired[:,:,z].T,[.5],colors=['#f4be6c'],linewidths=.68)
            if row==0:ax.set_title(f'L       axial {z}       R',color='white',fontsize=10)
            if col==0:ax.set_ylabel(('T1','FLIRT TOF','11-slice MIP','MIP over T1')[row],color='#e0e9f1',fontsize=11)
            ax.set_xticks([]); ax.set_yticks([])
            for border in ax.spines.values():border.set_visible(False)
    fig.subplots_adjust(left=.05,right=.99,bottom=.056,top=.919,wspace=.03,hspace=.04)
    fig.text(.05,.968,'TOF to T1    |    Independent FLIRT reference',color='#ffffff',fontsize=17,weight='bold')
    fig.text(.05,.945,'Cyan   T1 brain mask       Gold   acquired TOF boundary       Axial RAS, left on left',color='#a9d3ef',fontsize=10)
    fig.text(.05,.028,'Orange shows bright intensities in the slab. These are not vessel labels.  Outside the TOF field of view is masked.',color='#c7d2dd',fontsize=10)
    fig.savefig(d/'registration.png',dpi=160)
    plt.close(fig)
    (d/'coverage.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    print(report)


if __name__=='__main__': main()
