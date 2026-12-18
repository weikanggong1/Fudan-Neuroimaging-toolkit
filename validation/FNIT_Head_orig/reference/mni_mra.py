"""Compose the TOF rigid matrix with the existing T1 deformation only once."""
import time
import numpy as np
import nibabel as nb
from finish_mni import resolve,digest


def generate(out,tools,stage,w):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    t=time.monotonic()
    src=out/'mra'
    warp=resolve(out,'anat/T1_to_MNI_warp.nii.gz')
    mat=src/'mra_to_t1.mat'
    def transform(label,stem,kind='continuous',unit='arbitrary',note=''):
        dst=w.image(label,src/(stem+'.nii.gz'),warp,mat,kind=kind,unit=unit,note=note)
        return np.asanyarray(nb.load(dst).dataobj)
    covered=transform('MRASupport','coverage','mask','binary',
                      'Full acquired TOF slab with complete interpolation support. Not a brain mask.')>0
    w.mask=covered
    toa=transform('MRATOF','angio',note='Time-of-flight source angiogram within the acquired field of view.')
    vessels=transform('MRAVesselMask','vessel_mask','mask','binary','Native vessel candidates mapped with nearest neighbour.')>0
    score=transform('MRAVesselScore','vessel_score',unit='unitless',
                    note='VesselBoost sigmoid response. This is not a calibrated probability.')
    w.mask=None
    if not vessels.any() or np.any(vessels&~covered) or not np.isfinite(score).all():
        raise ValueError('Invalid standard-space TOF masks')
    ref=nb.load(w.ref).get_fdata(dtype=np.float32)
    brain=np.asanyarray(nb.load(w.ref.with_name('MNI152_T1_1mm_brain_mask.nii.gz')).dataobj)>0
    inside=float(brain[vessels].mean())
    overlap=float(covered[brain].mean())
    if inside<.65 or overlap<.12:
        raise ValueError('Check MRA to MNI alignment')
    z=np.flatnonzero(vessels.sum((0,1))>0)
    fig,ax=plt.subplots(2,4,figsize=(14,7),facecolor='#101d2b',layout='constrained')
    for col,k in enumerate(np.quantile(z,[.18,.36,.53,.72]).astype(int)):
        slab=slice(max(0,k-3),k+4)
        for row,data in enumerate((ref[:,:,k],(toa[:,:,slab]*brain[:,:,slab]).max(2))):
            p=ax[row,col];p.axis('off')
            p.imshow(data[::-1,:].T,cmap='gray',origin='lower',vmin=0,vmax=max(1,np.percentile(data,99.7)))
            if not row:
                p.set_title(f'z = {k-72} mm',color='white')
                p.contour(covered[::-1,:,k].T,levels=[.5],colors=['#5ce7d3'],linewidths=.7)
            m=vessels[::-1,:,slab].max(2).T
            p.contour(m,levels=[.5],colors=['#ffa44c'],linewidths=.6)
    fig.suptitle('MNI 1 mm   /   TOF coverage and vessel candidates   /   7 mm projections',color='white',fontsize=16)
    fig.savefig(w.folder/'mni_mra_qc.png',dpi=135);plt.close(fig)
    return dict(vessel_inside_template_fraction=inside,brain_coverage=overlap,support_voxels=int(covered.sum()),vessel_voxels=int(vessels.sum()),
                source_warp_sha256=digest(warp),source_matrix_sha256=digest(mat),
                seconds=time.monotonic()-t)
