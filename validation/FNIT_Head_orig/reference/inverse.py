"""Numerically invert an FSL relative field in scaled radiological millimetres.
T1_to_MNI_warp stores the pull-back from the standard grid to native T1.
Only the forward relative field and the affine are used. Verify both directions.
"""
from pathlib import Path
import os,json
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import nibabel as nb
from scipy.ndimage import map_coordinates

def main():
    p=Path
    ref=nb.load('T1_iso.nii.gz')
    w=nb.load('T1_to_MNI_warp.nii.gz')
    mm={(182,218,182):1,(91,109,91):2}.get(w.shape[:3])
    if mm is None or os.getenv('HEAD_T1_FNIRT_MM',str(mm))!=str(mm):
        raise ValueError('FNIRT output resolution differs from the requested grid')
    if 'T1FIT_MASK' in os.environ:
        mask=Path(os.environ['T1FIT_MASK'])
    elif mm==1:
        mask=Path(os.environ['TOOLS'])/'ukb_oxford_1_9_2/MNI152_T1_1mm_brain_mask.nii.gz'
    else:
        mask=Path(os.environ['FSLDIR'])/'data/standard/MNI152_T1_2mm_brain_mask.nii.gz'
    t=nb.load(mask)
    step=np.array(w.header.get_zooms()[:3],dtype=float)
    expected=np.diag([-float(mm),mm,mm,1.])
    expected[:3,3]=(90,-126,-72)
    if (w.shape!=t.shape+(3,) or not np.allclose(w.affine,t.affine,rtol=0,atol=.0001)
        or not np.allclose(w.affine,expected,rtol=0,atol=.001) or not np.allclose(step,mm)):
        raise ValueError('Require a relative field defined on MNI152 FSL grid')
    dx=np.array(ref.header.get_zooms()[:3],dtype=float)
    flip=np.linalg.det(ref.affine[:3,:3])>0
    W=np.asanyarray(w.dataobj)
    A=np.loadtxt('T1_to_MNI_linear.mat')
    if (not np.isfinite(W).all() or A.shape!=(4,4) or not np.isfinite(A).all()
        or np.linalg.det(A[:3,:3])<=0):
        raise ValueError('Invalid affine or non-finite forward field')
    def sample(x,coord):
        return np.stack([map_coordinates(x[...,i],coord,order=1,prefilter=False,mode='nearest') for i in range(3)])
    def from_native(x):
        c=x/dx[:,None]
        if flip:c[0]=(ref.shape[0]-1)-c[0]
        return c
    inv=np.empty(ref.shape+(3,),np.float32)
    errors=np.zeros(ref.shape,np.float32)
    def block(lo):
        hi=min(lo+6,ref.shape[0])
        v=np.mgrid[lo:hi,:ref.shape[1],:ref.shape[2]].reshape(3,-1)
        if flip:v[0]=ref.shape[0]-1-v[0]
        x=v*dx[:,None]
        y=A[:3,:3]@x+A[:3,3:4]
        ids=np.arange(y.shape[1])
        for _ in range(40):
            res=x[:,ids]-y[:,ids]-sample(W,y[:,ids]/step[:,None])
            y[:,ids]+=0.87*res
            ids=ids[np.max(abs(res),axis=0)>.0005]
            if not len(ids):break
        inv[lo:hi]=(y-x).T.reshape(inv[lo:hi].shape)
        errors[lo:hi]=np.linalg.norm(y+sample(W,y/step[:,None])-x,axis=0).reshape(errors[lo:hi].shape)
    with ThreadPoolExecutor(max_workers=min(6,int(os.environ.get('NTHREADS','6')))) as ex:
        list(ex.map(block,range(0,ref.shape[0],6)))
    # Keep all standard-space brain voxels in the round-trip QC but limit
    # temporary coordinate arrays for the 1 mm lattice.
    points=np.flatnonzero(np.asanyarray(t.dataobj)>0)
    residual=[]
    for offset in range(0,len(points),100000):
        ind=np.unravel_index(points[offset:offset+100000],t.shape)
        y=np.asarray(ind)*step[:,None]
        x=y+W[ind].T
        c=from_native(x)
        valid=np.all((c>=0)&(c<=(np.array(ref.shape)-1)[:,None]),axis=0)
        residual.append(np.linalg.norm(x[:,valid]+sample(inv,c[:,valid])-y[:,valid],axis=0))
    if not residual or not any(len(v) for v in residual):
        raise ValueError('No template brain coverage in native T1')
    distance=np.concatenate(residual)
    qc=dict(in_FOV=float(len(distance)/len(points)),resolution_mm=mm,
            template_brain_voxels=int(len(points)),in_bounds_voxels=int(len(distance)),
            MNI_brain_roundtrip_mm=np.percentile(distance,[50,95,99,100]).tolist(),
            native_grid_roundtrip_mm=np.percentile(errors,[50,95,99,100]).tolist())
    print(qc,flush=True)
    if not (np.isfinite(inv).all() and qc['in_FOV']>.95 and qc['MNI_brain_roundtrip_mm'][2]<.6 and qc['native_grid_roundtrip_mm'][2]<.1):
        raise ValueError('Nonlinear inverse failed the round-trip check')
    z=nb.Nifti1Image(inv,ref.affine)
    z.set_qform(ref.affine,1);z.set_sform(ref.affine,1)
    z.header.set_xyzt_units('mm');z.header.set_intent(2006)
    nb.save(z,'MNI_to_T1_warp.nii.gz')
    p('inverse_qc.json').write_text(json.dumps(qc,indent=2)+'\n')
if __name__=='__main__':main()
