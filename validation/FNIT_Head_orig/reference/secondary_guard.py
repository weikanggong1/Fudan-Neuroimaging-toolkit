"""Detect out-of-FOV or collapsed T2w/FLAIR rigid registrations before bias correction."""
import json,sys,os,shutil,subprocess as sp
from pathlib import Path
import nibabel as nb
import numpy as np
from scipy import ndimage as ndi

def assess(t1,mask,img,mat,source):
    t=nb.load(t1); m=nb.load(mask); im=nb.load(img); raw=nb.load(source)
    if not all(x.shape==t.shape and np.allclose(x.affine,t.affine,atol=.001) for x in (m,im)):raise ValueError('T1 grid mismatch')
    M=np.loadtxt(mat)
    if M.shape!=(4,4) or not np.isfinite(M).all() or not np.allclose(M[:3,:3].T@M[:3,:3],np.eye(3),atol=1e-4) or np.linalg.det(M[:3,:3])<.999:raise ValueError('non-rigid or invalid matrix')
    core=ndi.binary_erosion(np.asarray(m.dataobj)>0,iterations=4)
    if not core.any():raise ValueError('empty T1 mask')
    y=im.get_fdata(dtype=np.float32)
    if not np.isfinite(y).all():raise ValueError('invalid registered values')
    lo,med,hi=np.percentile(y[core],[1,50,99]).astype(float)
    # FLIRT coordinates in scaled voxels with x flipped on positive-determinant grids.
    def axes(im):
        X=np.diag([*im.header.get_zooms()[:3],1.]).astype(float)
        if np.linalg.det(im.affine[:3,:3])>0:
            X[0,3]=(im.shape[0]-1)*X[0,0];X[0,0]*=-1
        return X
    A=np.linalg.inv(axes(raw))@np.linalg.inv(M)@axes(t)
    xyz=nb.affines.apply_affine(A,np.argwhere(core)[::8])
    inside=float(np.all((xyz>=0)&(xyz<=np.array(raw.shape)-1),axis=1).mean())
    grad=None
    if hi>lo:
        u,v=[ndi.gaussian_gradient_magnitude(z,1)[core][::3] for z in (t.get_fdata(dtype=np.float32),y)]
        if min(u.std(),v.std())>1e-8:grad=float(np.corrcoef(u,v)[0,1])
    return dict(fov_fraction=inside,p01_p50_p99=[lo,med,hi],gradient_r=grad,rotation_deg=float(np.degrees(np.arccos(np.clip((np.trace(M[:3,:3])-1)/2,-1,1)))),
                accepted=bool(inside>=.95 and hi>lo and med>0 and grad is not None and np.isfinite(grad)))
def guard(s):
    if s not in ('T2w','FLAIR'):raise ValueError(s)
    reg=Path(s+'_registered.nii.gz')
    mat=Path(s+'_iso_to_T1.mat')
    def test(img,transform):return assess('T1_brain_pre.nii.gz','T1_mask.nii.gz',img,transform,s+'_iso.nii.gz')
    qc={'refined':test(reg,mat),'selected':'refined'}
    p=Path(s+'_registration_qc.json')
    if not qc['refined']['accepted']:
        initial=Path(s+'_initial.mat')
        alt=Path(s+'_initial_resampled.nii.gz')
        sp.run(['flirt','-in',s+'_iso','-ref','T1','-applyxfm','-init',initial,'-interp','spline','-out',alt],check=True)
        qc['initial']=test(alt,initial)
        if not qc['initial']['accepted'] or (qc['initial']['gradient_r'] or 0)<=0:
            qc['selected']=None
            p.write_text(json.dumps(qc,indent=2,allow_nan=False)+'\n')
            raise ValueError('No usable '+s+' registration. Check coverage, intensities and gradient agreement')
        qc['rejected_matrix']=np.loadtxt(mat).tolist()
        qc['selected']='initial'
        shutil.copyfile(initial,mat)
        alt.replace(reg)
    p.write_text(json.dumps(qc,indent=2,allow_nan=False)+'\n')
    print(s,qc,flush=True)
if __name__=='__main__':guard(sys.argv[1])
