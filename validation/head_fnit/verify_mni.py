from pathlib import Path
import json,nibabel as nb,numpy as np
from scipy.ndimage import map_coordinates
import argparse
parser=argparse.ArgumentParser(description="Independent SciPy check of all four TOF maps against the composed pull.")
for name in ("work","anat","tof","template","report"):
    parser.add_argument("--"+name,type=Path,required=True)
args=parser.parse_args()
root=args.work
n=root/'mra'
dest=root/'mni/mra'
anat=args.anat
src=nb.load(args.tof)
ref=nb.load(args.template)
world=np.loadtxt(n/'tof_to_T1_ras.txt')
pull=nb.load(anat/'T1_to_MNI_pullras.nii.gz').get_fdata(dtype=np.float64)
assert pull.shape==(*ref.shape,3)
def evaluate(label,raw,interp):
    actual=nb.load(next(dest.glob('*_res-1_'+label+'.nii.gz')))
    assert actual.shape==ref.shape and np.allclose(actual.affine,ref.affine,atol=1e-5)
    assert int(actual.header['sform_code'])==int(actual.header['qform_code'])==4
    data=np.asarray(actual.dataobj)
    expected=np.zeros(ref.shape,dtype=data.dtype)
    for start in range(0,ref.shape[0],8):
        sl=np.s_[start:start+8,:,:]
        idx=np.indices(expected[sl].shape,dtype=np.float64).reshape(3,-1).T
        idx[:,0]+=start
        coords=nb.affines.apply_affine(ref.affine,idx)+pull[sl].reshape(-1,3)
        coords=nb.affines.apply_affine(np.linalg.inv(world@src.affine),coords)
        ok=((coords>=0)&(coords<=np.array(src.shape)-1)).all(axis=1)
        if raw is None:
            values=ok
        else:
            values=map_coordinates(raw,coords.T,order=interp,prefilter=False,mode='constant')
            values[~ok]=0
        expected[sl]=values.reshape(expected[sl].shape)
    union=(data!=0)|(expected!=0)
    assert union.any() and np.isfinite(data).all()
    a=data[union].astype(float)
    b=expected[union].astype(float)
    out=dict(union_size=int(union.sum()),nonzero=int((data!=0).sum()),disagree=int((a!=b).sum()),
             mae=float(np.abs(a-b).mean()),maximum=float(np.abs(a-b).max()))
    if interp:
        out['r']=float(np.corrcoef(a,b)[0,1])
        assert out['r']>0.9999
    else:
        out['dice']=float(2*((a>0)&(b>0)).sum()/((a>0).sum()+(b>0).sum()))
        assert out['dice']>0.999
    print(label,out,flush=True)
    return out
results={}
for name in ('desc-coverage_mask','angio','desc-vesselness_map','desc-vessels_mask'):
    raw=None if name=='desc-coverage_mask' else (src if name=='angio' else nb.load(n/(name+'.nii.gz'))).get_fdata(dtype=np.float32)
    results[name]=evaluate(name,raw,int(not name.endswith('_mask')))
args.report.write_text(json.dumps(results,indent=2))

