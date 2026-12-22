"""Run AMICO on EDDY-corrected NODDI only. One kernel directory per run."""
import sys,os,json
from pathlib import Path
import numpy as np
import nibabel as nb
import amico
from amico import lut
p=Path.cwd()
d=Path(os.environ['OUT'])/'dwi'
inputs=json.loads((d/'inputs.json').read_text())
if inputs.get('acquisition')!='NODDI' or not inputs.get('fit_noddi'):
    raise ValueError('AMICO requires verified multi-shell data')
threads=int(os.environ['NTHREADS'])
amico.set_verbose(1)
amico.util.fsl2scheme(str(d/'bvals'),str(d/'model.bvec'),str(p/'NODDI.scheme'),bStep=50)
ev=amico.Evaluation(str(p),'.',output_path=str(p/'results'))
ev.set_config('nthreads',threads); ev.set_config('BLAS_nthreads',1)
ev.load_data(str(d/'data.nii.gz'),str(p/'NODDI.scheme'),str(d/'brain_mask.nii.gz'),b0_thr=50,b0_min_signal=1e-4)
ev.set_model('NODDI')
ev.set_config('doComputeRMSE', True)
lut.precompute_rotation_matrices(12,500)
ev.generate_kernels(lmax=12,ndirs=500)
ev.load_kernels();ev.fit()
maps=ev.RESULTS['MAPs']; image=nb.load(d/'brain_mask.nii.gz')
residual=np.asarray(ev.RESULTS['RMSE'],dtype=np.float32)
if residual.shape!=image.shape or not np.isfinite(residual).all() or np.any(residual<0):
    raise ValueError('Invalid NODDI residuals')
nb.save(nb.Nifti1Image(residual,image.affine),p/'RMSE.nii.gz')
record={'AMICO':amico.__version__,'model':ev.model.id,'channels':list(ev.model.maps_name),'units':'fraction','bvals':'bvals, bStep=50','bvecs':'model.bvec'}
for label,name in [('NDI','ICVF'),('FWF','ISOVF'),('ODI','OD')]:
    x=maps[...,list(ev.model.maps_name).index(label)].astype('f4')
    if not np.isfinite(x).all() or x.min() < -1e-4 or x.max()>1.001:
        raise ValueError('out-of-range '+name)
    if not np.any(x>0):raise ValueError('empty map '+name)
    nb.save(nb.Nifti1Image(x,image.affine),name+'.nii.gz')
    record[name]=[float(x.min()),float(x.max())]
(p/'model.json').write_text(json.dumps(record,indent=2)+'\n')
print(record)
