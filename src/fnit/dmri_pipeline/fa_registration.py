"""FNIT FA to FMRIB58 alignment, with separate FSL and UKB presets.

Inputs are native FA and the standard 1 mm FA target. Never reads
a subject's external transforms. The output coefficient image embeds the
forward FLIRT matrix, so callers must not add another premat.
"""
from pathlib import Path
from time import perf_counter
import argparse
import json
import nibabel as nb
import numpy as np
import torch
from torch.nn import functional as F
from fnit.flirt import TorchFLIRT
from fnit.fnirt import FNIRTConfig, TBSSFNIRTConfig, TorchFNIRT


def fmrib58_config():
    """FA_2_FMRIB58_1mm.cnf four-level registration."""
    return FNIRTConfig(subsampling=(8,4,2,2), maximum_iterations=(5,)*4,
        input_fwhm_mm=(12.,6.,2.,2.), reference_fwhm_mm=(12.,6.,2.,2.),
        regularization=(300.,75.,30.,30.), estimate_intensity=(True,True,True,False),
        apply_reference_mask=(False,)*4, intensity_model='global_linear',
        warp_resolution_mm=(10.,)*3)


def _image(x,src):
    if isinstance(x,torch.Tensor):x=x.detach().cpu().numpy()
    h=src.header.copy()
    h.set_data_dtype(np.float32)
    return nb.Nifti1Image(np.asarray(x,np.float32),src.affine,h)


def load(x):
    return x if isinstance(x,nb.spatialimages.SpatialImage) else nb.load(str(x))


def fa_inputs(fa, *, weighting, device):
    """Clamp to one, erode the support, clear edges and prepare 12 DOF weights."""
    fa=load(fa)
    values=torch.as_tensor(np.asarray(fa.dataobj,np.float32),device=device)
    if values.ndim!=3 or not torch.isfinite(values).all() or min(values.shape)<5:
        raise ValueError('Expected finite 3D FA')
    pos=(values!=0).float()[None,None]
    support=-F.max_pool3d(-F.pad(pos,(1,)*6),3,stride=1)[0,0]
    clean=values.clamp_max(1.)*support
    binary=(clean!=0).float()
    dilated=F.max_pool3d(binary[None,None],5,stride=1,padding=2)[0,0]
    if weighting=='fmrib58':w=dilated
    elif weighting=='bip':w=1.-dilated+binary
    else:raise ValueError('Unknown mask type')
    if not (binary.sum()>0 and w.sum()>0):raise ValueError('Not enough FA support')
    return _image(clean,fa),_image(w,fa)


def estimate(fa,reference,*,profile='fmrib58',device='cuda:0'):
    """Estimate both transforms. compute_s includes input decoding, excludes saving."""
    if profile not in ('fmrib58','bip'):raise ValueError('Unknown FA profile')
    if torch.device(device).type!='cuda':raise ValueError('CUDA required')
    if not torch.cuda.is_available():raise RuntimeError('CUDA is required')
    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)
    start=perf_counter()
    last=start
    times={}
    def stage(name):
        nonlocal last
        torch.cuda.synchronize(device)
        now=perf_counter()
        times[name]=now-last
        last=now
    ref=load(reference)
    if ref.shape!=(182,218,182) or not np.allclose(ref.header.get_zooms(),1.):
        raise ValueError('Expected FMRIB58 1 mm')
    ref=_image(np.asarray(ref.dataobj,np.float32),ref)
    moving,weight=fa_inputs(fa,weighting=profile,device=device)
    stage('preprocess')
    linear=TorchFLIRT(device=device,dof=12,cost='corratio',memory_budget_gb=8.)(
        moving,ref,inweight=weight)
    stage('flirt')
    cfg=fmrib58_config() if profile=='fmrib58' else TBSSFNIRTConfig()
    result=TorchFNIRT(device=device,config=cfg)(
        moving,ref,np.asarray(linear.moving_to_fixed_world,dtype=np.float64))
    stage('fnirt')
    coeff=result.coefficient_image
    key=5 if profile=='fmrib58' else 2
    if not np.allclose(coeff.header.get_zooms()[:3],key) or not np.allclose(coeff.get_sform(),linear.matrix,atol=1e-4):
        raise ValueError('Coefficient metadata inconsistent with the selected profile')
    qc=dict(profile=profile,weighting=profile,
            compute_s=sum(times.values()),steps=times,peak_bytes=int(torch.cuda.max_memory_allocated(device)),
            affine=linear.matrix.tolist(),coefficient_shape=coeff.shape,knot_spacing=key,
            stage_details=result.qc)
    return moving,weight,result,qc


def fit(fa,reference,out,*,profile='fmrib58',device='cuda:0'):
    """Save FA, weight, FLIRT matrix, FNIRT coefficients, Jacobian and QC."""
    out=Path(out)
    if any((out/name).exists() for name in (
        'dti_FA_preprocessed.nii.gz','dti_FA_registration_weight.nii.gz',
        'dti_FA_to_MNI_warp.nii.gz','dti_FA_to_MNI_jacobian.nii.gz',
        'dti_FA_to_MNI_affine.mat','alignment.json')):
        raise FileExistsError('Use a fresh output directory for registration')
    out.mkdir(parents=True,exist_ok=True)
    moving,weight,warp,qc=estimate(fa,reference,profile=profile,device=device)
    for name,im in [('dti_FA_preprocessed',moving),('dti_FA_registration_weight',weight),
                    ('dti_FA_to_MNI_warp',warp.coefficient_image),
                    ('dti_FA_to_MNI_jacobian',warp.nonlinear_jacobian)]:
        nb.save(im,out/(name+'.nii.gz'))
    np.savetxt(out/'dti_FA_to_MNI_affine.mat',qc['affine'],fmt='%.12g')
    (out/'alignment.json').write_text(json.dumps(qc,default=str,indent=2,allow_nan=False)+'\n')
    return qc


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('fa','reference','out'):p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--profile',choices=('bip','fmrib58'),default='fmrib58')
    args=p.parse_args()
    torch.backends.cuda.matmul.allow_tf32=True
    torch.backends.cudnn.allow_tf32=True
    torch.cuda.set_per_process_memory_fraction(min(.95,12e9/torch.cuda.get_device_properties(0).total_memory))
    print(fit(**vars(args))['steps'])
