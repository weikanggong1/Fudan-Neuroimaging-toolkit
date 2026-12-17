"""Global and template-restricted volumes of FAST partial-volume maps."""
import hashlib
import json
import math
from pathlib import Path
import time

import nibabel as nb
import numpy as np
import torch
from fnit.applywarp import TorchApplyWarp

D='cuda:0'
STANDARD=np.array([[-2,0,0,90],[0,2,0,-126],[0,0,2,-72],[0,0,0,1]],float)
TEMPLATES={'pgrey':'MNI152_T1_2mm_strucseg_periph.nii.gz',
           'vcsf':'MNI152_T1_2mm_strucseg.nii.gz'}
TEMPLATE_SHA={'pgrey':'1f8700fed8fcd0048e4d26fdfebfe97b02899c7bb5ce801235461394b62efacc',
              'vcsf':'eb4f1e596ca85aadaefc359d409fb9a3e27d733e6def04b996953b7c54bc26d4'}
PVE=[f'T1_brain_pve_{i}.nii.gz' for i in (0,1,2)]
WARP='MNI_to_T1_warp.nii.gz'


def require(ok,message):
    if not ok:
        raise ValueError(message)


def sha(path):
    digest=hashlib.sha256()
    with path.open('rb') as fp:
        for chunk in iter(lambda:fp.read(2**20),b''):
            digest.update(chunk)
    return digest.hexdigest()


def save(path,values):
    temporary=path.with_suffix('.tmp')
    temporary.write_text(json.dumps(values,allow_nan=False,indent=2)+'\n')
    temporary.replace(path)


def tensor(im):
    data=torch.as_tensor(np.ascontiguousarray(im.dataobj,dtype=np.float32),device=D)
    require(data.isfinite().all(),'Nonfinite voxels in tissue input')
    return data


def load(path,ref,*,warp=False):
    im=nb.load(path)
    require(im.shape==ref.shape+((3,) if warp else ()) and
            np.allclose(im.affine,ref.affine,atol=.001,rtol=0),'Wrong T1 geometry: '+path.name)
    return im


def atlas_volume(field,path,ref,warp,pve,voxel):
    atlas=nb.load(path)
    require(atlas.shape==(91,109,91) and np.allclose(atlas.affine,STANDARD,atol=.001,rtol=0),
            'Expected FSL 2 mm MNI152 geometry for '+path.name)
    src=tensor(atlas)
    require(src.min()>=0 and src.max()>0,'Bad FSL tissue atlas: '+path.name)
    if field=='vcsf':
        # Binarize ventricular labels in MNI before nearest-neighbour projection.
        src=(src>=4.5).float()
        interp='nearest'
    else:
        interp='trilinear'
    require((src>=.5).any(),'Empty source region: '+path.name)
    image=nb.Nifti1Image(src.cpu().numpy(),atlas.affine)
    image.header.set_xyzt_units('mm')
    mapped=TorchApplyWarp(device=D)(image,ref,warp=warp,warp_convention='relative',
                                     interpolation=interp,output_dtype='float').image
    mask=tensor(mapped)>=.5
    count=int(mask.sum())
    require(count>0,'Empty warped tissue region for '+field)
    volume=float(pve[mask].double().sum())*voxel
    require(volume>0 and math.isfinite(volume),'Empty PVE support for '+field)
    # Verify the zero-filled image mean-times-total-volume identity of fslstats -m -v.
    check=float(torch.where(mask,pve,0.).double().mean())*(voxel*pve.numel())
    require(math.isclose(check,volume,rel_tol=1.e-10,abs_tol=1.e-6),'PVE volume checksum '+field)
    return volume,dict(template=path.name,interpolation=interp,source_voxels=int((src>=.5).sum()),
                       target_voxels=count,target_mask_mm3=count*voxel,
                       nonzero_pve_voxels=int((mask&(pve>0)).sum()),mean_times_volume_mm3=check)


@torch.no_grad()
def run_tissue(anat,assets,out):
    anat,assets,out=map(Path,(anat,assets,out))
    from ._skull import configure
    configure()
    torch.cuda.reset_peak_memory_stats()
    start=time.monotonic()
    ref=nb.load(anat/'T1.nii.gz')
    require(ref.ndim==3 and np.isfinite(ref.affine).all(),'Invalid T1 reference')
    voxel=math.prod(float(s) for s in ref.header.get_zooms()[:3])
    require(voxel>0 and math.isclose(voxel,abs(np.linalg.det(ref.affine[:3,:3])),rel_tol=.001),
            'T1 header and physical voxel volume differ')
    inputs=['T1.nii.gz']+PVE
    csf,gm,wm=[tensor(load(anat/name,ref)) for name in PVE]
    require(all((x.min()>=-1.e-5 and x.max()<=1.00001 and x.max()>0) for x in (csf,gm,wm)),
            'Expected FAST fractions in [0,1] with nonzero support')
    pvesum=csf+gm+wm
    active=pvesum>0
    values={'grey':float(gm.double().sum())*voxel,'white':float(wm.double().sum())*voxel}
    values['brain']=values['grey']+values['white']
    direct=float((gm.double()+wm.double()).sum())*voxel
    require(math.isclose(direct,values['brain'],rel_tol=1.e-10,abs_tol=1.e-6),
            'Global GM+WM volume checksum failed')
    qc=dict(device=D,grid_shape=list(ref.shape),voxel_mm3=voxel,units='mm3',
            method='unnormalised tissue definitions, FNIT FAST and FNIT inverse warp',
            head_size_scaling=False,
            comparison_scope='No FSL text rounding, independent FNIT image estimates',
            tissue_voxels=int(active.sum()),pve_sum_max_abs_error=float((pvesum[active]-1).abs().max()),
            independent_gm_plus_wm_mm3=direct,templates={},asset_hashes={},missing={})
    warp=None
    if (anat/WARP).is_file():
        warp=load(anat/WARP,ref,warp=True)
        inputs.append(WARP)
    for field,name in TEMPLATES.items():
        path=assets/name
        if not path.is_file() or warp is None:
            qc['missing'][field]='Missing '+(name if not path.is_file() else WARP)
            continue
        qc['asset_hashes'][name]=sha(path)
        require(qc['asset_hashes'][name]==TEMPLATE_SHA[field],'Template SHA-256 mismatch for '+name)
        tissue=gm if field=='pgrey' else csf
        values[field],qc['templates'][field]=atlas_volume(field,path,ref,warp,tissue,voxel)
        bound=float(tissue.double().sum())*voxel
        require(values[field]<=bound+1.e-5,'Regional PVE exceeds tissue total for '+field)
    qc['input_hashes']={name:sha(anat/name) for name in inputs}
    torch.cuda.synchronize()
    qc.update(fields=values,n_fields=len(values),seconds=time.monotonic()-start,
              peak_allocated_bytes=torch.cuda.max_memory_allocated())
    out.mkdir(parents=True,exist_ok=True)
    save(out/'tissue_qc.json',qc)
    save(out/'tissue.json',values)
    print('FNIT tissue volumes',json.dumps(values),flush=True)
    return values
