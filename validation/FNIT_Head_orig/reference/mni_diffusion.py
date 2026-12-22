"""Export HEAD diffusion images to the FSL MNI152 2 mm lattice.

Native tensor/AMICO fits and the 1 mm UKB derivative and IDP inputs stay intact.
A FNIRT --cout file is a spline representation and already includes its affine.
Only the temporary QA fields are vector-valued. No b-vectors are exported.
"""
import json
import os
from pathlib import Path
import subprocess
import tempfile

import nibabel as nb
import numpy as np
from scipy.ndimage import map_coordinates
from dwi_inputs import acquisition_from_output,active_maps,NODDI_PARAMS

_PARAMS = ('FA','MD','MO','L1','L2','L3','AD','RD','ICVF','OD','ISOVF')
_NODDI = NODDI_PARAMS
_DIFFUSIVITY = ('MD','L1','L2','L3','AD','RD')
_TRACTS = ('ar_l ar_r atr_l atr_r cgc_l cgc_r cgh_l cgh_r cst_l cst_r fma fmi '
           'ifo_l ifo_r ilf_l ilf_r mcp ml_l ml_r ptr_l ptr_r slf_l slf_r '
           'str_l str_r unc_l unc_r').split()


def _grid(img, ref, description):
    if img.shape[:3] != ref.shape[:3] or not np.allclose(img.affine, ref.affine, rtol=0, atol=.002):
        raise ValueError('Unexpected spatial grid: '+description)


def _array(path, ref, ndim=3):
    im = nb.load(path)
    _grid(im, ref, Path(path).name)
    if im.ndim != ndim or (ndim==4 and im.shape[3]!=3):
        raise ValueError('Unexpected dimensions: '+Path(path).name)
    data=im.get_fdata(dtype=np.float32,caching='unchanged')
    if not np.isfinite(data).all():
        raise ValueError('Nonfinite image: '+Path(path).name)
    return data


def _axes(img):
    """Voxel index to FSL scaled-mm coordinates, including neurological x flip."""
    size=nb.affines.voxel_sizes(img.affine)
    mat=np.diag([*size,1.0])
    if np.linalg.det(img.affine[:3,:3])>0:
        mat[0,0]=-size[0]
        mat[0,3]=(img.shape[0]-1)*size[0]
    return mat


def _points(mask, stride):
    return np.column_stack(np.nonzero(mask[::stride,::stride,::stride]))*stride


def _sample(data, ijk):
    if data.ndim==4:
        return np.column_stack([_sample(data[...,i],ijk) for i in range(3)])
    return map_coordinates(data,ijk.T,order=1,prefilter=False,mode='constant',cval=np.nan)


def _describe(x):
    x=np.asarray(x)
    if x.size==0:
        return {'n':0}
    return dict(n=int(x.size),mean=float(np.mean(x,dtype=np.float64)),
                median=float(np.median(x)),p95=float(np.percentile(x,95)),maximum=float(x.max()))


def _round_trip(mask, source, target, displacement, inverse, stride):
    """Evaluate a forward pullback plus its reverse at the displaced location."""
    points=_points(mask,stride)
    origin=nb.affines.apply_affine(_axes(source),points)
    delta=displacement[tuple(points.T)]
    backidx=nb.affines.apply_affine(np.linalg.inv(_axes(target)),origin+delta)
    back=_sample(inverse,backidx)
    valid=np.isfinite(back).all(axis=1)
    if not valid.any():
        raise ValueError('No in-bounds displacement round trips')
    residual=np.linalg.norm(delta[valid]+back[valid],axis=1)
    return dict(points=int(len(points)),outside_fraction=float(1-valid.mean()),
                residual_mm=_describe(residual))


def _fa_alignment(fa,template):
    positive=fa>0
    ref=template>0
    overlap=positive & ref
    n=int(overlap.sum())
    if n==0:
        raise ValueError('No overlap between registered FA and FMRIB58')
    x,y=fa[overlap],template[overlap]
    if np.ptp(x)==0 or np.ptp(y)==0:
        raise ValueError('Constant registered or template FA')
    return dict(voxels=n,
                positive_support_dice=float(2*n/(positive.sum()+ref.sum())),
                template_positive_coverage=float(n/ref.sum()),
                pearson_overlap=float(np.corrcoef(x,y)[0,1]),
                mean_absolute_fa_difference=float(np.abs(x-y).mean(dtype=np.float64)))


def _fsl(fsl, work, tool, *args):
    cmd=[str(fsl/'bin'/tool)]+[str(x) for x in args]
    env=dict(os.environ,FSLDIR=str(fsl),FSLOUTPUTTYPE='NIFTI_GZ',TMPDIR=str(work))
    subprocess.run(cmd,cwd=work,check=True,env=env,stdout=subprocess.DEVNULL)


def _registration(out, work, ref, native):
    """Physical and numerical consistency. This does not establish anatomical validity."""
    fsl=Path(os.environ['FSLDIR']).resolve()
    std=fsl/'data/standard'
    tb=out/'tbss'
    template=std/'FMRIB58_FA_1mm.nii.gz'
    atlas=nb.load(template)
    if (tuple(x*2 for x in ref.shape)!=atlas.shape or
            not np.allclose(atlas.affine@np.diag([2.,2.,2.,1.]),ref.affine,rtol=0,atol=.002)):
        raise ValueError('FMRIB58 template extent does not match 2 mm target')
    base=_array(template,atlas)
    if base.max()>100:
        base*=.0001
    support=base>0
    affine=tb/'FA_to_MNI.mat'
    mat=np.loadtxt(affine)
    if mat.shape!=(4,4) or not np.isfinite(mat).all() or np.linalg.det(mat[:3,:3])<=0:
        raise ValueError('Invalid FA to MNI affine')
    affout=work/'linear.nii.gz'
    _fsl(fsl,work,'flirt','-in',tb/'fa.nii.gz','-ref',template,'-applyxfm','-init',
         affine,'-interp','trilinear','-out',affout)
    before=_fa_alignment(_array(affout,atlas),base)
    # The saved TBSS FA_MNI is masked by FMRIB58. Recreate the unmasked
    # nonlinear result for a fair comparison of coverage with the affine.
    nonlin=work/'nonlinear.nii.gz'
    _fsl(fsl,work,'applywarp','--rel','--interp=trilinear','-i',tb/'fa.nii.gz',
         '-r',template,'-w',tb/'FA_to_MNI_warp.nii.gz','-o',nonlin)
    unmasked=_array(nonlin,atlas)
    after=_fa_alignment(unmasked,base)
    stored=_array(tb/'FA_MNI.nii.gz',atlas)
    check=float(np.max(np.abs((unmasked-stored)[support])))
    del stored, unmasked
    skel=_array(tb/'skeleton.nii.gz',atlas)>.5
    target=_array(std/'FMRIB58_FA-skeleton_1mm.nii.gz',atlas)>=2000
    if not target.any() or not skel.any():
        raise ValueError('Empty fixed 1 mm skeleton')
    qc=dict(affine_determinant=float(np.linalg.det(mat[:3,:3])),
            tbss_fa_max_absolute_difference_in_support=check,
            fa_1mm_linear=before,fa_1mm_nonlinear=after,
            fa_1mm_pearson_change=after['pearson_overlap']-before['pearson_overlap'],
            fixed_skeleton_1mm_voxels=int(skel.sum()),
            fixed_skeleton_1mm_coverage=float((target&skel).sum()/target.sum()),
            warnings=[])
    if check>1e-4:
        qc['warnings'].append('Recomputed 1 mm FA differs from the stored TBSS FA inside FMRIB58 support.')
    if qc['fa_1mm_pearson_change']<0:
        qc['warnings'].append('Check FA registration: overlap correlation decreased after FNIRT.')
    # Include the affine once. In FSL, FA_to_MNI pulls MNI locations into native FA voxels.
    field=work/'pull.nii.gz'
    jacobian=work/'jac.nii.gz'
    _fsl(fsl,work,'fnirtfileutils','--in='+str(tb/'FA_to_MNI_warp.nii.gz'),
         '--ref='+str(template),'--withaff','--out='+str(field),'--jac='+str(jacobian))
    jac=_array(jacobian,atlas)[support]
    qc['jacobian_mni_to_native_with_affine']=dict(**_describe(jac),
            minimum=float(jac.min()),p01=float(np.percentile(jac,1)),
            nonpositive_voxels=int((jac<=0).sum()),nonpositive_fraction=float((jac<=0).mean()))
    if (jac<=0).any():
        qc['warnings'].append('Nonpositive Jacobian in FMRIB58 support. Review local folding.')
    fwd=_array(field,atlas,4)
    inv=_array(tb/'MNI_to_FA_warp.nii.gz',native,4)
    brain=_array(out/'dwi/brain_mask.nii.gz',native)>.5
    qc['mni_native_mni']=_round_trip(support,atlas,native,fwd,inv,4)
    qc['native_mni_native']=_round_trip(brain,native,atlas,inv,fwd,2)
    qc['round_trip_sampling']='Every fourth 1 mm template voxel and every second native voxel per axis. Residual statistics exclude out-of-grid coordinates.'
    return qc,base[::2,::2,::2].copy(),fwd[::2,::2,::2].copy()


def _units(key):
    if key in _DIFFUSIVITY:
        return 'mm^2/s'
    return 'fraction' if key in _NODDI else 'unitless'


def _resampling_check(native,ref,mask,template,field,fa,qc):
    """Compare exported FA with explicit trilinear interpolation of native data."""
    pts=_points((template>0)&mask,1)
    fsl_coordinates=nb.affines.apply_affine(_axes(ref),pts)+field[tuple(pts.T)]
    ijk=nb.affines.apply_affine(np.linalg.inv(_axes(native)),fsl_coordinates)
    x=native.get_fdata(dtype=np.float32,caching='unchanged')
    if not np.isfinite(x).all():
        raise ValueError('Nonfinite native FA')
    expected=_sample(x,ijk)
    keep=np.isfinite(expected)
    if not keep.any():
        raise ValueError('No in-bounds coordinates for FA interpolation check')
    delta=np.abs(fa[tuple(pts.T)][keep]-expected[keep])
    qc['fa_2mm_trilinear_crosscheck']=dict(points=int(len(pts)),
        outside_fraction=float(1-keep.mean()),absolute_error=_describe(delta))
    if np.percentile(delta,95)>.001:
        qc['warnings'].append('Check field convention and resampling. The 95th percentile of absolute FA error exceeds 0.001.')
    qc['fa_2mm_nonlinear']=_fa_alignment(fa,template)
    qc['fa_2mm_source']='Native dtifit FA. The 1 mm TBSS registration uses capped, eroded FA.'
    qc['brain_mask_2mm_voxels']=int(mask.sum())
    qc['brain_mask_2mm_fmrib58_dice']=float(2*len(pts)/(mask.sum()+(template>0).sum()))


def _volumes(dwi,warp,native,writer,qc):
    source=dwi/'eddy.nii.gz'
    series=nb.load(source)
    _grid(series,native,'EDDY data')
    bvals=np.atleast_1d(np.loadtxt(dwi/'bvals')).ravel()
    b0indices=np.where(bvals<=50)[0]
    if series.ndim!=4 or series.shape[3]!=len(bvals) or not len(b0indices) or not np.isfinite(bvals).all():
        raise ValueError('Check EDDY b-values and volume count')
    p=writer.image('dwiB0',dwi/'b0_corrected.nii.gz',warp=warp,unit='a.u.',
                   note='Mean of EDDY-corrected volumes with b <= 50 s/mm^2. Brain masked.')
    b0=_array(p,writer.grid)
    p=writer.image('dwiEddy',source,warp=warp,kind='series',unit='a.u.',
                   note='Brain-masked 4D EDDY data in MNI space for visualization only. '
                        'Nonlinear warping changes local orientations. Do not refit models or use native b-vectors here. '
                        'Fit in the native EDDY grid with rotated gradients.')
    exported=nb.load(p)
    _grid(exported,writer.grid,'EDDY export')
    if exported.shape[3:]!=series.shape[3:]:
        raise ValueError('EDDY volume count changed')
    # Loading once avoids seeking through a gzip stream for each b0.
    data=exported.get_fdata(dtype=np.float32,caching='unchanged')
    delivered=data[...,b0indices].mean(axis=3,dtype=np.float64)
    delta=np.abs((delivered-b0)[writer.mask])
    scale=float(np.max(np.abs(b0)))
    if not np.isfinite(scale) or scale==0 or not np.isfinite(delta).all():
        raise ValueError('Invalid b0 series')
    qc['eddy_2mm']=dict(volumes=int(len(bvals)),b0_count=int(len(b0indices)),
            b0_mean_absolute_error=_describe(delta),b0_max_error_over_peak=float(delta.max()/scale))
    if delta.max()/scale>1e-4:
        qc['warnings'].append('Check exported EDDY volume order and b0 mean consistency.')


def _tbss(out,work,writer):
    dwi=out/'dwi'
    acq=acquisition_from_output(out)
    maps=active_maps(_PARAMS,acq)
    tb=out/'tbss'
    warp=tb/'FA_to_MNI_warp.nii.gz'
    native=nb.load(dwi/'dti_FA.nii.gz')
    if native.ndim!=3:
        raise ValueError('Expected 3D native FA')
    for path in (dwi/'b0_corrected.nii.gz', dwi/'brain_mask.nii.gz', tb/'fa.nii.gz'):
        _grid(nb.load(path),native,path.name)
    qc,template,field=_registration(out,work,writer.grid,native)
    inputs=json.loads((dwi/'inputs.json').read_text())
    qc.update(topup=inputs.get('topup',True),tensor_indices0=inputs.get('tensor_indices0'))
    qc.update(acquisition=acq,not_applicable=[k for k in _PARAMS if k not in maps])
    p=writer.image('dwiMask',dwi/'brain_mask.nii.gz',warp=warp,interp='nn',kind='mask',
                   unit='binary',note='Native diffusion brain mask mapped by the FA registration.')
    mask=_array(p,writer.grid)>.5
    if not mask.any():
        raise ValueError('Empty MNI diffusion mask')
    old_mask=writer.mask
    try:
        writer.mask=mask
        # Do not clip the primary scalar outputs. Also indicate where all
        # source samples in the interpolation kernel were physically valid.
        native_mask=_array(dwi/'brain_mask.nii.gz',native)>.5
        fa=np.asanyarray(native.dataobj)
        l3=_array(dwi/'dti_L3.nii.gz',native)
        ok=native_mask & (fa>=0) & (fa<=1) & (l3>=0)
        valid=work/'tensor_valid.nii.gz'
        nb.save(nb.Nifti1Image(ok.astype('f4'),native.affine),valid)
        mapped=work/'valid_mapped.nii.gz'
        _fsl(Path(os.environ['FSLDIR']),work,'applywarp','--in='+str(valid),
             '--out='+str(mapped),'--warp='+str(warp),'--ref='+str(writer.ref),
             '--interp=trilinear','--rel','--datatype=float')
        retained=mask & (_array(mapped,writer.grid)>=1.-1.e-5)
        explicit=work/'valid_mask.nii.gz'
        nb.save(nb.Nifti1Image(retained.astype('u1'),writer.grid.affine),explicit)
        writer.image('dwiTensorValid',explicit,kind='mask',unit='binary',
                     source_tag='dwi/dti_FA.nii.gz, dwi/dti_L3.nii.gz, dwi/brain_mask.nii.gz',
                     note='Native brain, FA in [0,1] and L3 >= 0 at every contributing voxel to tolerance 1e-5. Does not modify scalar maps or IDPs.')
        qc['tensor_support']=dict(native_voxels=int(native_mask.sum()),fa_above_one=int((native_mask&(fa>1)).sum()),
                                  negative_L3=int((native_mask&(l3<0)).sum()),usable_mni_voxels=int(retained.sum()))
        for key in maps:
            noddi=key in _NODDI
            label=('noddi' if noddi else 'dwi')+key
            src=out/'noddi'/(key+'.nii.gz') if noddi else dwi/('dti_'+key+'.nii.gz')
            _grid(nb.load(src),native,src.name)
            kind='fraction' if noddi else 'continuous'
            note=('AMICO NODDI' if noddi else
                  'Single-shell diffusion tensor' if acq=='DTI64' else 'Low-shell diffusion tensor')
            if key=='AD':
                note+=' AD = L1'
            if key=='MO':
                note+=' mode (signed)'
            p=writer.image(label,src,warp=warp,kind=kind,unit=_units(key),
                           note=note+'. Fitted in native space and resampled once. Brain masked.')
            if key=='FA':
                _resampling_check(native,writer.grid,mask,template,field,_array(p,writer.grid),qc)
        _volumes(dwi,warp,native,writer,qc)
    finally:
        writer.mask=old_mask
    # These data are already in 1 mm standard space. Sample coincident grid
    # locations to avoid mixing thin skeleton values with background zeros.
    p=writer.image('tbssSkeleton',tb/'skeleton.nii.gz',interp='nn',kind='mask',unit='binary',
                   note='Subject-covered FMRIB58 skeleton sampled at 2 mm. Use the original 1 mm mask for IDPs.')
    skel=_array(p,writer.grid)>.5
    if not skel.any():
        raise ValueError('Empty sampled 2 mm skeleton')
    qc['fixed_skeleton_2mm_voxels']=int(skel.sum())
    qc['missing_skeleton_maps']=[]
    atlas=nb.load(tb/'skeleton.nii.gz')
    for key in maps:
        src=tb/(key+'_skeletonised.nii.gz')
        if not src.is_file():
            if key in _NODDI:
                raise ValueError('Missing multi-shell skeleton map: '+key)
            qc['missing_skeleton_maps'].append(key)
            continue
        if key in _NODDI:
            _grid(nb.load(tb/(key+'_MNI.nii.gz')),atlas,key)
        _grid(nb.load(src),atlas,src.name)
        p=writer.image('tbssSkeleton'+key,src,interp='nn',unit=_units(key),
                       kind='fraction' if key in _NODDI else 'continuous',
                       note='Sampled from the 1 mm fixed-skeleton map. Visualization only. Use the original 1 mm data for IDPs.')
        if np.any(_array(p,writer.grid)[~skel]!=0):
            raise ValueError('Values outside the sampled fixed skeleton: '+key)
    return qc


def _autoptx(out,writer):
    atlas=nb.load(Path(os.environ['FSLDIR'])/'data/standard/FMRIB58_FA_1mm.nii.gz')
    qc=dict(acquisition=acquisition_from_output(out),expected=len(_TRACTS),available=0,missing={},tracts={})
    for tract in _TRACTS:
        directory=out/'autoptx'/tract
        receipt=directory/'status.json'
        status=json.loads(receipt.read_text()) if receipt.is_file() else {}
        if 'status' in status and status['status']!='ok':
            qc['missing'][tract]=status['status']
            continue
        src=directory/'tractsNorm.nii.gz'
        if not src.is_file():
            qc['missing'][tract]='missing density'
            continue
        _grid(nb.load(src),atlas,src.name)
        p=writer.image('autoPtx'+tract.upper().replace('_',''),src,kind='density',
                       unit='streamline count / waytotal',
                       note='AutoPtx '+tract+' density sampled from the 1 mm MNI tracking grid without thresholding. '
                            'Use original 1 mm results for IDPs.')
        density=_array(p,writer.grid)
        qc['tracts'][tract]=dict(nonzero_2mm_voxels=int(np.count_nonzero(density)),
            maximum=float(density.max()),waytotal=status.get('waytotal'))
        qc['available']+=1
    return qc


def generate(out,resources,stage,writer):
    """Return per-stage QC for mni.Writer, without modifying source data."""
    out=Path(out).resolve()
    if stage=='autoptx':
        return _autoptx(out,writer)
    if stage!='tbss':
        raise ValueError('Only tbss and autoptx are diffusion export stages')
    with tempfile.TemporaryDirectory(prefix='dmri-',dir=writer.tmp) as temp:
        return _tbss(out,Path(temp).resolve(),writer)
