"""HEAD resting-state BOLD surface projection with explicit coordinate transforms."""
from pathlib import Path
import argparse, os, subprocess, shutil, time, json, hashlib, tempfile
import nibabel as nb
import numpy as np
from nibabel.freesurfer import io
from nibabel.affines import apply_affine

env = os.environ
def require(test, msg):
    if not test:
        raise RuntimeError(str(msg))

def cmd(*args,child_env=None):
    argv = [str(a) for a in args]
    print(' '.join(argv), flush=True)
    subprocess.run(argv,check=True,env=child_env)

def wb(name, *parts):
    cmd('wb_command', '-' + name, *parts)

def fslvoxel(img):
    # FSL scaled voxels use a left-handed coordinate system.
    z = img.header.get_zooms()[:3]
    x = np.diag([*z, 1.0])
    if np.linalg.det(img.affine[:3,:3]) > 0:
        x[0, 0] = -z[0]
        x[0, 3] = (img.shape[0]-1) * z[0]
    return x

def surface(path, xyz, tri, structure, kind='ANATOMICAL'):
    da = nb.gifti.GiftiDataArray
    geo = nb.gifti.GiftiImage(darrays=[
        da(np.asarray(xyz, np.float32), intent='NIFTI_INTENT_POINTSET'),
        da(np.asarray(tri, np.int32), intent='NIFTI_INTENT_TRIANGLE')])
    nb.save(geo, path)
    wb('set-structure', path, structure, '-surface-type', kind)

def metric(path, v, structure):
    nb.save(nb.gifti.GiftiImage(darrays=[nb.gifti.GiftiDataArray(
        np.asarray(v, np.float32), intent='NIFTI_INTENT_SHAPE')]), path)
    wb('set-structure', path, structure)

def col(p):
    return nb.load(p).darrays[0].data

def verify_gifti(p, nv, nt):
    obj = nb.load(p)
    require(len(obj.darrays)==nt and all(a.data.size==nv and np.isfinite(a.data).all() for a in obj.darrays), p)
    require(any(np.any(a.data) for a in obj.darrays), 'All-zero output: '+str(p))

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check',action='store_true',help='Only verify input geometry, dependencies and template hashes.')
    args=parser.parse_args()
    out=Path(env['OUT']).resolve()
    d=out/'func'
    fs=Path(env['SUBJECTS_DIR']).resolve()/env['FS_SUBJECT']
    hcp=Path(env['HCPPIPEDIR']).resolve()
    atlas=hcp/'global/templates/standard_mesh_atlases'
    gray=hcp/'global/templates/91282_Greyordinates'
    template=gray/'91282_Greyordinates.dscalar.nii'
    reg=env['SURFACE_REG']
    require(reg in ('MSMSulc','FS'), 'Unsupported SURFACE_REG')
    if reg=='MSMSulc':
        from msm_hocr import resolve as resolve_msm, SHA
        executable,msm_env=resolve_msm(Path(env.get('TOOLS',hcp.parent)),env['FSLDIR'])
    manifest=next((hcp/('surface-'+s+'.sha256') for s in ['full','core'] if (hcp/('surface-'+s+'.sha256')).is_file()),None)
    require(manifest,'Install HEAD surface template archive under HCPPIPEDIR')
    for line in manifest.read_text().splitlines():
        digest,key=line.split('  ',1)
        require(hashlib.sha256((hcp/key).read_bytes()).hexdigest()==digest,'Bad template '+key)
    bold=d/'clean_native.nii.gz'
    mni=d/'clean_mni.nii.gz'
    mask=d/'func_mask.nii.gz'
    bold_qc=json.loads((d/'qc.json').read_text(encoding='utf-8'))
    from bold_regression import verify, surface_binding
    verify(d,bold_qc)
    if env.get('BOLD_SDC') and bold_qc.get('sdc'):
        require(env['BOLD_SDC']==bold_qc['sdc'], 'Surface SDC mode differs from volume')
    run=d/bold_qc['work_dir']
    require(run.resolve().parent==d.resolve() and (run/'qc.json').samefile(d/'qc.json'),
            'BOLD run and published QC differ')
    for image in (bold,mni,mask,d/'func2t1.mat'):
        require(image.samefile(run/image.name),'BOLD output does not match the run: '+image.name)
    n, m, t, brain, orig, roi, grayvol=map(nb.load,[bold,mni,env['T1'],env['T1BRAIN'],fs/'mri/orig.mgz',mask,gray/'Atlas_ROIs.2.nii.gz'])
    for first,second in [(n,roi),(t,brain),(m,grayvol)]:
        require(first.shape[:3]==second.shape and np.allclose(first.affine,second.affine,atol=.001),
                f'Incompatible grids: {first.get_filename()} vs {second.get_filename()}')
    require(len(n.shape)==len(m.shape)==4 and n.shape[3]==m.shape[3]>1, 'Mismatch in time series length')
    nt=n.shape[3]
    def tr_seconds(im):
        return float(im.header.get_zooms()[3])*{'sec':1.,'msec':.001,'usec':1e-6,'unknown':1.}[im.header.get_xyzt_units()[1]]
    tr=tr_seconds(n)
    require(0<tr<60 and np.isclose(tr,tr_seconds(m)), 'Invalid or incompatible TR')
    require(nt==bold_qc['n_volumes'] and np.isclose(tr,bold_qc['tr_s']), 'BOLD QC mismatch')
    native_to_t1=np.loadtxt(d/'func2t1.mat')
    require(native_to_t1.shape==(4,4) and np.isfinite(native_to_t1).all() and np.linalg.det(native_to_t1[:3,:3])>0,'Invalid FLIRT matrix')
    # FreeSurfer tkregister RAS -> anatomical scanner RAS -> native BOLD scanner RAS.
    tk_to_t1=orig.affine @ np.linalg.inv(orig.header.get_vox2ras_tkr())
    t1_to_epi=n.affine @ np.linalg.inv(fslvoxel(n)) @ np.linalg.inv(native_to_t1) @ fslvoxel(t) @ np.linalg.inv(t.affine)
    for h in ('lh','rh'):
        for key in ('white','pial','sphere.reg','sphere','sulc','thickness'):
            p=fs/'surf'/(h+'.'+key);require(p.is_file(),p)
    if args.check:
        print('Inputs and templates checked',reg,nt,tr); return
    final=out/'surface'
    require(not final.exists(),'Refusing to overwrite existing surface directory: '+str(final))
    work=Path(tempfile.mkdtemp(dir=out,prefix='.surface-'))
    native=work/'native'; avg=work/'fsaverage'; lr=work/'fsLR32k'; tmp=work/'scratch'
    for p in [native,avg,lr,tmp]:p.mkdir()
    qc=dict(subject=env['FS_SUBJECT'],method=reg,TR_s=tr,frames=nt,template_manifest=manifest.name,
            bold_run=run.name,intensity_scaling=bold_qc.get('intensity_scaling',{'method':'legacy_fslmaths_ing'}),
            surface_smoothing_fwhm_mm=2,MSMAll=False,DeDrift=False,
            workbench=subprocess.check_output(['wb_command','-version'],text=True).strip(),
            native_to_T1_FLIRT=native_to_t1.tolist(),tkRAS_to_T1_scanner=tk_to_t1.tolist(),
            T1_scanner_to_EPI_scanner=t1_to_epi.tolist(),hemispheres={})
    for H,structure in [('L','CORTEX_LEFT'),('R','CORTEX_RIGHT')]:
        side=H.lower()+'h'
        def f(name):return str(fs/'surf'/(side+'.'+name))
        def src(name):return native/(H+'.'+name)
        def temp(name):return tmp/(H+'.'+name)
        white,tri=io.read_geometry(f('white'))
        pial,pfaces=io.read_geometry(f('pial'))
        require(np.array_equal(tri,pfaces),'Different white and pial topology')
        nv=len(white)
        for name,xyz in [('white',white),('pial',pial),('mid',(white+pial)/2)]:
            surf_t1=apply_affine(tk_to_t1,xyz)
            surface(src(name+'.surf.gii'),surf_t1,tri,structure)
            surface(temp(name+'.surf.gii'),apply_affine(t1_to_epi,surf_t1),tri,structure)
        mid=src('mid.surf.gii')
        for key in ('sphere.reg','sphere'):
            xyz,st=io.read_geometry(f(key))
            require(len(xyz)==nv,'Incompatible FreeSurfer sphere')
            surface(src(key+'.surf.gii'),xyz,st,structure,'SPHERICAL')
        cortex=src('cortex.shape.gii')
        metric(cortex,abs(io.read_morph_data(f('thickness')))>0,structure)
        wb('metric-fill-holes',mid,cortex,cortex)
        wb('metric-remove-islands',mid,cortex,cortex)
        bad=src('missing.shape.gii')
        wb('volume-to-surface-mapping',bold,temp('mid.surf.gii'),temp('raw.func.gii'),
           '-ribbon-constrained',temp('white.surf.gii'),temp('pial.surf.gii'),
           '-voxel-subdiv','3','-volume-roi',mask,'-bad-vertices-out',bad)
        c=col(cortex)>0
        missed=float(np.mean(col(bad)[c]>0))
        require(np.isfinite(missed) and missed<.5, 'Check native BOLD/T1 registration and mask')
        wb('metric-dilate',temp('raw.func.gii'),mid,10,temp('filled.func.gii'),
           '-bad-vertex-roi',bad,'-data-roi',cortex,'-nearest')
        signal=src('rest.func.gii')
        wb('metric-mask',temp('filled.func.gii'),cortex,signal)
        verify_gifti(signal,nv,nt)
        fs_sphere=atlas/('fs_'+H)/f'fsaverage.{H}.sphere.164k_fs_{H}.surf.gii'
        fs_bridge=atlas/('fs_'+H)/f'fs_{H}-to-fs_LR_fsaverage.{H}_LR.spherical_std.164k_fs_{H}.surf.gii'
        lr_sphere=atlas/f'{H}.sphere.32k_fs_LR.surf.gii'
        initial=src('sphere.fsLR.surf.gii')
        wb('surface-sphere-project-unproject',src('sphere.reg.surf.gii'),fs_sphere,fs_bridge,initial)
        registered=initial
        if reg=='MSMSulc':
            sulc=src('sulc.shape.gii')
            metric(sulc,-io.read_morph_data(f('sulc')),structure)
            wb('surface-affine-regression',src('sphere.surf.gii'),initial,temp('rot.mat'))
            wb('surface-apply-affine',src('sphere.surf.gii'),temp('rot.mat'),temp('rot.surf.gii'))
            wb('surface-modify-sphere',temp('rot.surf.gii'),100,temp('rot.surf.gii'))
            qc['msm_hocr']=dict(binary=executable.name,sha256=SHA,method='HOCR',config='MSMSulcStrainFinalconf')
            cmd(executable,'--conf='+str(hcp/'MSMConfig/MSMSulcStrainFinalconf'),
                '--inmesh='+str(temp('rot.surf.gii')),
                '--refmesh='+str(atlas/f'fsaverage.{H}_LR.spherical_std.164k_fs_LR.surf.gii'),
                '--indata='+str(sulc),'--refdata='+str(atlas/f'{H}.refsulc.164k_fs_LR.shape.gii'),
                '--out='+str(temp('msm.')),'--verbose',child_env=msm_env)
            registered=src('sphere.MSMSulc.surf.gii')
            shutil.copyfile(temp('msm.sphere.reg.surf.gii'),registered)
            wb('set-structure',registered,structure,'-surface-type','SPHERICAL')
        for folder,current,target,number in [(avg,src('sphere.reg.surf.gii'),fs_sphere,163842),(lr,registered,lr_sphere,32492)]:
            newmid=folder/f'{H}.mid.surf.gii'
            newmetric=folder/f'{H}.rest.func.gii'
            new_roi=folder/f'{H}.valid.shape.gii'
            wb('surface-resample',mid,current,target,'BARYCENTRIC',newmid)
            wb('metric-resample',signal,current,target,'ADAP_BARY_AREA',newmetric,
               '-area-surfs',mid,newmid,'-current-roi',cortex,'-valid-roi-out',new_roi)
            if folder==lr:
                model_roi=gray/f'{H}.atlasroi.32k_fs_LR.shape.gii'
                wb('metric-mask',newmetric,model_roi,newmetric)
                wb('metric-mask',new_roi,model_roi,new_roi)
                wb('metric-smoothing',newmid,newmetric,2,lr/f'{H}.rest.sm2.func.gii',
                   '-fwhm','-roi',new_roi)
                verify_gifti(lr/f'{H}.rest.sm2.func.gii',number,nt)
            verify_gifti(newmetric,number,nt)
        qc['hemispheres'][H]=dict(native_vertices=nv,cortex_vertices=int(c.sum()),
            missing_before_fill_fraction=missed,fsaverage_vertices=163842,fsLR_vertices=32492,
            fsLR_valid=int(np.count_nonzero(col(lr/f'{H}.valid.shape.gii'))))
    dt=work/'rest.91k.dtseries.nii'
    wb('cifti-create-dense-from-template',template,dt,'-series',tr,0,'-volume-all',mni,
       '-metric','CORTEX_LEFT',lr/'L.rest.sm2.func.gii','-metric','CORTEX_RIGHT',lr/'R.rest.sm2.func.gii')
    ci=nb.load(dt,mmap=False)
    require(ci.shape==(nt,91282) and np.isclose(ci.header.get_axis(0).step,tr),'CIFTI dimension or TR mismatch')
    axis=ci.header.get_axis(1)
    # Oxford distributes this atlas as CIFTI-1. Convert only the scratch copy for nibabel.
    check_template=tmp/'atlas_v2.dscalar.nii'
    wb('file-convert','-cifti-version-convert',template,2,check_template)
    require(axis==nb.load(check_template).header.get_axis(1),'CIFTI template mismatch')
    vals=np.asarray(ci.dataobj)
    require(np.isfinite(vals).all() and np.any(vals[:,axis.volume_mask]),'Invalid CIFTI volume')
    shape=ci.shape
    qc['grayordinates']=dict(total=shape[1],volume=int(axis.volume_mask.sum()),surface=int(axis.surface_mask.sum()))
    qc['volume_nonzero_fraction']=float(np.mean(np.any(vals[:,axis.volume_mask]!=0,axis=0)))
    varying=np.ptp(vals,axis=0)>0
    qc['temporal_coverage_by_structure']={name:float(varying[sl].mean()) for name,sl,_ in axis.iter_structures()}
    del vals, ci, axis
    if bold_qc.get('sdc'):
        qc.update(sdc=bold_qc['sdc'],sdc_applied=bold_qc['sdc']!='none')
    qc.update(nuisance=bold_qc['nuisance'],**surface_binding(work))
    (work/'qc.json').write_text(json.dumps(qc,indent=2,allow_nan=False)+'\n')
    shutil.rmtree(tmp)
    work.rename(final)
    print('Validated:',final,shape,reg,flush=True)

if __name__=='__main__':
    os.umask(0o077)
    main()
