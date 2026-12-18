"""Select a T1 affine before FNIRT. Preserve standard full-head grids and audit failed initialization."""
from pathlib import Path
import json,os,subprocess as sp,tempfile,shutil,hashlib
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import nibabel as nb

OXFORD={
    'bb_fnirt.cnf':'41e2f1b068e4841c8f6d7934375651fbe2cf2e66ac40da3d21f3fbb9b9576e37',
    'MNI152_T1_1mm_brain_mask.nii.gz':'4e599d7d0bd843251bb24391b0ddc636b73216f12a9ccc017a34cb0d17e287e4',
    'MNI152_T1_1mm_brain_mask_dil_GD7.nii.gz':'1365d6747d6878501f97551ce44f143f1662b9dce3ab3f362243e5a456c5725d',
}

def registration_resources():
    mm=os.environ.get('HEAD_T1_FNIRT_MM','1')
    if mm not in ('1','2'):
        raise ValueError('HEAD_T1_FNIRT_MM must be 1 or 2')
    mm=int(mm)
    fs=Path(os.environ['FSLDIR'])
    std=fs/'data/standard'
    paths=dict(reference=std/f'MNI152_T1_{mm}mm.nii.gz',
               brain=std/f'MNI152_T1_{mm}mm_brain.nii.gz')
    if mm==1:
        upstream=Path(os.environ['TOOLS'])/'ukb_oxford_1_9_2'
        paths.update(config=upstream/'bb_fnirt.cnf',
                     mask=upstream/'MNI152_T1_1mm_brain_mask.nii.gz',
                     refmask=upstream/'MNI152_T1_1mm_brain_mask_dil_GD7.nii.gz')
    else:
        paths.update(config=fs/'etc/flirtsch/T1_2_MNI152_2mm.cnf',
                     mask=std/'MNI152_T1_2mm_brain_mask.nii.gz',
                     refmask=std/'MNI152_T1_2mm_brain_mask_dil.nii.gz')
    expected=np.diag([-float(mm),mm,mm,1.])
    expected[:3,3]=[90.,-126.,-72.]
    dims=(182//mm,218//mm,182//mm)
    files={}
    for name,path in paths.items():
        digest=hashlib.sha256(path.read_bytes()).hexdigest()
        if mm==1 and path.name in OXFORD and digest!=OXFORD[path.name]:
            raise ValueError('Unexpected Oxford registration resource '+path.name)
        files[name]=dict(name=path.name,sha256=digest)
        if name!='config':
            obj=nb.load(path)
            if obj.shape!=dims or not np.allclose(obj.affine,expected,rtol=0,atol=.001):
                raise ValueError('Registration reference grid mismatch '+path.name)
    return paths,dict(implementation='BIP-1.9.2' if mm==1 else 'FSL-legacy',
                      resolution_mm=mm,shape=list(dims),inputs=files,
                      interpolation='spline' if mm==1 else 'FSL default')

def run(*cmd):
    sp.run(list(map(str,cmd)),check=True)

def mask_size(source):
    im=nb.load(source)
    return float(np.count_nonzero(np.asanyarray(im.dataobj)>.5)*abs(np.linalg.det(im.affine[:3,:3]))/1000.)

def evaluate(folder,cropped,level,brain_mask,ref):
    folder.mkdir()
    full=Path.cwd()/'T1_iso.nii.gz'
    prefix=folder/'bet'
    if cropped is not None:
        run('bet',cropped,folder/'brain','-R','-m','-f',str(level))
        run('flirt','-in',folder/'brain_mask','-ref',full,'-applyxfm','-usesqform','-interp','nearestneighbour','-out',folder/'bet_mask')
        run('fslmaths',full,'-mas',folder/'bet_mask',prefix)
    else:
        run('bet',full,prefix,'-R','-m')
    size=mask_size(folder/'bet_mask.nii.gz')
    info=dict(strategy='whole' if cropped is None else 'robustfov',threshold=level,volume_ml=size,accepted=False)
    if not 600<size<2200:
        info['reason']='BET volume outside initialization range'
        return info
    affine=folder/'linear.mat'
    extra=[] if cropped is None else ['-searchrx','-25','25','-searchry','-25','25','-searchrz','-25','25']
    run('flirt','-in',prefix,'-ref',ref,'-dof','12','-cost','corratio','-omat',affine,*extra)
    run('flirt','-in',folder/'bet_mask','-ref',ref,'-applyxfm','-init',affine,
        '-interp','nearestneighbour','-out',folder/'mapped')
    a=np.asanyarray(nb.load(folder/'mapped.nii.gz').dataobj)>.5
    b=np.asanyarray(nb.load(brain_mask).dataobj)>.5
    m=np.loadtxt(affine)[:3,:3]
    alignment=np.diag(m)/np.linalg.norm(m,axis=0)
    dice=float(2*(a&b).sum()/(a.sum()+b.sum()))
    det=float(np.linalg.det(m))
    info.update(dice=dice,cosines=alignment.tolist(),determinant=det,
        accepted=bool(.55<det<2.2 and dice>=.85 and np.all(alignment>.60)))
    return info

def main():
    out=Path(os.environ['OUT'])
    files,registration=registration_resources()
    ref=files['brain']
    brain_mask=files['mask']
    archive=out/'mni'
    archive.mkdir(exist_ok=True)
    assert Path.cwd()==out/'anat'
    os.environ.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
    with tempfile.TemporaryDirectory(prefix='.affine-',dir=archive) as wk:
        work=Path(wk)
        try:
            fits={'full':evaluate(work/'full',None,.5,brain_mask,ref)}
        except (sp.CalledProcessError,OSError,ValueError,np.linalg.LinAlgError) as exc:
            # An outright BET/FLIRT failure also needs the robustfov retry.
            fits={'full':dict(accepted=False,error=str(exc))}
        if not fits['full']['accepted']:
            crop=work/'crop.nii.gz'
            run('robustfov','-i','T1_iso','-r',crop,'-m',work/'crop2full.mat')
            levels=(.36,.45,.55)
            with ThreadPoolExecutor(max_workers=min(len(levels),max(1,int(os.environ.get('NTHREADS',1))))) as pool:
                tasks={str(f):pool.submit(evaluate,work/str(f),crop,f,brain_mask,ref) for f in levels}
                for k,f in tasks.items():
                    try:fits[k]=f.result()
                    except (sp.CalledProcessError,OSError,ValueError) as ex:fits[k]=dict(accepted=False,error=str(ex))
        chosen=max((k for k in fits if fits[k]['accepted']),key=lambda k:fits[k]['dice'],default=None)
        Path('affine_qc.json').write_text(json.dumps(dict(selected=chosen,attempts=fits,
            registration=registration),indent=2,allow_nan=False)+'\n')
        if chosen is None:raise ValueError('No reliable T1 initialization. See affine_qc.json')
        for source,destination in [('bet.nii.gz','T1_bet.nii.gz'),('bet_mask.nii.gz','T1_bet_mask.nii.gz'),('linear.mat','T1_to_MNI_linear.mat')]:
            shutil.copyfile(work/chosen/source,destination)
        print('T1 initialization',chosen,fits[chosen])
if __name__=='__main__':main()
