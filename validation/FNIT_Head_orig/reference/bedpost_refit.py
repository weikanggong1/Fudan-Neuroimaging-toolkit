"""Refit rare nonfinite CPU BEDPOSTX voxels with a different initialization.

Run after BEDPOSTX and before its normal pipeline validation, from the bedpost
directory or with --bedpost DIR. --check-only never writes or calls FSL.
"""
import argparse
import datetime
import hashlib
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess

import nibabel as nb
import numpy as np

SAMPLES = tuple(f'{k}{i}samples' for k in ('th','ph','f') for i in (1,2,3))
PARAMS = ['--nf=3','--fudge=1','--bi=3000','--nj=1250','--se=25']


def require(test, reason):
    if not test:
        raise ValueError(str(reason))


def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda:stream.read(1<<20),b''):
            h.update(chunk)
    return h.hexdigest()


def now():
    return datetime.datetime.now().astimezone().isoformat(timespec='seconds')


def write(path,obj):
    with path.open('x',encoding='utf-8') as f:
        json.dump(obj,f,indent=2,allow_nan=False)
        f.write('\n')


def image(path,mask,extra=()):
    im=nb.load(path)
    require(im.shape==mask.shape+extra and np.allclose(im.affine,mask.affine,rtol=0,atol=.001),
            'BEDPOSTX grid mismatch '+str(path))
    return im,np.asanyarray(im.dataobj)


def inspect(root):
    src=root/'input.bedpostX'
    require(src.is_dir() and not src.is_symlink(),'Expected a real input.bedpostX directory')
    mask=nb.load(root/'input/nodif_brain_mask.nii.gz')
    m=np.asanyarray(mask.dataobj)
    require(m.ndim==3 and np.isfinite(m).all() and np.all((m==0)|(m==1)) and m.any(),'Invalid brain mask')
    brain=m>0
    bad=np.zeros(mask.shape,bool)
    counts={}
    for name in SAMPLES:
        path=src/f'merged_{name}.nii.gz'
        require(not path.is_symlink(),'Linked output '+path.name)
        _,a=image(path,mask,(50,))
        invalid=~np.isfinite(a)
        counts[path.name]=int(invalid.sum())
        bad|=invalid.any(axis=3)
        del a,invalid
    n=int(bad.sum())
    limit=min(16,max(1,int(brain.sum())//10000))
    info=dict(status='needs_refit' if n else 'clean',mask_voxels=int(brain.sum()),
              shape=mask.shape+(50,),files=9,nonfinite_by_file=counts,
              original_nonfinite=sum(counts.values()),invalid_voxels=n,limit=limit)
    if not n:
        return info,mask,brain,bad
    require(not (bad & ~brain).any(),'Nonfinite samples outside brain')
    require(n<=limit,f'Nonfinite voxels {n} exceed sparse refit limit {limit}')
    require(os.environ.get('ENGINE','cpu')=='cpu','Only CPU BEDPOSTX refits are supported')
    lines=[shlex.split(line) for line in (src/'commands.txt').read_text().splitlines()]
    require(len(lines)==mask.shape[2] and len(lines[0])==10,'Wrong slice count or command length')
    options=lines[0][3:-1]
    require(options in [PARAMS+['--model=1'],PARAMS+['--model=2']],'Unrecognized BEDPOSTX model or options')
    model=int(options[-1][-1])
    require(os.environ.get('BEDPOSTX_MODEL',str(model))==str(model),'BEDPOSTX model conflict')
    require('gpu' not in lines[0][0].lower() and
            all(row==lines[0][:2]+[str(i)]+options+['--cnonlinear'] for i,row in enumerate(lines)),
            'Expected uniform CPU --cnonlinear slice commands')
    if (root/'parallel.txt').exists():
        require('engine=bedpostx' in (root/'parallel.txt').read_text().splitlines(),'Not a CPU run')
    _,copy=image(src/'nodif_brain_mask.nii.gz',mask)
    require(np.array_equal(copy,m),'Input and output masks differ')
    for tag in ('bvals','bvecs'):
        require(np.array_equal(np.loadtxt(root/'input'/tag),np.loadtxt(src/tag)),'Changed '+tag)
    data=nb.load(root/'input/data.nii.gz')
    require(data.ndim==4 and data.shape[:3]==mask.shape and np.allclose(data.affine,mask.affine,atol=.001,rtol=0)
            and np.loadtxt(src/'bvals').size==data.shape[-1]
            and np.loadtxt(src/'bvecs').shape==(3,data.shape[-1]),'Input DWI grid or gradients mismatch')
    info.update(engine='cpu',bedpostx_model=model,options=options,refit_ijk=np.argwhere(bad).tolist(),
                original_command=lines[0],commands_sha256=sha(src/'commands.txt'))
    return info,mask,brain,bad


def run(cmd,log):
    with log.open('ab') as f:
        subprocess.run(cmd,check=True,stdout=f,stderr=subprocess.STDOUT,
                       env=dict(os.environ,FSLOUTPUTTYPE='NIFTI_GZ',OMP_NUM_THREADS='1',OMP_THREAD_LIMIT='1'))


def rebuild(root,info,mask,brain,bad):
    src=root/'input.bedpostX'
    inputs=root/'input'
    work=root/'refit'
    old=work/'original.bedpostX'
    new=work/'candidate.bedpostX'
    fit=work/'xf_nonlinear'
    fsl=Path(os.environ['FSLDIR']).resolve()/'bin'
    tools=('xfibres','fslmaths','make_dyadic_vectors','maskdyads')
    require(all((fsl/name).is_file() for name in tools),'FSL tools missing')
    require(not any(f.is_symlink() for f in src.iterdir()),'Unexpected top-level symlink in BEDPOSTX output')
    files={p.name:sha(p) for p in src.glob('*.nii.gz')}
    required=['mean_S0samples','mean_dsamples']
    if info['bedpostx_model']==2:required.append('mean_d_stdsamples')
    require(all(name+'.nii.gz' in files for name in required),'Missing model-specific means')
    info.update(start=now(),original_path=str(old),source_script=sha(Path(__file__)),
                input_sha256={k:sha(inputs/k) for k in ('data.nii.gz','nodif_brain_mask.nii.gz','bvals','bvecs')},
                input_directory=str(inputs.resolve()),before_sha256=files,fsl_bin=str(fsl),
                modification='--nonlinear instead of --cnonlinear on failed voxel union only')
    work.mkdir(mode=0o700)
    write(work/'before.json',info)
    new.mkdir()
    for f in src.iterdir():
        if f.name.startswith(('dyads','merged_','mean_')):continue
        if f.is_dir():shutil.copytree(f,new/f.name,symlinks=True)
        else:shutil.copy2(f,new/f.name)
    retry=work/'retry_mask.nii.gz'
    nb.save(nb.Nifti1Image(bad.astype('u1'),mask.affine),retry)
    def cmd(tool,*args):
        argv=[str(fsl/tool),*map(str,args)]
        with (work/'commands.jsonl').open('a') as f:f.write(json.dumps(argv)+'\n')
        run(argv,work/'fsl.log')
    cmd('xfibres','--data='+str(inputs/'data'),'--mask='+str(retry),'-b',inputs/'bvals','-r',inputs/'bvecs',
        '--forcedir','--logdir='+str(fit),*info['options'],'--nonlinear')
    def patch(name,posterior=False):
        filename=name+'.nii.gz'
        target=('merged_' if posterior else '')+filename
        extra=(50,) if posterior else ()
        im,a=image(src/target,mask,extra)
        _,b=image(fit/filename,mask,extra)
        require(np.isfinite(b).all(),'Invalid refitted '+filename)
        v=np.array(a,copy=True)
        v[bad]=b[bad]
        require(np.isfinite(v).all() and np.array_equal(v[bad],b[bad]),'Invalid replacement '+target)
        nb.save(nb.Nifti1Image(v,im.affine,im.header.copy()),new/target)
        _,saved=image(new/target,mask,extra)
        require(np.array_equal(saved,v),'Round-trip error '+target)
        return saved
    total=np.zeros((int(brain.sum()),50),np.float64)
    for name in SAMPLES:
        v=patch(name,True)
        if name.startswith('f'):
            require(v.min()>=0 and v.max()<=1,'Out-of-range fibre fraction')
            total+=v[brain]
        del v
        cmd('fslmaths',new/f'merged_{name}','-Tmean',new/f'mean_{name}')
    require(total.max()<=1.00001,'Fibre fractions sum above one')
    for name in required:patch(name)
    cmd('fslmaths',new/'mean_f1samples','-add',new/'mean_f2samples','-add',new/'mean_f3samples',new/'mean_fsumsamples')
    for i in (1,2,3):
        cmd('make_dyadic_vectors',new/f'merged_th{i}samples',new/f'merged_ph{i}samples',
            new/'nodif_brain_mask',new/f'dyads{i}')
        if i>1:
            cmd('maskdyads',new/f'dyads{i}',new/f'mean_f{i}samples')
            cmd('fslmaths',new/f'mean_f{i}samples','-div',new/'mean_f1samples',work/f'ratio{i}')
            cmd('fslmaths',new/f'dyads{i}_thr0.05','-mul',work/f'ratio{i}',new/f'dyads{i}_thr0.05_modf{i}')
    require({p.name for p in new.iterdir()}=={p.name for p in src.iterdir()},'Incomplete or unexpected candidate outputs')
    for name,before in files.items():
        require(sha(src/name)==before,'Source changed during refit '+name)
        im=nb.load(src/name)
        _,a=image(src/name,mask,im.shape[3:])
        _,v=image(new/name,mask,im.shape[3:])
        require(np.isfinite(v).all() and np.array_equal(v[~bad],a[~bad]),'Invalid candidate or changed healthy voxels '+name)
        del a,v
    require(all(sha(inputs/k)==digest for k,digest in info['input_sha256'].items()),'DWI inputs changed during refit')
    info.update(status='refitted',end=now(),remaining_nonfinite=0,other_voxels_identical=True,
                maximum_fraction_sum=float(total.max()),retry_mask_sha256=sha(retry),
                after_sha256={name:sha(new/name) for name in files},commands_log_sha256=sha(work/'commands.jsonl'))
    write(work/'candidate.json',info)
    src.rename(old)
    try:
        new.rename(src)
        (work/'candidate.json').rename(work/'verified.json')
    except BaseException:
        if src.exists() and not new.exists():src.rename(new)
        old.rename(src)
        raise
    return info


def process(directory='.',check_only=False):
    import fcntl
    root=Path(directory).resolve(strict=True)
    fd=os.open(root,os.O_RDONLY|os.O_DIRECTORY)
    try:
        fcntl.flock(fd,(fcntl.LOCK_SH if check_only else fcntl.LOCK_EX)|fcntl.LOCK_NB)
        info,mask,brain,bad=inspect(root)
        if check_only or not bad.any():return info
        return rebuild(root,info,mask,brain,bad)
    finally:
        os.close(fd)


if __name__=='__main__':
    os.umask(0o077)
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--bedpost','--dir',type=Path,default=Path.cwd(),help='Parent of input and input.bedpostX')
    p.add_argument('--check-only',action='store_true',help='Report eligible failures without writing files')
    args=p.parse_args()
    print(json.dumps(process(args.bedpost,args.check_only),indent=2,allow_nan=False),flush=True)
