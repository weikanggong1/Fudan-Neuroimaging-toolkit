"""Add a TOF branch to a completed visit without reopening its processing state."""
from pathlib import Path
import argparse, os, json, shutil, fcntl
from datetime import datetime
from mra import discover, process, preflight
from finish_mni import resolve, digest, validate_mra_native
from mni import produce,index,dump
from check_mni import verify


def now():
    return datetime.now().astimezone().isoformat(timespec='seconds')


def extend(session,source,out,tools,threads=8,device='cpu'):
    session,source,out,tools=map(lambda p:Path(p).resolve(),(session,source,out,tools))
    if not (session.is_dir() and source.is_dir() and
            session.parts[-2:]==out.parts[-2:]==source.parts[-2:] and
            session.parent.name.startswith('sub-') and session.name.startswith('ses-')):
        raise ValueError('Mismatched subject/session or missing inputs')
    if any(p==out or p in out.parents or out in p.parents for p in (session,source)):
        raise ValueError('Use an independent output root')
    logs=out/'logs'
    logs.mkdir(parents=True,exist_ok=True)
    with (logs/'.mra.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        path=discover(session)
        done=logs/'mra.done.json'
        skip=logs/'mra.missing.json'
        if path is None:
            if done.exists() or (out/'mra').exists():raise ValueError('Source changed')
            dump(skip,dict(step='mra',status='missing',reason='No eligible 3D TOF source volume'))
            print('Missing eligible angiogram. No image or metric imputed.')
            return
        if skip.exists():raise ValueError('Input inventory changed. Use a new root.')
        preflight(tools)
        if not (source/'logs/anat.done.json').is_file():raise ValueError('Anatomy receipt required')
        anat=source/'anat'
        warp=resolve(source,'anat/T1_to_MNI_warp.nii.gz')
        target=out/'mni/transforms/anat'/warp.name
        target.parent.mkdir(parents=True,exist_ok=True)
        if not target.exists():
            temporary=target.with_suffix('.writing')
            shutil.copyfile(warp,temporary)
            temporary.replace(target)
        if digest(target)!=digest(warp):raise ValueError('Wrong T1 deformation')
        start=now()
        if not (out/'mra').exists():
            process(session,out/'mra',tools,threads,anat=anat,device=device)
        q=json.loads((out/'mra/qc.json').read_text())
        for name,src in [('source',path),('t1',anat/'T1.nii.gz'),('t1_mask',anat/'T1_mask.nii.gz')]:
            if q[name+'_sha256']!=digest(src):raise ValueError('Input hash changed: '+name)
        if done.exists():
            rec=json.loads(done.read_text())
            validate_mra_native(out,rec)
            if rec['warp_sha256']!=digest(warp):raise ValueError('Warp changed')
        else:
            rec=dict(step='mra',start=start,end=now(),checked='mra/qc.json',files=validate_mra_native(out),
                     warp_sha256=digest(warp),anat_receipt_sha256=digest(source/'logs/anat.done.json'))
            dump(done,rec)
        produce('mra',out,tools)
        if index(out/'mni')!=4:raise ValueError('Expected four MRA maps')
        verify(out,['mra'])
        dump(logs/'mra.verified.json',dict(status='complete',time=now(),maps=4,
                                          receipt_sha256=digest(done),index_sha256=digest(out/'mni/voxelwise.tsv')))


if __name__=='__main__':
    os.umask(0o077)
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('session','source','out','tools'):
        p.add_argument('--'+key,required=True,type=Path)
    p.add_argument('--threads',type=int,default=8)
    p.add_argument('--device',choices=['cpu','cuda'],default='cpu')
    extend(**vars(p.parse_args()))
