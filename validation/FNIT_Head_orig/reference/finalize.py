"""Recheck a completed visit, consolidate MNI images and confirm the CSV again."""
from reference_config import CONFIGURED, check_visit
from pathlib import Path
from datetime import datetime
import argparse, os, json, re
import nibabel as nb
import numpy as np
from finish_mni import finish, resolve, candidates, DISCARD
from check_mni import verify
if CONFIGURED:
    from check_table import check
    from rest_rows import COUNTS, VOLUME_IDS, SURFACE_IDS
    
def require(test,msg):
    if not test:raise ValueError(str(msg))

def scan(root):
    """Find published standard-space images accidentally left in a native directory."""
    offenders=[]
    # Include affine checks to catch an MNI grid even when the filename is opaque.
    for directory,dirs,files in os.walk(root,followlinks=False):
        here=Path(directory)
        if here==root:dirs[:]=[d for d in dirs if d not in ('mni',)]
        for filename in files:
            if not filename.endswith(('.nii','.nii.gz')):continue
            p=here/filename
            if filename.endswith('.dtseries.nii') and filename=='rest.91k.dtseries.nii':
                offenders.append(str(p.relative_to(root)));continue
            if filename.endswith(('.dscalar.nii','.dlabel.nii','.dtseries.nii')):continue
            im=nb.load(p)
            for mm,shape in [(1,(182,218,182)),(2,(91,109,91))]:
                affine=np.diag([-mm,mm,mm,1.]);affine[:3,3]=(90,-126,-72)
                if im.shape[:3]==shape and np.allclose(im.affine,affine,rtol=0,atol=.001):
                    offenders.append(str(p.relative_to(root)))
    return offenders

def finalize(root, tools, execute=False):
    root=root.resolve()
    require(re.fullmatch(r'sub-[A-Za-z0-9]+',root.parent.name) and re.fullmatch(r'ses-[A-Za-z0-9]+',root.name),root)
    check_visit(root)
    verified=check(root,tools) if CONFIGURED else None
    done={f.name[:-10] for f in (root/'logs').glob('*.done.json')}
    if CONFIGURED:
        counts=verified['network']['finite_by_field']
        for stage,keys in [('bold',VOLUME_IDS),('surface',SURFACE_IDS)]:
            if stage in done:
                for k in keys:require(counts[k]==COUNTS[k],f'Unverified network field {k}')
    verify(root,[])
    result=finish(root,execute=execute)
    if not execute:return result
    missing=[r for r,stage,role in candidates(root) if (root/r).exists() or (root/r).is_symlink()]
    require(not missing,missing)
    leftover=scan(root)
    require(not leftover,('MNI image outside mni/',leftover))
    after=None
    if CONFIGURED:
        after=check(root,tools)
        require(verified['sha256']==after['sha256'],'CSV changed while organizing outputs')
    doc=dict(time=datetime.now().astimezone().isoformat(timespec='seconds'),
             stages=sorted(done),layout=result,idp=after,mni_outside=leftover)
    target=root/'mni/finalized.json'
    stagefile=target.with_suffix('.partial')
    stagefile.write_text(json.dumps(doc,indent=2,ensure_ascii=False,allow_nan=False)+'\n')
    stagefile.replace(target)
    print('Validated final MNI directory and selected outputs',target,flush=True)
    return doc

if __name__=='__main__':
    os.umask(0o077)
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',required=True,type=Path)
    p.add_argument('--tools',required=True,type=Path)
    p.add_argument('--execute',action='store_true')
    args=p.parse_args()
    finalize(args.out,args.tools.resolve(),args.execute)
