"""Legacy FreeSurfer 6.0 surface-based BrainSegNotVentSurf on FNIT derivatives.

This is a separate historical measurement. Never substitute the volume-based
slot in a modern brainvol.stats cache. Optional reference is read-only.
"""
import measurement_schema as ms
import argparse
import json
import math
from pathlib import Path
import nibabel as nb
import numpy as np
import torch
from fnit.recon_all.mesh_stats_gpu import _surface
from volume_extra import emit,sha

DEVICE='cuda:0'
# FS 6.0 IsSubCorticalGray, including historical thalamic labels 9 and 48.
SUBCORTEX=(9,48,10,49,11,50,12,51,13,52,17,53,18,54,26,58,28,60,27,59)
CEREBELLUM=(7,8,46,47)
VESSELS=(30,62)
RIBBON_IDS=(0,2,3,41,42)
WM_OTHER=(77,251,252,253,254,255)


def member(array,ids):
    keys=torch.zeros(32768,dtype=torch.bool,device=DEVICE)
    keys[list(ids)]=True
    return keys[array.long()]


def integral_labels(path):
    img=nb.load(path)
    if (len(img.shape)!=3 or not np.allclose(img.header.get_zooms()[:3],1.,atol=1.e-6,rtol=0)
            or not np.isclose(abs(np.linalg.det(img.affine[:3,:3])),1.,atol=1.e-5)):
        raise ValueError('This historical definition requires 1 mm conformed data')
    x=torch.as_tensor(np.ascontiguousarray(img.dataobj,dtype=np.float32),device=DEVICE)
    if not torch.equal(x,x.round()) or x.min()<0 or x.max()>=32768:
        raise ValueError('Invalid segmentation labels in '+path.name)
    return img,x.int()


def check_surface(path):
    """Cross-check FNIT's native normal integration with independent signed tetrahedra."""
    measured=float(_surface(path,DEVICE))
    points,faces=nb.freesurfer.read_geometry(str(path))
    xyz=torch.as_tensor(points.astype('float64'),device=DEVICE)
    tri=torch.as_tensor(faces.astype('int64'),device=DEVICE)
    n=len(xyz)
    if not xyz.isfinite().all() or not len(tri) or tri.min()<0 or tri.max()>=n:
        raise ValueError('Invalid surface geometry '+path.name)
    left,right=tri.flatten(),tri.roll(-1,1).flatten()
    directed=(n*left+right).sort().values
    if ((directed[:-1]==directed[1:]).any() or
            not torch.equal(directed,(n*right+left).sort().values)):
        raise ValueError('Open or inconsistently oriented surface '+path.name)
    a,b,c=(xyz-xyz.mean(0))[tri].unbind(1)
    tetra=float((a*torch.linalg.cross(b,c,dim=1)).sum()/6.)
    if not math.isclose(measured,tetra,abs_tol=.05,rel_tol=1.e-6):
        raise ValueError('Independent enclosed volume check failed '+path.name)
    return dict(fnit_signed_mm3=measured,tetrahedra_signed_mm3=tetra,volume_mm3=abs(measured),
                check_abs_diff_mm3=abs(tetra-measured),faces=len(tri),vertices=n,sha256=sha(path))


def corrections(aseg,ribbon):
    fixed=torch.where(member(aseg,RIBBON_IDS),ribbon,aseg)
    count=lambda x:int(x.sum())
    numbers=dict(subcortical=count(member(fixed,SUBCORTEX)),
                 cerebellum=count(member(aseg,CEREBELLUM)),vessels=count(member(aseg,VESSELS)))
    for h,white,gray in (('lh',2,3),('rh',41,42)):
        numbers[h+'_gm_correction']=count((ribbon==gray)&~member(aseg,(0,white,gray)))
        numbers[h+'_wm_correction']=count((ribbon==white)&~member(fixed,(white,*WM_OTHER)))
    # Independent joint frequency table on raw input labels. Accumulate each
    # ribbon/aseg pair once, without constructing the corrected volume.
    bins=torch.bincount((ribbon.long()*32768+aseg.long()).flatten())
    independent=dict.fromkeys(numbers,0)
    codes=bins.nonzero().flatten()
    for code,n in zip(codes.tolist(),bins[codes].tolist()):
        r,a=divmod(code,32768)
        if a in SUBCORTEX:
            independent['subcortical']+=n
        elif a in CEREBELLUM:
            independent['cerebellum']+=n
        elif a in VESSELS:
            independent['vessels']+=n
        if r in (2,41) and a not in RIBBON_IDS and a not in WM_OTHER:
            independent['lh_wm_correction' if r==2 else 'rh_wm_correction']+=n
        if r==3 and a not in (0,2,3):
            independent['lh_gm_correction']+=n
        if r==42 and a not in (0,41,42):
            independent['rh_gm_correction']+=n
    if numbers!=independent:
        raise ArithmeticError('Contingency-table voxel correction check failed')
    return numbers


def direct_reference(root):
    subject=root/'subjects'/(root.parent.name+'_'+root.name)
    stats=subject/'stats/aseg.stats'
    if not ((subject/'scripts/recon-all.done').is_file() and stats.is_file()):
        return {'status':'unavailable'}
    rows=[line.split(',') for line in stats.read_text().splitlines()
          if line.startswith('# Measure BrainSegNotVentSurf,')]
    if len(rows)!=1 or rows[0][1].strip()!='BrainSegVolNotVentSurf':
        return {'status':'no_independent_aseg_stats_measure'}
    return {'status':'reported','mm3':float(rows[0][-2])}


@torch.no_grad()
def compute(native,out,reference=None):
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA required')
    for src in (native,reference):
        if src is not None and src.resolve() in (out.resolve(),*out.resolve().parents):
            raise ValueError('Output must be separate from input derivatives')
    if reference and (native.name!=reference.name or
                      native.parent.name.removesuffix('-FNIT')!=reference.parent.name):
        raise ValueError('Different visit')
    torch.cuda.set_device(0)
    torch.cuda.set_per_process_memory_fraction(min(.9,3.6e9/torch.cuda.get_device_properties(0).total_memory),0)
    torch.backends.cuda.matmul.allow_tf32=True
    torch.backends.cudnn.allow_tf32=True
    root=native/'anat/recon'
    if not json.loads((root/'mesh_report.json').read_text()).get('all_paths_present'):
        raise ValueError('Incomplete FNIT mesh profile')
    paths=[root/'mri'/filename for filename in ('aseg.presurf.mgz','ribbon.mgz')]
    ia,a=integral_labels(paths[0])
    ir,r=integral_labels(paths[1])
    if ia.shape!=ir.shape or not np.allclose(ia.affine,ir.affine,atol=1.e-4,rtol=0):
        raise ValueError('Ribbon and presurface label grids differ')
    if set(r.unique().tolist())!=set(RIBBON_IDS):
        raise ValueError('Expected nonempty bilateral FreeSurfer ribbon classes')
    correction=corrections(a,r)
    del a,r
    surfaces={}
    cortex={}
    extras=sum(correction[x] for x in ('cerebellum','subcortical','vessels'))
    simplified=extras
    for h in ('lh','rh'):
        white=check_surface(root/'surf'/(h+'.white'))
        pial=check_surface(root/'surf'/(h+'.pial'))
        surfaces[h]=dict(white=white,pial=pial)
        if white['fnit_signed_mm3']*pial['fnit_signed_mm3']<=0:
            raise ValueError('A hemisphere has inconsistent winding')
        gm,wm=correction[h+'_gm_correction'],correction[h+'_wm_correction']
        cortex[h+'_gray']=pial['volume_mm3']-white['volume_mm3']-gm
        cortex[h+'_white']=white['volume_mm3']-wm
        simplified+=abs(pial['tetrahedra_signed_mm3'])-gm-wm
    total=math.fsum(cortex.values())+extras
    if min(cortex.values())<=0 or not math.isclose(total,simplified,abs_tol=.1,rel_tol=1.e-6):
        raise ArithmeticError('Failed independent surface volume check')
    audit=dict(formula='FreeSurfer v6.0.0 ComputeBrainVolumeStats slot 14, 1 mm',units='mm3',
               definition='legacy independent surface estimate computed on FNIT geometry',
               input_hashes={p.name:sha(p) for p in paths},surfaces=surfaces,
               corrections_mm3=correction,independent_voxel_counts_match=True,cortex_mm3=cortex,
               native_mm3=total,independent_mm3=simplified,check_abs_difference_mm3=abs(total-simplified))
    if reference:
        audit['reference']=direct_reference(reference)
    out.mkdir(parents=True,exist_ok=True)
    emit(out/'volume_surface_qc.json',audit)
    emit(out/'volume_surface.json',{ms.key(1037):total})
    print(json.dumps(audit,indent=2),flush=True)
    return total


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--native',type=Path,required=True)
    parser.add_argument('--reference',type=Path)
    parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args()
    compute(args.native,args.out,args.reference)

