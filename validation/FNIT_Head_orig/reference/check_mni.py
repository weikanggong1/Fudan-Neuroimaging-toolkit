"""Read back every MNI voxel map, verify its grid and optionally package selected stages."""
import argparse, csv, json, math, hashlib, os
from pathlib import Path
from zipfile import ZipFile, ZIP_STORED
from finish_mni import FOLDERS, MRA_LABELS, validate_mra_native

DIMS={1:(182,218,182),2:(91,109,91)}
def digest(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda:f.read(2**20),b''):h.update(chunk)
    return h.hexdigest()

def load_rows(out,stages):
    root=out/'mni'
    logs=out/'logs'
    rows=[]
    for stage,folder in FOLDERS.items():
        if stages and stage not in stages:continue
        p=root/folder/'manifest.json'
        d=logs/(stage+'.done.json')
        if not d.exists() and not p.exists():continue
        data=json.loads(p.read_text())
        if data['receipt']!=digest(d) or data['stage']!=stage:raise ValueError('Stale '+folder)
        if stage=='tbss':
            from dwi_inputs import acquisition_from_output, NODDI_PARAMS
            multi=acquisition_from_output(out)=='NODDI'
            if multi!=(logs/'noddi.done.json').is_file():
                raise ValueError('NODDI fit and diffusion acquisition disagree')
            expected={prefix+k for prefix in ('noddi','tbssSkeleton') for k in NODDI_PARAMS}
            actual={r['label'] for r in data['files']} & expected
            if actual!=(expected if multi else set()):
                raise ValueError('Inconsistent NODDI whole-brain or skeleton maps')
        if stage=='mra':
            validate_mra_native(out,json.loads(d.read_text()))
            if len(data['files'])!=len(MRA_LABELS) or {r['label'] for r in data['files']}!=MRA_LABELS:
                raise ValueError('Incomplete MRA MNI maps')
        for record in data['files']:
            if Path(record['relative_path']).parent!=Path(folder) or record['stage']!=stage:
                raise ValueError('Location '+folder)
            rows.append(record)
    if len({r['relative_path'] for r in rows})!=len(rows):raise ValueError('Duplicate paths')
    return rows

def verify(out,stages,archive=None):
    root=out/'mni'
    rows=load_rows(out,stages)
    if not rows:
        if archive or stages:raise ValueError('Nothing to export')
        print('No processed modalities available for mapping')
        return
    import numpy as np
    import nibabel as nb
    from collections import Counter
    counts=Counter()
    manifests={}
    contents=[]
    mra={}
    skeleton=None
    projected=[]
    for r in rows:
        p=root/r['relative_path']
        js=p.with_name(p.name[:-7]+'.json')
        if digest(p)!=r['sha256']:raise ValueError('SHA256 '+p.name)
        meta=json.loads(js.read_text())
        if r['label'] in ('QSMvendor','QSM'):
            if (r.get('units')!='ppb' or meta.get('Units')!='ppb' or meta.get('PhysicalUnitsConfirmed') is not True
                    or meta.get('ImageSHA256')!=r['sha256'] or meta.get('SignInverted') is not False
                    or meta.get('CSFReferenced')!=(r['label']=='QSM')):
                raise ValueError('QSM MNI unit or image hash mismatch '+p.name)
        im=nb.load(p)
        mm=int(r['resolution_mm'])
        affine=np.diag([-float(mm),float(mm),float(mm),1.]);affine[:3,3]=[90,-126,-72]
        if mm!=(2 if r['stage'] in ('tbss','autoptx','bold') else 1):raise ValueError('Spacing '+p.name)
        if im.shape[:3]!=DIMS[mm] or list(im.shape)!=meta['Shape'] or 'x'.join(map(str,im.shape))!=r['shape']:
            raise ValueError('Dimensions '+p.name)
        for mat in [im.affine,im.get_sform(),im.get_qform()]:
            if not np.allclose(mat,affine,atol=1e-4):raise ValueError('Affine '+p.name)
        if im.header.get_xyzt_units()[0]!='mm' or not np.allclose(im.header.get_zooms()[:3],mm):
            raise ValueError('Units '+p.name)
        a=np.asanyarray(im.dataobj)
        if not np.isfinite(a).all() or np.count_nonzero(a)!=meta['nonzero']:raise ValueError('Invalid data '+p.name)
        if r['kind'] in ('mask','label') and not np.issubdtype(a.dtype,np.integer):
            raise ValueError('Noninteger labels '+p.name)
        if r['kind']=='mask' and (a.min()<0 or a.max()>1):raise ValueError('Mask '+p.name)
        if r['stage']=='tbss':
            if r['label']=='tbssSkeleton':
                skeleton=a>0.5
            if r['label'].startswith(('noddi','tbssSkeleton')) and r['kind']=='fraction':
                if a.min()<0 or not 0<a.max()<=1:
                    raise ValueError('Invalid NODDI fraction '+p.name)
                if r['label'].startswith('tbssSkeleton'):
                    projected.append(a>0)
        if r['stage']=='mra':
            if a.ndim!=3 or not a.any():raise ValueError('Empty or non-3D MRA map '+p.name)
            if r['label'] in ('MRASupport','MRAVesselMask'):
                if r['kind']!='mask':raise ValueError('Missing MRA mask type '+p.name)
                mra[r['label']]=a.astype(bool)
            if r['label']=='MRAVesselScore' and (a.min()<0 or a.max()>1):
                raise ValueError('Invalid MRA vessel response range')
        if r['kind']=='series':
            src=out/('dwi/eddy.nii.gz' if r['stage']=='tbss' else 'func/clean_native.nii.gz')
            if im.shape[3]!=nb.load(src).shape[3]:raise ValueError('Length '+p.name)
            if r['stage']=='bold' and not math.isclose(im.header.get_zooms()[3],nb.load(src).header.get_zooms()[3],abs_tol=.0001):
                raise ValueError('TR mismatch')
        counts[r['stage']]+=1
        contents.extend([p,js])
        manifests[p.parent.name]=p.parent/'manifest.json'
        del a
    if projected and (skeleton is None or not skeleton.any() or skeleton.all()
                      or any(np.any(mask & ~skeleton) for mask in projected)):
        raise ValueError('Invalid NODDI skeleton support')
    if mra and np.any(mra['MRAVesselMask'] & ~mra['MRASupport']):
        raise ValueError('MRA vessel mask lies outside mapped coverage')
    print('Verified',len(rows),dict(counts),flush=True)
    if archive:
        import io
        if stages and not set(stages).issubset(counts):raise ValueError('Incomplete package')
        tmp=archive.with_suffix('.writing')
        f=io.StringIO()
        w=csv.DictWriter(f,fieldnames=list(rows[0]),delimiter='\t',lineterminator='\n')
        w.writeheader()
        w.writerows(rows)
        with ZipFile(tmp,'w',compression=ZIP_STORED,allowZip64=True) as z:
            for path in contents+list(manifests.values()):z.write(path,str(path.relative_to(root)))
            z.writestr('voxelwise.tsv',f.getvalue())
        tmp.replace(archive)
        print(archive.name,digest(archive),archive.stat().st_size)
if __name__=='__main__':
    os.umask(0o077)
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--stages',help='Optional comma-separated completed stages')
    p.add_argument('--archive',type=Path)
    a=p.parse_args()
    verify(a.out.resolve(),a.stages.split(',') if a.stages else [],a.archive)
