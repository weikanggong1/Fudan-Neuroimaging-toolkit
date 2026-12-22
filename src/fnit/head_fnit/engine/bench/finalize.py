"""Build a verified FNIT-only final session. Staging, IDP sources and the reference are read only."""
import measurement_schema as ms
from pathlib import Path
import argparse,csv,json,hashlib,os,shutil,sys,datetime,re,io
from collections import Counter
import numpy as np, nibabel as nb
import torch
from export import header,read,write
from mni import digest
from summarize import table

def ensure(test,msg):
    if not test:raise ValueError(str(msg))
def name(path):
    return path.name.lower()

def route(relative):
    r=str(relative)
    base=name(relative)
    group=relative.parts[0]
    if any(s.startswith('.') for s in relative.parts) or any(s in relative.parts for s in
            ['recon_unitfail','recon_cublas_stop','bedpost_input','bids_input','prepared','__pycache__']):return
    if group=='anat':
        if '/transforms/synthmorph.' in r and base in ('test.nii.gz','invol.crop.nii.gz'):return
        if base in ['t1_to_mni.nii.gz','t1_brain_linear.nii.gz','t1_to_mni_jac.nii.gz',
                    't1_to_mni_warp.nii.gz','t1_to_mni_pullras.nii.gz','t1_to_mni_pullras_2mm.nii.gz','t1_brain_pre_to_mni.nii.gz'] or base.endswith('_brain_to_mni.nii.gz'):return
        if 'mni' in base or '/transforms/synthmorph.' in r:return Path('mni/transforms')/relative
    if group=='gre' and ('_to_mni' in base):return
    if group=='dwi':
        if base in ('skeleton_mask.nii.gz','dti_fa_to_mni_jacobian.nii.gz'):return
        if r.startswith('dwi/registration/standard/'):return
        if r.startswith('dwi/registration/skeleton/'):return
        if base=='tractsnorm.nii.gz':return
        if r.startswith('dwi/autoPtx/mni_to_diffusion/masks/'):return Path(r.replace('mni_to_diffusion/masks','native_masks'))
        if 'mni' in base or 'mni_to_diffusion' in r:return Path('mni/transforms')/relative
    if group=='perf' and base in ('regions.tsv','anatomical_checks.tsv'):return relative.with_suffix('.csv')
    if group=='dualreg':
        if base.endswith(('.nii.gz','.dscalar.nii')):return Path('mni/func/dualreg')/relative.name
        if base.endswith('_population_amplitude.tsv'):return
        return Path('func/dualreg')/relative.name
    if group=='func':
        if base in ('clean_mni.nii.gz','func_mask_mni.nii.gz'):return
        if base.endswith('.dtseries.nii'):return Path('mni/func/surface')/relative.name
        if base.endswith('.tsv') and relative.parent.name=='networks' and base.split('_',1)[0].isdigit():
            return relative.with_suffix('.csv')
        if 'mni' in base:return Path('mni/func')/relative.name
    if group=='comparison' and base.endswith(('.nii','.nii.gz')):return Path('mni/comparison')/relative.name
    return relative

def copy_checked(f,dst):
    dst.parent.mkdir(parents=True,exist_ok=True)
    if f.suffix=='.tsv' and dst.suffix=='.csv':
        with f.open() as stream:
            rows=list(csv.reader(stream,delimiter='\t'))
        buf=io.StringIO();csv.writer(buf,lineterminator='\n').writerows(rows)
        write(dst,'\ufeff'+buf.getvalue())
        with dst.open(encoding='utf-8-sig') as stream:ensure(list(csv.reader(stream))==rows,dst)
    elif f.is_file():
        if not dst.exists() or digest(f)!=digest(dst):
            tmp=dst.with_name('.'+dst.name+'.part')
            shutil.copyfile(f,tmp)
            ensure(digest(f)==digest(tmp),dst)
            tmp.replace(dst)
    else:raise FileNotFoundError(f)

def extra_mni(session,work,tmp,assets):
    prefix=session.parent.name+'_'+session.name
    extra=[]
    def add(x,group,reference,mm,label,source,method):
        dest=tmp/'mni'/group/(prefix+f'_space-MNI152_res-{mm}_'+label+'.nii.gz')
        dest.parent.mkdir(exist_ok=True,parents=True)
        data=x.float().cpu().numpy()
        im=nb.Nifti1Image(data,reference.affine)
        im.set_sform(reference.affine,4);im.set_qform(reference.affine,4)
        im.header.set_xyzt_units('mm','sec')
        nb.save(im,dest)
        verify=nb.load(dest)
        ensure(np.array_equal(np.asarray(verify.dataobj),data) and torch.isfinite(x).all(),label)
        row=dict(group=group,label=label,resolution_mm=mm,shape='x'.join(map(str,im.shape)),voxel_count_nonzero=int(torch.count_nonzero(x)),
                 interpolation=method,source=source,file=str(dest.relative_to(tmp)),sha256=digest(dest))
        write(dest.with_suffix('').with_suffix('.json'),dict(row=row,sha256=row['sha256'],description=method,affine=im.affine.tolist()))
        extra.append(row)
    ref1=nb.load(assets/'MNI152_T1_1mm.nii.gz')
    ref2=nb.load(assets/'MNI152_T1_2mm.nii.gz')
    def readgpu(p,ref):
        torch.cuda.set_per_process_memory_fraction(min(.95,3e9/torch.cuda.get_device_properties(0).total_memory))
        img=nb.load(p)
        ensure(img.shape==ref.shape and np.allclose(img.affine,ref.affine,atol=1e-4),p)
        return torch.as_tensor(np.ascontiguousarray(img.dataobj,dtype=np.float32),device='cuda')
    jac=work/'anat/T1_to_MNI_jac.nii.gz'
    if jac.exists():
        add(readgpu(jac,ref1),'anat',ref1,1,'desc-Jacobian_map','T1 to MNI estimated Jacobian','Direct 1 mm Jacobian')
    for filename,key,group in [('dti_FA_to_MNI_jacobian','desc-FAJacobian_map','dwi'),('skeleton_mask','desc-skeleton_mask','tbss')]:
        p=work/'dwi/registration'/(filename+'.nii.gz')

        if p.is_file():
            v=readgpu(p,ref1)[::2,::2,::2].contiguous()
            add(v,group,ref2,2,key,filename,'Coincident centres of 1 mm grid')
    skel=work/'dwi/registration/skeleton'
    if skel.exists():
        inputs={p.name.split('.')[0]:readgpu(p,ref1)[::2,::2,::2].contiguous() for p in skel.glob('*.nii.gz')}
        if 'L2' in inputs and 'L3' in inputs:inputs['RD']=(inputs['L2']+inputs['L3'])/2
        for k,v in inputs.items():add(v,'tbss',ref2,2,'desc-skeleton_'+k+'map','FNIT TBSS projection '+k,'Coincident centres of 1 mm skeleton; IDP uses original skeleton')
    for path in sorted((tmp/'mni/func/dualreg').glob('*.nii.gz')):
        im=nb.load(path)
        ensure(im.shape[:3]==ref2.shape and np.allclose(im.affine,ref2.affine,atol=.0001),path)
        torch.cuda.set_per_process_memory_fraction(min(.95,3e9/torch.cuda.get_device_properties(0).total_memory))
        x=torch.as_tensor(np.ascontiguousarray(im.dataobj,dtype=np.float32),device='cuda')
        ensure(torch.isfinite(x).all(),path)
        extra.append(dict(group='func',label=path.name[:-7],resolution_mm=2,shape='x'.join(map(str,im.shape)),
                     voxel_count_nonzero=int(torch.count_nonzero(x)),interpolation='dual regression on MNI grid',source='MNI cleaned resting state',
                     file=str(path.relative_to(tmp)),sha256=digest(path)))
        del x
    if extra:
        rows=list(csv.DictReader((tmp/'mni/voxel_files.tsv').open(),delimiter='\t'))
        for q in extra:ensure(q['file'] not in {r['file'] for r in rows},q['file'])
        buf=io.StringIO()
        writer=csv.DictWriter(buf,fieldnames=list(rows[0]),delimiter='\t',lineterminator='\n')
        writer.writeheader();writer.writerows(rows+extra)
        write(tmp/'mni/voxel_files.tsv',buf.getvalue())
    return len(extra)

def build(work,session,staged,csvroot,comp,assets,volumes,*,compact=False):
    os.umask(0o077)
    ensure(staged.parent.name==session.parent.name+'-FNIT' and staged.name==session.name,'Wrong subject')
    ensure(staged.is_relative_to(Path(os.environ['O']).resolve()) and staged!=work and work!=session,'Staging must be in the FNIT run area')
    ensure(not staged.exists() or (staged/'.staging').exists(),'Unexpected staging tree')
    ensure(not any((staged/'mni/func').rglob('*preAROMA*')), 'Legacy pre-AROMA output. Select a fresh stage.')
    staged.mkdir(parents=True,exist_ok=True)
    (staged/'.staging').touch()
    (staged/'validation').mkdir(exist_ok=True)
    from concurrent.futures import ThreadPoolExecutor
    groups={k:work/k for k in ['anat','dwi','func','gre','perf','mra','mni','dualreg']}
    groups['idp']=csvroot
    if comp:groups['comparison']=comp
    if volumes:groups['validation/volumes']=volumes
    entries=[]; suppress=[]
    msm=work/'msmall-v11'
    use_msmall=(msm/'surface_qc.json').is_file()
    if use_msmall:
        from func_nuisance import verify_registered
        verify_registered(work/'func',msm)
        meta=read(msm/'surface_qc.json')
        check=read(msm/'run_all.json')
        original=read(work/'func/surface_qc.json')
        ensure(meta['MSMAll'] and meta['DeDrift'] and meta['series_sha256']==digest(msm/'surface/rest.91k.dtseries.nii'),'MSMAll CIFTI')
        meta.update(frames=original['frames'],TR_s=original['TR_s'],networks=meta['network'],
                    seconds=check['wall_seconds']+original['seconds'],
                    initial_mapping_seconds=original['seconds'],msmall_seconds=check['wall_seconds'])
        for dest in ('func/surface_qc.json','func/surface/qc.json'):
            (staged/dest).parent.mkdir(parents=True,exist_ok=True)
            write(staged/dest,meta)
        for key in ('surface','networks'):
            for f in (msm/key).rglob('*'):
                if f.is_file():
                    dest=route(Path('func')/f.relative_to(msm))
                    if dest:entries.append((f,staged/dest))
        for pattern in ['*.json','*.gii','MSMSulc/solver/*.surf.gii','round*/**/timer.json']:
            for f in msm.glob(pattern):
                if f.is_file() and f.name not in ('surface_qc.json','volume_qc.json'):
                    entries.append((f,staged/'func/msmall'/f.relative_to(msm)))
    for group,folder in groups.items():
        if not folder.is_dir():continue
        for f in sorted(folder.rglob('*')):
            if not f.is_file() or any(s.startswith('.') for s in f.relative_to(folder).parts):continue
            original=Path(group)/f.relative_to(folder)
            if compact and original==Path('func/scaled.nii.gz'):
                suppress.append(str(original))
                continue
            if group=='func' and use_msmall:
                key=f.relative_to(folder)
                if (msm/key).is_file() and key.parts[0] in ('surface','networks'):continue
                if str(key) in ('surface_qc.json','surface/qc.json'):continue
            dest=route(original)
            if dest is None:
                if str(original).lower().endswith('nii.gz'):suppress.append(str(original))
                continue
            if f.is_symlink():
                ensure(f.resolve().is_relative_to(work),original)
            entries.append((f,staged/dest))
    ensure(len({d for _,d in entries})==len(entries),'Duplicate destination')
    with ThreadPoolExecutor(4) as ex:
        for _ in ex.map(lambda x:copy_checked(*x),entries):pass
    print('copied and verified',len(entries),flush=True)
    networks=read(staged/'idp/networks.json')
    for k,v in networks.items():
        networks[k]=v.replace('.tsv','.csv')
        ensure((staged/networks[k]).is_file(),k)
    write(staged/'idp/networks.json',networks)
    from fnit.head_regress.delivery import network_manifest
    network_manifest(staged)
    for record in (work/'input_selection.json',work/'logs/skipped.json',work/'mra_selection.json'):
        if record.is_file():copy_checked(record,staged/'validation'/record.name)
    if (work/'mra/qc.json').is_file():
        ensure(read(work/'mra/qc.json')['inputs']==read(work/'mni/mra/manifest.json')['inputs'],'Stale MRA results')
    guide=Path(__file__).resolve().parent.parent/'SESSION.md'
    if guide.is_file():copy_checked(guide,staged/'README_FNIT.md')
    if not (staged/'mni/voxel_files.tsv').exists():
        (staged/'mni').mkdir(exist_ok=True)
        write(staged/'mni/voxel_files.tsv','group\tlabel\tresolution_mm\tshape\tvoxel_count_nonzero\tinterpolation\tsource\tfile\tsha256\n')
    n=extra_mni(session,work,staged,assets)
    from qc_gallery import gallery
    gallery(staged)
    check=verify(staged,session)
    if compact:
        from fnit.head_regress.compact import compact_surface
        suppress.extend(compact_surface(staged))
    write(staged/'validation/layout.json',dict(compact=compact,excluded_intermediate_images=suppress,extra_maps=n,
          note='Only FNIT products. Standardized images are grouped in mni/. Field coefficients are transforms, not anatomical intensity images.'))
    write(staged/'validation/delivery.json',check)
    files=[f for f in staged.rglob('*') if f.is_file() and f.name not in ('.staging','files.sha256')]
    with ThreadPoolExecutor(4) as ex:
        hashes={str(f.relative_to(staged)):h for f,h in zip(files,ex.map(digest,files))}
    write(staged/'validation/files.sha256',''.join(h+'  '+f+'\n' for f,h in sorted(hashes.items())))
    print(json.dumps(check,ensure_ascii=False),flush=True)

def verify_noddi(root,index):
    """Multishell delivery requires three whole-brain and three projected maps."""
    rows={(r['group'],r['label']):r for r in index}
    def volume(group,label):
        row=rows.get((group,label))
        ensure(row and int(row['resolution_mm'])==2,'Missing 2 mm map '+label)
        data=nb.load(root/row['file']).get_fdata(dtype=np.float32)
        ensure(data.shape==(91,109,91) and np.isfinite(data).all() and
               data.min()>=0 and 0<data.max()<=1,'Invalid '+label)
        return data
    support=volume('tbss','desc-skeleton_mask')>.5
    ensure(support.any() and not support.all(),'Invalid skeleton')
    for name in ('ICVF','ISOVF','OD'):
        volume('dwi','model-NODDI_'+name+'map')
        projection=volume('tbss','desc-skeleton_'+name+'map')
        ensure(not projection[~support].any(),'Outside TBSS skeleton '+name)

def verify(root,session):
    m=read(root/'idp/coverage.json')
    from qsm_units import raw_path
    if raw_path(root/'gre').is_file():
        from qsm_units import checked,check_reference
        provenance=checked(raw_path(root/'gre'))['QSMProvenance']
        if provenance.get('Reconstruction')=='FNIT':
            from fnit.head_qsm.reconstruct import reconstruction_files
            for item in reconstruction_files():
                product=root/'gre'/item
                ensure(product.is_file() and product.stat().st_size,item)
                if item.endswith('.nii.gz'):
                    row=read(product.with_name(item[:-7]+'.json'))
                    ensure(row['ImageSHA256']==digest(product),item)
                    ensure(row['Units']==('binary' if item.endswith('mask.nii.gz') else 'ppb'),item)
            ensure(read(root/'gre/reconstruction.json')['QSMProvenance']==provenance,'Changed QSM reconstruction record')
        if 'MaskSHA256' in provenance:
            ensure(digest(root/'gre/QSM_input_mask.nii.gz')==provenance['MaskSHA256'],'QSM coverage changed')
        if (root/'gre/qsm_reference.json').is_file():
            check_reference(root/'gre',read(root/'gre/qsm_reference.json'))
            ensure(m.get('QSM_units')=='ppb','QSM table units')
        for image in (root/'gre').glob('QSM*_to_T1.nii.gz'):
            if image.name in ('QSM_reference_mask_to_T1.nii.gz','QSM_csf_reference_to_T1.nii.gz'):continue
            ref='CSF' if image.name.startswith('QSM_csf') else 'vendor'
            ensure(checked(image,ref)['QSMProvenance']==provenance,'QSM provenance mismatch')
    ensure(m['subject']==session.parent.name and m['session']==session.name,'Visit mismatch')
    f=root/'idp'/m['table']
    ensure(f.suffix=='.csv' and digest(f)==m['sha256'],'Invalid IDP table')
    with f.open(encoding='utf-8-sig',newline='') as fp: rows=list(csv.reader(fp))
    ensure(rows[0]==header() and len(rows)==8891,'Unexpected columns or count')
    ensure(len(set((k,label) for k,label,_ in rows[1:]))==8890,'Duplicate names')
    ensure(sum(np.isfinite(float(v)) for k,_,v in rows[1:])==m['available'],'Missing count')
    ensure(sum(k==ms.key(864) for k,l,v in rows[1:])==210,'Incomplete IDP edge group')
    ensure(all(np.isfinite(float(v)) or v=='nan' for k,l,v in rows[1:]),'Invalid missing value')
    for key,expected in m.get('extra_sources',{}).items():
        if key.startswith('anat/') and digest(root/key)!=expected:raise ValueError('Stale native table '+key)
    for mod,h in m['sources'].items():ensure(digest(root/mod/'idps.json')==h,'Stale IDP input '+mod)
    for f in root.rglob('*'):
        if not f.is_file() or f.relative_to(root).parts[0]=='mni':continue
        if name(f).endswith(('.nii','.nii.gz')):
            obj=nb.load(f)
            ensure(obj.shape[:3] not in [(91,109,91),(182,218,182)] and not name(f).endswith('.dtseries.nii') and 'mni' not in name(f),f)
    with (root/'mni/voxel_files.tsv').open() as fp: index=list(csv.DictReader(fp,delimiter='\t'))
    registered={r['file'] for r in index}
    ensure(len(index)==len(registered),'Duplicated maps')
    counts=Counter();series={}
    for r in index:
        f=root/r['file']
        im=nb.load(f)
        mm=2 if r['group'] in ['func','dwi','tbss','tracts'] else 1
        ensure(int(r['resolution_mm'])==mm and np.allclose(im.header.get_zooms()[:3],mm),r)
        ensure(im.shape[:3]==((91,109,91) if mm==2 else (182,218,182)),r)
        ensure(np.allclose(im.affine,[[-mm,0,0,90],[0,mm,0,-126],[0,0,mm,-72],[0,0,0,1]],atol=.0001),r)
        ensure(digest(f)==r['sha256'],r['file'])
        if r['label'] in ('desc-scanner_QSM','desc-reconstructed_QSM','desc-CSFreferenced_QSM'):
            ensure(raw_path(root/'gre').is_file(),'Missing native QSM')
            ref='CSF' if r['group']=='qsm' else 'vendor'
            ensure(checked(f,ref)['QSMProvenance']==provenance,'MNI QSM provenance mismatch')
        if im.ndim==4:series[r['label']]=list(im.shape)
        counts[r['group']]+=1
    for f in (root/'mni').rglob('*.nii.gz'):
        r=str(f.relative_to(root));item=nb.load(f)
        if item.shape[:3]==(91,109,91):ensure(r.split('/')[1] in ['func','dwi','tbss','tracts','comparison'],r)
        if r.split('/')[1] not in ['transforms','comparison']:ensure(r in registered,r)
    if any(session.glob('dwi/*_acq-NODDI_dwi.nii.gz')):
        verify_noddi(root,index)
    cifti=root/'mni/func/surface/rest.91k.dtseries.nii'
    if cifti.exists():series['CIFTI']=list(nb.load(cifti).shape)
    from fnit.head_regress.delivery import verify_delivery
    regression=verify_delivery(root)
    return dict(bold_regression=regression,subject=m['subject'],session=m['session'],schema=m['schema'],available=m['available'],scalar_available=m['scalar_available'],
                network_available=m['network_available'],idp_sha256=m['sha256'],maps=counts,total_maps=len(index),series=series,verified=datetime.datetime.now().astimezone().isoformat())

def publish(root,session,base,namespace=Path(),*,compact=False):
    ensure(root.parent.name==session.parent.name+'-FNIT' and root.name==session.name,'Unmatched session')
    ensure(root.is_relative_to(base) and (root/'.staging').is_file(),'Unmanaged staging directory')
    target=ms.output_root()/namespace/(session.parent.name if compact else root.parent.name)/root.name
    ensure(target.resolve()==target and re.fullmatch(r'sub-[a-zA-Z0-9]+',session.parent.name) and re.fullmatch('ses-[a-zA-Z0-9]+',target.name),'Invalid destination')
    ensure(target.parent.parent==ms.output_root()/namespace,'Wrong target')
    manifest=read(root/'validation/delivery.json')
    ensure(manifest['subject']==session.parent.name and manifest['session']==session.name,'Unverified staging session')
    target.parent.mkdir(exist_ok=True,parents=True)
    stamp=datetime.datetime.now().strftime('%Y%m%dT%H%M%S')
    backup=base/'prior_fnit'/stamp/namespace/root.parent.name/root.name
    swap=False
    if target.exists():
        if compact:ensure((target/'.fnit_release').is_file(),'Not an FNIT release. Use a separate output root.')
        old=read(target/'validation/delivery.json')
        ensure((old.get('subject')==session.parent.name and old.get('session')==session.name) or
               (old.get('folder')==str(target) and (target/'.pilot.json').is_file()),'Foreign destination')
        ensure((target/'idp/coverage.json').is_file() and read(target/'idp/coverage.json')['subject']==session.parent.name,'Foreign IDPs')
        ensure(not backup.exists() and backup.resolve().is_relative_to(base/'prior_fnit'),'Backup exists')
        backup.parent.mkdir(parents=True,exist_ok=True)
        os.rename(target,backup)
        swap=True
    try:os.rename(root,target)
    except BaseException:
        if swap and not target.exists():os.rename(backup,target)
        raise
    os.rename(target/'.staging',target/'.fnit_release')
    print('published',target,'previous',str(backup) if swap else 'none',flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('session','work','idp','assets','comparison','volumes'):
        p.add_argument('--'+k,type=Path,required=k in ('session','work','idp','assets'))
    p.add_argument('--publish',action='store_true')
    p.add_argument('--compact',action='store_true')
    p.add_argument('--site')
    a=p.parse_args();os.umask(0o077)
    base=Path(os.environ['O']).resolve()
    s=a.session.resolve()
    ensure(re.fullmatch(r'sub-[a-zA-Z0-9]+',s.parent.name) and re.fullmatch(r'ses-[a-zA-Z0-9]+',s.name) and s.is_dir(),'Invalid source session')
    if a.site and not re.fullmatch('[A-Za-z0-9_-]+',a.site):raise ValueError('Site label')
    namespace=Path('site-'+a.site) if a.site else Path()
    root=base/'release_staging_v11'/namespace/(s.parent.name+'-FNIT')/s.name
    if root.is_dir() and (root/'.staging').is_file():
        archive=base/'unpublished_staging'/datetime.datetime.now().strftime('%Y%m%dT%H%M%S%f')/namespace/root.parent.name/s.name
        ensure(root.resolve()==root and archive.resolve().is_relative_to(base),'Staging paths')
        archive.parent.mkdir(exist_ok=True,parents=True)
        os.rename(root,archive)
    build(a.work.resolve(),s,root,a.idp,a.comparison,a.assets,a.volumes,compact=a.compact)
    if a.publish:publish(root,s,base,namespace,compact=a.compact)

