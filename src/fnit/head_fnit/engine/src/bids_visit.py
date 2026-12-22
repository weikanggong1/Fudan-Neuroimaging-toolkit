"""Select a single BIDS visit by metadata. Source images are never edited."""
from pathlib import Path
import gzip,hashlib,json,os,re,shutil
from functools import lru_cache
import nibabel as nb
import numpy as np
from bids_dwi_select import select as choose_dwi,readout_seconds
from export import read,write

def entities(file):
    return dict(t.split('-',1) for t in file.name.split('.')[0].split('_')[:-1] if '-' in t)

def inherited(root):
    """Merge entity-compatible sidecars, from dataset to file. Reject equal-specificity conflicts."""
    @lru_cache(None)
    def find(p):
        tags=entities(p);suffix=p.name.split('.')[0].split('_')[-1]
        if not p.is_relative_to(root):
            side=p.with_name(p.name.split('.')[0]+'.json')
            return read(side) if side.exists() else {}
        meta={}
        for level in reversed([d for d in p.parents if d==root or root in d.parents]):
            hits=[]
            for file in sorted(level.glob('*'+suffix+'.json')):
                if file.stem.split('_')[-1]!=suffix:continue
                entity=entities(file)
                if all(tags.get(k)==v for k,v in entity.items()):hits.append((len(entity),file))
            seen={}
            for n,f in sorted(hits):
                update=read(f)
                for key,value in update.items():
                    if (n,key) in seen and seen[n,key]!=value:raise ValueError('Conflicting BIDS metadata: '+key)
                    seen[n,key]=value
                meta.update(update)
        return meta
    return lambda path:dict(find(path))

def visit_path(root,subject,session=None):
    parent=root/subject
    if not re.fullmatch(r'sub-[A-Za-z0-9]+',subject) or not parent.is_dir():raise ValueError('BIDS subject')
    if session is not None and not re.fullmatch(r'ses-[A-Za-z0-9]+',session):raise ValueError('BIDS session')
    visits=[p for p in sorted(parent.glob('ses-*')) if p.is_dir()]
    if not visits:
        if session not in (None,'ses-01'):raise ValueError('This is a sessionless subject')
        return parent,'ses-01'
    if not session:
        if len(visits)!=1:raise ValueError('Multiple visits: use --session or --all-visits')
        session=visits[0].name
    if parent/session not in visits:raise ValueError('Unknown visit')
    return parent/session,session

def geometry(p,ndim=3):
    im=nb.load(p)
    if im.ndim!=ndim or not np.isfinite(im.affine).all() or abs(np.linalg.det(im.affine))<1e-8 or not(im.header['sform_code'] or im.header['qform_code']):
        raise ValueError('Invalid NIfTI geometry '+p.name)
    return im

def images(folder,kind,subject,session):
    for p in sorted(folder.glob('*_'+kind+'.nii*')):
        t=entities(p)
        if p.is_file() and p.name.endswith(('.nii','.nii.gz')) and t.get('sub')==subject[4:] and t.get('ses')==(session[4:] if session else None):
            yield p

def _anatomy(paths,meta):
    valid=[]; errors=[]
    for p in paths:
        try:
            im=geometry(p); metadata=meta(p)
            zoom=nb.affines.voxel_sizes(im.affine)
            span=min(zoom*np.array(im.shape))
            if span<100 or min(im.shape)<16:raise ValueError('Limited coverage')
            kind=str(metadata.get('ImageType','')).upper()
            if re.search(r'(?i)\b(localizer|scout|survey|mip|minip|phase|adc|tensor|tracew)\b',
                         (kind+' '+str(metadata.get('SeriesDescription',''))).replace('_',' ')):
                raise ValueError('Scout, projection or non-magnitude acquisition')
            score=(span>=140,entities(p).get('acq','').lower()=='wholebrain',
                   metadata.get('MRAcquisitionType')=='3D','DERIVED' not in kind,
                   min(160,span),-max(zoom),-np.prod(zoom))
            valid.append((score,p,metadata))
        except (OSError,ValueError,TypeError,nb.filebasedimages.ImageFileError) as exc:
            errors.append(p.name+' '+str(exc))
    if not valid:raise ValueError('No suitable whole-brain acquisition. '+' '.join(errors))
    return max(valid,key=lambda v:v[0])[1:]


def _gre_echoes(paths,meta):
    groups={}
    for p in paths:
        key=tuple(sorted((k,v) for k,v in entities(p).items() if k!='echo'))
        groups.setdefault(key,[]).append(p)
    valid=[]
    for group in groups.values():
        try:
            group.sort(key=lambda p:int(entities(p)['echo']))
            if len(group)<2 or [int(entities(p)['echo']) for p in group]!=list(range(1,len(group)+1)):continue
            tes=[float(meta(p)['EchoTime']) for p in group]
            if not (0<tes[0]<tes[-1]<1 and np.all(np.diff(tes)>0)):continue
            template=geometry(group[0])
            if any(geometry(p).shape!=template.shape or not np.allclose(geometry(p).affine,template.affine,atol=.001) for p in group):continue
            valid.append((group,template))
        except (ValueError,TypeError,KeyError,OSError,nb.filebasedimages.ImageFileError):continue
    if not valid:raise ValueError('No complete magnitude echo series')
    return max(valid,key=lambda v:(len(v[0]),np.prod(v[1].shape)))


def choose_scans(bids,subject,session,supplemental,*,picks=None,calibration=None,allow_no_sdc=True):
    from bids_optional import select_bold,select_asl
    picks=picks or {}
    src,visit=visit_path(bids,subject,session)
    flat=src.name==subject;ses=None if flat else visit
    sup=supplemental/subject
    if not flat or not (sup/'scanner').is_dir() and (sup/visit).exists():sup=sup/visit
    meta=inherited(bids)
    prefix=subject+'_'+visit
    items={};skipped={};notes={}
    def add(folder,stem,path,j=None):
        name=folder+'/'+prefix+'_'+stem
        if name in items:raise ValueError('Target ambiguity '+name)
        items[name]=(path,j)
    def candidates(kind):
        all_items=list(images(src/'anat',kind,subject,ses))
        if kind in picks:all_items=[p for p in all_items if picks[kind] in (p.name,entities(p).get('run'))]
        else:
            all_items=[p for p in all_items if entities(p).get('part','mag')=='mag' and not re.search(r'(?i)(hippo|localizer|scout|partial|sagittalsurvey|spine)',p.name)]
        return all_items
    for kind in ('T1w','T2w','FLAIR'):
        available=candidates(kind)
        try:
            p,metadata=_anatomy(available,meta)
            add('anat',('acq-wholebrain_' if kind=='T1w' else '')+kind+'.nii.gz',p,metadata)
        except (OSError,ValueError,nb.filebasedimages.ImageFileError) as exc:skipped[kind]=str(exc)
    t1='T1w' not in skipped
    try:
        mags=[p for p in images(src/'anat','MEGRE',subject,ses) if entities(p).get('part','mag')=='mag']
        if 'gre' in picks:mags=[p for p in mags if entities(p).get('run')==picks['gre']]
        mags,template=_gre_echoes(mags,meta)
        for i,p in enumerate(mags,1):add('anat',f'echo-{i}_part-mag_MEGRE.nii.gz',p,meta(p))
        scanner_visit=ses if not flat or sup.name!=visit else visit
        def matches_gre(path):
            t=entities(path)
            return all(k not in t or t[k]==entities(mags[0]).get(k) for k in ('acq','run'))
        scanned=[p for p in images(sup/'scanner','SWIcombined',subject,scanner_visit) if matches_gre(p)]
        obj=geometry(scanned[0]) if len(scanned)==1 else None
        if obj is not None and obj.shape==template.shape and np.allclose(obj.affine,template.affine,atol=.001):
            add('supp/scanner','SWIcombined.nii.gz',scanned[0],meta(scanned[0]))
        else:
            skipped['SWIcombined']='No unique aligned vendor map'
    except (ValueError,TypeError,KeyError,OSError,nb.filebasedimages.ImageFileError) as exc:
        skipped['gre']=str(exc)
        for k in list(items):
            if '_MEGRE.' in k or k.startswith('supp/scanner/'):items.pop(k)
    # A present QSM with unverifiable units must fail preflight, not silently
    # turn into a missing MEGRE acquisition via the optional-scan catch above.
    if 'gre' not in skipped:
        from qsm_units import source
        qsm = list(images(sup/'scanner','QSM',subject,scanner_visit))
        if len(qsm)>1:qsm=[p for p in qsm if matches_gre(p)]
        if qsm and not all(matches_gre(path) for path in qsm):
            raise ValueError('QSM acquisition or run does not match magnitude echoes')
        if not qsm or any(entities(p).get('part')=='phase' for p in images(src/'anat','MEGRE',subject,ses)):
            from fnit.head_qsm.reconstruct import check_echoes
            def match_key(p):
                return {k:v for k,v in entities(p).items() if k not in ('part','echo')}
            phases=[p for p in images(src/'anat','MEGRE',subject,ses)
                    if entities(p).get('part')=='phase' and match_key(p)==match_key(mags[0])]
            try:
                if not phases:raise ValueError('No quantitative phase or scanner QSM')
                phases.sort(key=lambda p:int(entities(p)['echo']))
                if [int(entities(p)['echo']) for p in phases]!=list(range(1,len(mags)+1)):
                    raise ValueError('Incomplete MEGRE phase echoes')
                if any(geometry(p).shape!=template.shape or not np.allclose(geometry(p).affine,template.affine,atol=.001) for p in phases):
                    raise ValueError('Phase grid mismatch')
                profile=check_echoes([meta(p) for p in mags],[meta(p) for p in phases],template)
            except (ValueError,KeyError,TypeError,OSError,nb.filebasedimages.ImageFileError) as exc:
                if not qsm:skipped['QSM']='Reconstruction skipped: '+str(exc)
            else:
                for i,p in enumerate(phases,1):add('anat',f'echo-{i}_part-phase_MEGRE.nii.gz',p,meta(p))
                notes['QSMReconstruction']=json.loads(json.dumps(profile))
                if qsm:notes['QSMSourceChoice']='Validated non-UIH paired phase selected over supplemental map'
        if 'QSMReconstruction' in notes:
            qsm=[]
        if len(qsm)>1:
            raise ValueError('Multiple vendor QSM images for one visit')
        if qsm:
            path=qsm[0]
            obj=geometry(path)
            if obj.shape!=template.shape or not np.allclose(obj.affine,template.affine,atol=.001):
                raise ValueError('QSM and MEGRE grids differ')
            notes['QSM']=source(path)[1]
            # Preserve the original compression and byte hash in the staged view.
            add('supp/scanner','QSM.nii.gz' if path.name.endswith('.gz') else 'QSM.nii',path,meta(path))
        for desc in ('QSMcoverage','QSMbrain'):
            options=[p for p in images(sup/'scanner','mask',subject,scanner_visit)
                     if entities(p).get('desc')==desc and matches_gre(p)]
            if not options:continue
            if len(options)!=1 or not matches_gre(options[0]):raise ValueError('Ambiguous or mismatched QSM mask')
            obj=geometry(options[0])
            if obj.shape!=template.shape or not np.allclose(obj.affine,template.affine,atol=.001):
                raise ValueError('QSM mask grid mismatch')
            add('supp/scanner',f'desc-{desc}_mask.nii.gz',options[0])
    diffusion=choose_dwi(src,meta,picks.get('dwi'))
    if 'image' in diffusion:
        image=diffusion['image'];reverse=diffusion['reverse'];acq='acq-'+diffusion['profile']
        a=meta(image)
        b=meta(reverse) if reverse else None
        for p,m in [(image,a),(reverse,b)]:
            if p is None:continue
            m['TotalReadoutTime']=float(readout_seconds(p,m))
            m.pop('B0FieldSource',None);m.pop('B0FieldIdentifier',None)
        if reverse:
            b['IntendedFor']=[visit+'/dwi/'+prefix+'_'+acq+'_dwi.nii.gz']
            direction={'j-':'PA','j':'AP','i':'LR','i-':'RL'}[b['PhaseEncodingDirection']]
            add('fmap',acq+'_dir-'+direction+'_epi.nii.gz',reverse,b)
        add('dwi',acq+'_dwi.nii.gz',image,a)
        for kind in ['bval','bvec']:add('dwi',acq+'_dwi.'+kind,diffusion[kind])
        notes['dwi']=diffusion['reason']
    else:skipped['dwi']=diffusion['reason']

    optional_errors=(ValueError,KeyError,IndexError,TypeError,AttributeError,OSError,ArithmeticError,
                     RuntimeError,nb.filebasedimages.ImageFileError,nb.spatialimages.HeaderDataError)
    def staged_metadata(j,target=None):
        # Associations refer to the selected subset, not discarded runs or series.
        out=dict(j)
        out.pop('B0FieldSource',None)
        out.pop('B0FieldIdentifier',None)
        out.pop('IntendedFor',None)
        if target is not None:out['IntendedFor']=[target]
        return out

    bold=select_bold(src,meta,run=picks.get('bold',picks.get('func')),
                     allow_no_sdc=allow_no_sdc,has_topup=bool(diffusion.get('reverse')))
    if 'bold' not in bold:
        skipped['bold']=bold['reason']
    else:
        try:
            target=visit+'/func/'+prefix+'_task-rest_bold.nii.gz'
            bm=staged_metadata(bold['meta'])
            add('func','task-rest_bold.nii.gz',bold['bold'],bm)
            if bold['sbref'] is not None:
                sm=staged_metadata(meta(bold['sbref']))
                sm['TaskName']=bm['TaskName']
                add('func','task-rest_sbref.nii.gz',bold['sbref'],sm)
            if bold['hz'] is not None:
                fm=staged_metadata(meta(bold['hz']),target)
                mag=staged_metadata(meta(bold['mag']))
                add('fmap','acq-bold_fieldmap.nii.gz',bold['hz'],fm)
                add('fmap','acq-bold_magnitude.nii.gz',bold['mag'],mag)
                notes['sdc']='GRE Hz'
            elif diffusion.get('reverse') and all(bm.get(k) for k in ('PhaseEncodingDirection','EffectiveEchoSpacing','TotalReadoutTime')):
                notes['sdc']='TOPUP'
            elif allow_no_sdc:
                notes['sdc']='uncorrected: no usable field map or PE/readout'
            else:
                skipped['sdc']='No matched GRE Hz field or usable opposite-PE DWI with BOLD readout and PE metadata'
            notes['bold']=bold['reason']
        except optional_errors as exc:
            skipped['bold']=str(exc)
            for k in list(items):
                if k.startswith('func/') or k.startswith('fmap/'+prefix+'_acq-bold_'):items.pop(k)

    def add_pairs(folder,raw,m0,context,info):
        dst=folder.removeprefix('supp/')
        target=visit+'/'+dst+'/'+prefix+'_asl.nii.gz'
        if not context.is_file():raise ValueError('Missing ASL context table')
        add(folder,'asl.nii.gz',raw,staged_metadata(info))
        add(folder,'aslcontext.tsv',context)
        add(folder,'m0scan.nii.gz',m0,staged_metadata(meta(m0),target))

    try:
        if not t1:raise ValueError('ASL registration requires a selected whole-brain T1w')
        perf=select_asl(src,meta,calibration=calibration)
        if 'asl' in perf:
            add_pairs('perf',perf['asl'],perf['m0'],perf['context'],perf['meta'])
            notes['asl']=perf['reason']
        elif any((src/'perf').glob('*_asl.nii*')):
            # A conflicting or unsupported formal acquisition must not be
            # silently replaced by an unrelated scanner reconstruction.
            skipped['asl']=perf['reason']
        elif any((sup/'perf_pending').glob('*_asl.nii.gz')) or any((sup/'scanner').glob('*_ASLsubtraction.nii.gz')):
            from asl import select as select_supplement
            extra=select_supplement(src,sup)
            if not extra:raise ValueError('No valid HEAD ASL supplement')
            if 'asl' in extra:
                raw=extra['asl'];am=dict(extra['meta'])
                context=raw.with_name(raw.name[:-len('asl.nii.gz')]+'aslcontext.tsv')
                method=str(am.get('ArterialSpinLabelingType') or '').upper()
                if method not in ('','UNKNOWN','N/A','PCASL','CASL'):
                    raise ValueError('Unsupported ASL labeling in perf_pending')
                duration=float(am['LabelingDuration'])
                if not 0<duration<12:raise ValueError('ASL labeling duration must be in seconds')
                am['LabelingDuration']=duration
                if calibration:
                    from bids_optional import _calibrated
                    _calibrated(calibration,raw,extra['m0'],am)
                    reason='HEAD paired ASL with verified calibration'
                else:
                    delays=sorted({v[2] for v in extra['pairs']})
                    if not(float(am.get('MagneticFieldStrength',0))==5 and duration==1.8 and
                           delays==[.5,1.,1.5,2.,2.5] and all(sum(v[2]==d for v in extra['pairs'])==6 for d in delays)):
                        raise ValueError('Unverified perf_pending protocol outside the supported HEAD 5T series')
                    reason='HEAD 5T paired ASL, conditional fit only'
                add_pairs('supp/perf_pending',raw,extra['m0'],context,am)
                notes['asl']=reason
            else:
                sub=geometry(extra['native']);vendor=geometry(extra['vendor'])
                geometry(extra['m0'])
                if sub.shape!=vendor.shape or not np.allclose(sub.affine,vendor.affine,atol=.002,rtol=0):
                    raise ValueError('Scanner ASL subtraction and CBF grids differ')
                for key,suffix in [('m0','ASLM0'),('native','ASLsubtraction'),('vendor','ASLcbf')]:
                    add('supp/scanner',suffix+'.nii.gz',extra[key],staged_metadata(meta(extra[key])))
                notes['asl']='HEAD scanner M0, subtraction and vendor CBF only; no paired ATT fit'
        else:
            skipped['asl']=perf['reason']
    except optional_errors as exc:
        skipped['asl']=str(exc)
        for k in list(items):
            if k.startswith(('perf/','supp/perf_pending/','supp/scanner/'+prefix+'_ASL')):items.pop(k)

    plan=dict(subject=subject,session=visit,source_visit=str(src),sessionless=flat,picks=picks,
              ready=notes,skipped=skipped,source_files={k:str(v[0]) for k,v in items.items()},
              t1=t1,dwi=diffusion.get('profile'),func='bold' not in skipped and 'sdc' not in skipped and t1,
              asl='asl' in notes,gre='gre' not in skipped)
    if plan['asl'] and (sup/'asl_dicom.json').is_file():
        from fnit.head_asl.bind import verify_audit
        audit=verify_audit(sup,src)
        # Retain the link to the original record when staging a renamed subset.
        hashes={Path(name).name:audit['images_sha256'][p.name] for name,(p,_) in items.items()
                if p.name in audit['images_sha256']}
        plan['asl_audit']=dict(audit,images_sha256=hashes,
                               source_audit_sha256=hashlib.sha256((sup/'asl_dicom.json').read_bytes()).hexdigest())
    return plan,items

