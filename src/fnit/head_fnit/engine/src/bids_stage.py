from bids_visit import *
def materialize(plan,items,dest):
    from fnit.head_qsm.units import digest, sidecar
    subject=plan['subject'];visit=plan['session']
    b=dest/'bids';sup=dest/'supplemental'
    info={k:dict(path=str(p),sha=digest(p),metadata=j) for k,(p,j) in items.items()}
    if dest.is_dir():
        if not (dest/'sources.json').is_file() or read(dest/'sources.json')!=info or read(dest/'plan.json')!=plan:
            raise ValueError('Visit binding changed. Select a new batch.')
        if 'QSM' in plan['ready']:
            from qsm_units import scanner_files
            paths=scanner_files(sup/subject/visit/'scanner')
            record=plan['ready']['QSM']
            if (len(paths)!=1 or digest(paths[0])!=record['SourceSHA256']
                    or digest(sidecar(paths[0]))!=record['SourceSidecarSHA256']):
                raise ValueError('Staged QSM changed. Select a new batch.')
        if plan.get('asl_audit'):
            from fnit.head_asl.bind import verify_audit
            if verify_audit(sup/subject/visit,b/subject/visit)!=plan['asl_audit']:
                raise ValueError('Staged ASL evidence changed. Select a new batch.')
        return b,sup
    tmp=dest.with_name(dest.name+'.pending.'+str(os.getpid()))
    tmp.mkdir(parents=True)
    session=tmp/'bids'/subject/visit
    session.mkdir(parents=True)
    write(tmp/'bids/dataset_description.json',dict(Name='FNIT BIDS view',BIDSVersion='1.9.0',DatasetType='raw'))
    for name,(p,metadata) in items.items():
        target=(tmp/'supplemental'/subject/visit/name[5:]) if name.startswith('supp/') else session/name
        target.parent.mkdir(exist_ok=True,parents=True)
        if p.name.endswith('.nii') and target.name.endswith('.nii.gz'):
            with p.open('rb') as source,gzip.open(target,'wb',compresslevel=2) as output:shutil.copyfileobj(source,output)
        elif p.name.endswith('.nii.gz'):target.symlink_to(p.absolute())
        else:shutil.copyfile(p,target)
        if name.endswith(('_QSM.nii','_QSM.nii.gz')):
            shutil.copyfile(sidecar(p),sidecar(target))
            record=plan['ready']['QSM']
            if digest(sidecar(target))!=record['SourceSidecarSHA256'] or digest(target)!=record['SourceSHA256']:
                raise ValueError('QSM input changed during staging')
        elif metadata is not None:write(target.with_name(target.name[:-7]+'.json'),metadata)
    if plan['ready'].get('sdc')=='uncorrected by explicit choice':
        write(session/'func/omit_sdc.json',dict(reason=plan['ready']['sdc']))
    if plan.get('asl_audit'):
        from fnit.head_asl.bind import verify_audit
        extra=tmp/'supplemental'/subject/visit
        extra.mkdir(parents=True,exist_ok=True)
        write(extra/'asl_dicom.json',plan['asl_audit'])
        verify_audit(extra,session)
    write(tmp/'plan.json',plan);write(tmp/'sources.json',info)
    tmp.rename(dest)
    return b,sup

