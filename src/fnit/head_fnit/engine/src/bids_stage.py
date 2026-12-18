from bids_visit import *
def materialize(plan,items,dest):
    from mni import digest
    subject=plan['subject'];visit=plan['session']
    b=dest/'bids';sup=dest/'supplemental'
    info={k:dict(path=str(p),sha=digest(p),metadata=j) for k,(p,j) in items.items()}
    if dest.is_dir():
        if not (dest/'sources.json').is_file() or read(dest/'sources.json')!=info or read(dest/'plan.json')!=plan:
            raise ValueError('Visit binding changed. Select a new batch.')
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
        if metadata is not None:write(target.with_name(target.name[:-7]+'.json'),metadata)
    if plan['ready'].get('sdc')=='uncorrected by explicit choice':
        write(session/'func/omit_sdc.json',dict(reason=plan['ready']['sdc']))
    write(tmp/'plan.json',plan);write(tmp/'sources.json',info)
    tmp.rename(dest)
    return b,sup

