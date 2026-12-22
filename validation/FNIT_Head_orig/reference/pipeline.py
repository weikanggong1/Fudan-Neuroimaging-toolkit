"""From a single BIDS session to HEAD derivatives and a consistent UKB-aligned IDP table."""
from reference_config import CONFIGURED, dictionary_digest
from pathlib import Path
import argparse,sys,hashlib,json,os,subprocess as sp,re,fcntl,tempfile
from concurrent.futures import ThreadPoolExecutor,wait,FIRST_COMPLETED
from datetime import datetime

HERE=Path(__file__).resolve().parent
BASE=Path(os.environ.get('HEAD_REFERENCE_ROOT',Path.cwd())).resolve()
# Dependencies, BIDS input glob patterns specific to each branch, CPU target.
PLAN={
    'anat':((),('anat/*_acq-wholebrain_T1w.nii.gz',),8),
    'mra':(('anat',),(),8),
    'dwi':((),('dwi/*_acq-NODDI_dwi.nii.gz',),8),
    'gre':((),('anat/*_echo-1_part-mag_MEGRE.nii.gz',),2),
    'asl':((),(),2),
    'asl_reg':(('anat','asl'),(),2),
    'freesurfer':(('anat',),(),8),
    'bianca':(('anat',),('anat/*_FLAIR.nii.gz',),2),
    'gre_reg':(('anat','gre'),(),2),
    'bold':(('anat',),('func/*_task-rest_bold.nii.gz',),6),
    'noddi':(('dwi',),(),6),
    'tbss':(('noddi',),(),2),
    'surface':(('bold','freesurfer'),(),5),
    'fs_extra':(('freesurfer',),(),4)}
def stamp():return datetime.now().astimezone().isoformat(timespec='seconds')
def write(p,obj):
    tmp=p.with_suffix('.writing')
    tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
    tmp.replace(p)
def snapshot(d):
    return {str(p.relative_to(d)):[p.stat().st_size,p.stat().st_mtime_ns] for p in d.rglob('*') if p.is_file()}


def bold_sdc(root, candidate):
    """Use a verified existing field only. BOLD never waits for a future DWI fit."""
    logs=root/'logs'
    receipt=logs/'dwi.done.json'
    ready=(receipt.is_file() and (logs/'dwi.binding.json').is_file()
           and json.loads(receipt.read_text()).get('step')=='dwi'
           and all((root/'dwi'/name).is_file() and (root/'dwi'/name).stat().st_size
                   for name in ('topup_ref.nii.gz','topup_hz.nii.gz')))
    binding=logs/'bold.binding.json'
    if binding.is_file():
        mode=json.loads(binding.read_text())['sdc']
        if mode not in ('gre','topup','none') or (mode!='none' and mode!=candidate):
            raise ValueError('BOLD correction inputs changed after selection')
        if mode=='topup' and not ready:
            raise ValueError('Missing previously used TOPUP products')
        return mode
    if candidate=='topup' and not ready:
        return 'none'
    return candidate


def main():
    os.umask(0o077)
    pr=argparse.ArgumentParser(description=__doc__)
    pr.add_argument('--subject',required=True)
    pr.add_argument('--session',default='01')
    pr.add_argument('--bids',type=Path,default=BASE/'bids')
    pr.add_argument('--supplemental',type=Path,default=BASE/'supplemental')
    pr.add_argument('--tools',type=Path,default=BASE/'tools')
    pr.add_argument('--out',type=Path,default=BASE/'derivatives/head-reference')
    pr.add_argument('--cpus',type=int,default=8)
    pr.add_argument('--t1-fnirt-mm',choices=('1','2'),default=os.getenv('HEAD_T1_FNIRT_MM','1'))
    pr.add_argument('--gradient-frame',choices=['rotated','ukb'],default='rotated',help='Apply EDDY rotations or reproduce the pre-EDDY BIP b-vector convention')
    pr.add_argument('--steps',default='all',help='Comma-separated branches including optional mra (3D TOF). Prerequisites are included.')
    pr.add_argument('--execute',action='store_true')
    with tempfile.TemporaryDirectory(prefix='head-selection-') as scratch:
        run_visit(pr, pr.parse_args(), Path(scratch).resolve())


def run_visit(pr,a,view):
    from selection import Visit
    plan = PLAN.copy()
    sub='sub-'+a.subject.removeprefix('sub-')
    ses='ses-'+a.session.removeprefix('ses-')
    if not re.fullmatch('sub-[a-zA-Z0-9]+',sub) or not re.fullmatch('ses-[a-zA-Z0-9]+',ses):pr.error('Invalid BIDS labels')
    if not 1<=a.cpus<=128:pr.error('Check --cpus')
    bids,out,tools,extra=[p.resolve() for p in [a.bids,a.out,a.tools,a.supplemental]]
    session=bids/sub/ses
    root=out/sub/ses
    if not session.is_dir() or not (bids/'dataset_description.json').is_file():pr.error('Missing BIDS session or dataset_description.json')
    for protected in [bids,extra,tools,HERE]:
        if protected==out or protected in out.parents or out in protected.parents:pr.error('Separate input, software and output directories required')
    source_session=session
    selection=Visit(bids,extra,sub,ses).select(view)
    session=view/'bids'/sub/ses
    candidate=selection['bold_sdc_candidate']
    print('Selected',selection['selected'],'SDC candidate',candidate,flush=True)
    print('Excluded',selection['excluded'],flush=True)
    has=lambda glob:any(session.glob(glob))
    single=not has('dwi/*_acq-NODDI_dwi.nii.gz') and has('dwi/*_acq-DTI64_dwi.nii.gz')
    if single:
        plan['dwi']=((),('dwi/*_acq-DTI64_dwi.nii.gz',),8)
        plan['noddi']=(('dwi',),('dwi/*_acq-NODDI_dwi.nii.gz',),6)
        plan['tbss']=(('dwi',),(),2)
    if has('anat/*_acq-wholebrain_T1w.nii.gz'):
        plan['dwi']=(('anat',),*plan['dwi'][1:])
    requested=list(plan) if a.steps=='all' else a.steps.split(',')
    perf=mra_image=None
    if set(requested)&{'asl','asl_reg'}:
        from asl import discover
        perf=discover(session,view/'supplemental'/sub/ses)
    if 'mra' in requested and has('anat/*_angio.nii.gz'):
        from mra import discover as discover_mra
        mra_image=discover_mra(session)
    protocol=tools/'head_protocols'/(sub+'_'+ses+'_aslmodel.json')
    want=set()
    def add(key):
        if key not in plan:pr.error('Unknown stage '+key)
        # An absent optional angiogram alone must not trigger a T1 reconstruction.
        if key!='mra' or mra_image is not None:
            for prev in plan[key][0]:add(prev)
        want.add(key)
    for key in requested:add(key)
    state={}
    for k,(parents,patterns,threads) in plan.items():
        if k not in want:continue
        missing=[p for p in patterns if not any(session.glob(p))]
        if k=='mra' and mra_image is None:missing.append('3D TOF angiogram (anat/*_angio.nii.gz)')
        if k=='asl' and perf is None:missing.append('ASL with context, or scanner subtraction with M0')
        if k=='gre':
            for j in range(2,5):
                if not any(session.glob(f'anat/*_echo-{j}_part-mag_MEGRE.nii.gz')):missing.append('echo-'+str(j))
        skipped=[p for p in parents if p in state and state[p]['status']=='missing']
        state[k]=dict(status='missing' if missing or skipped else 'pending',missing=missing+skipped,cpus=min(a.cpus,threads))
    print('Inputs',source_session,'outputs',root,flush=True)
    print('Skipped', {k:v['missing'] for k,v in state.items() if v['missing']},flush=True)
    if set(requested)=={'mra'} and state['mra']['status']=='missing':
        print('No eligible MRA and T1 pair. No derivatives created.')
        return
    common=[sys.executable,'-Bu',str(HERE/'worker.py'),'--subject',sub,'--session',ses,'--bids',str(bids),
            '--view',str(view),'--out',str(out),'--tools',str(tools),'--supplemental',str(extra),'--gradient-frame',a.gradient_frame,'--t1-fnirt-mm',a.t1_fnirt_mm]
    if not os.getenv('FSLDIR'): raise SystemExit('Set FSLDIR to your FSL installation')
    os.environ.update(OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',PYTHONNOUSERSITE='1',PYTHONDONTWRITEBYTECODE='1')
    os.environ['PATH']=os.pathsep.join(filter(None,(os.environ['FSLDIR']+'/share/fsl/bin',os.environ['FSLDIR']+'/bin',os.getenv('WORKBENCH_BIN'),os.getenv('PATH'))))
    private_digest = dictionary_digest()
    print('IDP export enabled' if CONFIGURED else 'Image-only processing. HEAD_IDP_DIR not set.',flush=True)
    available=[k for k in state if state[k]['status']=='pending']
    if not available:pr.error('No eligible images for the requested steps')
    if not a.execute:
        sdc=bold_sdc(root,candidate) if 'bold' in available else 'none'
        sp.run(common+['--sdc',sdc,'--steps',','.join(available)],check=True)
        print('Dry run. No derivative was created.')
        return
    logs=root/'logs'
    logs.mkdir(parents=True,exist_ok=True)
    lock=(logs/'.driver.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    signature={'dictionary_sha256':private_digest, 't1_fnirt_mm':a.t1_fnirt_mm,'gradient_frame':a.gradient_frame,'asl_protocol':hashlib.sha256(protocol.read_bytes()).hexdigest() if protocol.is_file() else None,'session':str(source_session),'selection':selection['files'],'inputs':snapshot(source_session),'auxiliary':snapshot(extra/sub/ses),
        'tools':str(tools),'fsl':os.environ['FSLDIR'],'source':{p.name:hashlib.sha256(p.read_bytes()).hexdigest()
        for p in HERE.iterdir() if p.suffix in ['.py','.sh','.sha256']}}
    if 'bold' in available or 'surface' in available:
        import fnit.head_regress as regression
        signature['head_regress_sha256']=hashlib.sha256(Path(regression.__file__).read_bytes()).hexdigest()
    binding=logs/'driver.json'
    if binding.exists():
        if json.loads(binding.read_text())!=signature:raise ValueError('Source or inputs changed. Use a fresh derivative root.')
    elif any(logs.glob('*.done.json')) or (root/'idp').exists():
        raise ValueError('Unbound results. Select a separate derivative root.')
    else:write(binding,signature)
    write(logs/'selection.json',selection)
    final=root/'mni/finalized.json'
    if final.exists():
        prior=json.loads(final.read_text())
        if 'autoptx' in prior['stages'] and json.loads((root/'autoptx/summary.json').read_text())['success']!=27:
            raise ValueError('Incomplete AutoPtx tracts in archived visit')
        if set(available)-set(prior['stages']):raise ValueError('New stages need the original working layout or a separate output root')
        sp.run([sys.executable,'-B',str(HERE/'check_mni.py'),'--out',str(root)],check=True)
        if CONFIGURED:sp.run([sys.executable,'-B',str(HERE/'check_table.py'),'--out',str(root),'--tools',str(tools)],check=True)
        print('Verified existing session',final)
        return
    os.environ.update(MPLCONFIGDIR=str(logs/'mpl'),MPLBACKEND='Agg')
    def run(k):
        sdc=bold_sdc(root,candidate) if k in ('bold','surface') else 'none'
        args=common+['--sdc',sdc,'--steps',k,'--threads',str(state[k]['cpus']),'--execute']
        with (logs/(k+'.worker.log')).open('a') as file:
            return sp.run(args,stdout=file,stderr=sp.STDOUT).returncode
    def update():
        idp_rc=0
        if CONFIGURED:
            with (logs/'idp.log').open('a') as file:
                idp_rc=sp.run([sys.executable,'-Bu',str(HERE/'export_idp.py'),'--out',str(root),'--tools',str(tools)],
                              stdout=file,stderr=sp.STDOUT).returncode
        with (logs/'mni.log').open('a') as file:
            mni_rc=sp.run([sys.executable,'-Bu',str(HERE/'mni.py'),'--out',str(root),'--tools',str(tools),
                           '--jobs',str(min(a.cpus,3))],stdout=file,stderr=sp.STDOUT).returncode
        return idp_rc or mni_rc
    # Array tasks share one CPU and memory allocation across the whole visit.
    # Keep the original parallel scheduler for independent non-compact runs.
    serial=os.getenv('HEAD_COMPACT')=='1'
    waiting=list(available)
    running={}
    write(logs/'progress.json',state)
    with ThreadPoolExecutor(max_workers=len(plan)) as pool,ThreadPoolExecutor(max_workers=1) as publisher:
        publish=None if serial else publisher.submit(update)
        while waiting or running:
            room=a.cpus-sum(state[k]['cpus'] for k in running.values())
            for k in waiting[:]:
                if serial and running:break
                parents=plan[k][0]
                if any(state[d]['status'] in ['failed','blocked'] for d in parents):
                    state[k]['status']='blocked'
                    waiting.remove(k)
                elif state[k]['cpus']<=room and all(state[d]['status'] in ['done','partial'] for d in parents):
                    room-=state[k]['cpus']
                    state[k].update(status='running',start=stamp())
                    print(stamp(),'start',k,flush=True)
                    running[pool.submit(run,k)]=k
                    waiting.remove(k)
            write(logs/'progress.json',state)
            if not running:
                if waiting and not any(state[d]['status']=='blocked' for d in state):raise RuntimeError('Unresolved dependencies')
                continue
            ended,_=wait(running,return_when=FIRST_COMPLETED)
            for task in ended:
                k=running.pop(task)
                rc=task.result()
                state[k].update(status='done' if rc==0 else 'failed',end=stamp(),returncode=rc)
                print(stamp(),k,state[k]['status'],flush=True)
            write(logs/'progress.json',state)
            if publish is not None and publish.done():publish=publisher.submit(update)
    export_rc=update()
    if not export_rc and a.steps=='all' and not any(v['status'] in ['failed','blocked','partial'] for v in state.values()):
        sp.run([sys.executable,'-Bu',str(HERE/'finalize.py'),'--out',str(root),'--tools',str(tools),'--execute'],check=True)
    elif not export_rc:
        if CONFIGURED:sp.run([sys.executable,'-B',str(HERE/'check_table.py'),'--out',str(root),'--tools',str(tools)],check=True)
        sp.run([sys.executable,'-B',str(HERE/'check_mni.py'),'--out',str(root)],check=True)
    if export_rc or any(v['status'] in ['failed','blocked','partial'] for v in state.values()):
        raise SystemExit('Partial results. Inspect logs/progress.json and logs/idp.log.')
    if CONFIGURED:print('IDPs',root/'idp',flush=True)
    print('Derivatives',root,flush=True)
if __name__=='__main__': main()
