"""FNIT multimodal MRI pipeline. Process one visit or a BIDS dataset."""
import os, sys, argparse, re, time, json, subprocess, hashlib
from pathlib import Path
BASE=Path(__file__).resolve().parent
sys.path[:0]=[str(BASE/'src'),str(BASE/'bench')]
import measurement_schema as ms
from export import export,read,write
import run

def verified_release(work,path,request,digest):
    """The driver has checked its input/code bindings. Verify the sealed files as well."""
    if not (work/'complete.json').is_file() or not (path/'.fnit_release').is_file():return
    previous=read(work/'complete.json')
    if previous.get('directory')!=str(path) or previous.get('route')!=request:return
    manifest=path/'validation/files.sha256'
    if not manifest.is_file() or digest(manifest)!=previous.get('manifest_sha256'):return
    for line in manifest.read_text().splitlines():
        checksum,relative=line.split('  ',1)
        file=path/relative
        if not file.is_file() or not file.resolve().is_relative_to(path) or digest(file)!=checksum:return
    if read(path/'validation/delivery.json')==previous.get('receipt'):
        return dict(previous,reused=True)

def run_head(subject,session=None,*,bids=None,supplemental=None,assets=None,calibration=None,
             check_only=False,stage_only=False,batch='head',picks=None,allow_no_sdc=True,site=None,dwi_mni='bip',compact=False):
    os.umask(0o077)
    head=Path(os.environ['HEAD']).resolve()
    root=Path(os.environ['O']).resolve()
    if not (re.fullmatch(r'sub-[A-Za-z0-9]+',subject) and (not session or re.fullmatch(r'ses-[A-Za-z0-9]+',session))
            and re.fullmatch('[A-Za-z0-9_-]+',batch)):raise ValueError('Check subject, session and batch')
    bids=Path(bids or head/'bids').resolve()
    if site and not re.fullmatch(r'[A-Za-z0-9_-]+',site):raise ValueError('Invalid site label')
    namespace=Path('site-'+site) if site else Path()
    from bids_stage import choose_scans,materialize
    sup=Path(supplemental or bids.parent/'supplemental').resolve()
    assets=Path(assets or root/'assets').resolve()
    ms.configure(assets)
    request,items=choose_scans(bids,subject,session,sup,picks=picks,calibration=calibration,allow_no_sdc=allow_no_sdc)
    from tof_select import select_tof
    mra=select_tof(bids,subject,session,(picks or {}).get('mra'),auto=True)
    if mra['status']=='selected' and not request['t1']:
        mra.update(status='skipped',reason='MRA requires a matched whole-brain T1w')
    if mra['status']=='selected':
        from vessels import checkpoint, WEIGHT_SHA256
        checkpoint(assets)
        if not (assets/'MNI152_T1_1mm_brain_mask.nii.gz').is_file():
            raise FileNotFoundError("Missing MNI152_T1_1mm_brain_mask.nii.gz")
        mra['model_sha256']=WEIGHT_SHA256
    request['mra']=mra
    if mra['status']=='skipped':request['skipped']['mra']=mra['reason']
    session=request['session']
    print(json.dumps({k:v for k,v in request.items() if k!='source_files'},ensure_ascii=False),flush=True)
    request_dir=root/'requests'/namespace/batch/subject/session
    bids,sup=materialize(request,items,request_dir)
    inp=bids/subject/session
    scanner=sup/subject/session
    if not inp.is_dir() or not (assets/'MNI152_T1_1mm.nii.gz').is_file():raise ValueError('Missing visit or assets')
    run.check_code()
    from asl import select
    from mni import digest
    info=select(inp,scanner)
    if calibration and (not info or 'asl' not in info):raise ValueError('A calibration file requires raw ASL pairs')
    if calibration:calibration=Path(calibration).resolve(strict=True)
    profile=run.diffusion_acquisition(inp)
    stages=run.applicable(inp,list(run.STAGES),assets,dwi_mni)
    msm_path=Path(os.environ.get('FNIT_MSM_EXTENSION',assets/'msmall/build'))
    msm_skip=None
    if not request['func']:msm_skip='No eligible resting-state projection'
    elif 'func.surface' in stages:msm_skip=stages['func.surface']
    elif not request['t1']:msm_skip='No paired whole-brain T1w'
    elif 'T2w' in request['skipped'] and not any(inp.glob('anat/*_FLAIR.nii.gz')):msm_skip='No paired FLAIR or T2w for CA_CAT'
    elif not (assets/'oxford_dedrift').is_dir():msm_skip='Missing Oxford UKB DeDrift templates'
    elif not (assets/'hcppipelines/global/templates/MSMAll').is_dir():msm_skip='No HCP MSMAll atlas'
    elif not (msm_path/'_fusion_native.so').is_file():msm_skip='FNIT fusion extension not built'
    if request['func'] and 'func.volume' not in stages:
        from fnit.head_regress import MODEL
        request['fmri_nuisance']=MODEL
    request['msmall']=msm_skip or 'CA_CAT'
    request['dwi_mni']=dwi_mni
    if msm_skip:request['skipped']['MSMAll']=msm_skip

    result=dict(route=request,site=site,subject=subject,session=session,skips=stages,dwi=profile,asl=('pairs' if info and 'asl' in info else 'scanner' if info else 'absent'),
                pairs=len(info.get('pairs',[])) if info else 0)
    if profile in ('DTI64','DTI'):
        from dti_single import inputs
        result['single_shell']=inputs(inp)[1]
    print(json.dumps(result,ensure_ascii=False),flush=True)
    if check_only or len(stages)==len(run.STAGES):return result
    work=root/'processing'/namespace/batch/(subject+'-FNIT')/session
    work.mkdir(exist_ok=True,parents=True)
    wall=time.monotonic()
    from directory_lock import directory_lock
    with directory_lock(work/'.pipeline.lock'):
        paths=[p for p in sorted(scanner.glob('*/*')) if p.is_file() and ('ASL' in p.name or 'asl' in p.name or 'm0scan' in p.name)]
        if info:
            from fnit.head_asl import bind as asl_binding, signals
            paths.extend([Path(asl_binding.__file__),Path(signals.__file__),BASE/'bench/perf_qc.py'])
            if (scanner/'asl_dicom.json').is_file():paths.append(scanner/'asl_dicom.json')
        if calibration:paths.append(calibration)
        if mra['status']=='selected':
            paths.extend([Path(mra['source']),BASE/'src/mra.py',BASE/'src/tof_select.py',BASE/'src/vessels.py',
                          BASE/'src/tof_lee.py',BASE/'src/tof_registration.py',BASE/'src/tof_panels.py',
                          assets/'mra/VesselBoost/manual_0429',assets/'MNI152_T1_1mm_brain_mask.nii.gz'])
        paths.extend([BASE/'pipeline.py',BASE/'bench/finalize.py',BASE/'bench/volume_extra.py',BASE/'bench/volume_surface.py'])
        frozen={str(p):digest(p) for p in paths}
        frozen.update(msm=msm_skip or str(msm_path),dwi_mni=dwi_mni)
        bind=work/'additional_sources.json'
        if bind.is_file() and frozen!=read(bind):raise ValueError('Changed protocol or code. Select a fresh --batch.')
        write(bind,frozen)
        write(work/'input_selection.json',request)
        run.run(bids,subject,session,out=work,assets=assets,supplemental=sup,dwi_mni=dwi_mni)
        folder=subject if compact and not stage_only else subject+'-FNIT'
        path=(root/'release_staging_v11' if stage_only else ms.output_root())/namespace/folder/session
        if not stage_only:
            prior=verified_release(work,path,request,digest)
            if prior:return prior
        def execute(name,script,*args):
            log=work/'logs'/(name+'.log')
            print('start',name,flush=True)
            key={'QSM_CSF':'qsm','ASL':'asl','MSMAll':'func.msmall','dualreg_volume':'dualreg.volume',
                 'dualreg_surface':'dualreg.surface','QSM_QC':'qsm.check','ASL_QC':'asl.check','WMH_QC':'wmh.check',
                 'MSMAll_QC':'func.msmall.check'}.get(name,name)
            stamp=work/'logs'/key
            Path(str(stamp)+'.started').write_text(str(time.time()))
            with log.open('a') as f:
                subprocess.run([sys.executable,'-Bu',str(BASE/script),*map(str,args)],env=dict(os.environ,PYTHONPATH=run.worker_pythonpath()),stdout=f,stderr=subprocess.STDOUT,check=True)
            Path(str(stamp)+'.complete').write_text(str(time.time()))
        from qsm_units import raw_path
        if request['t1'] and raw_path(work/'gre').is_file():
            execute('QSM_CSF','src/qsm_csf.py','--session',inp,'--work',work,'--assets',assets)
        if info and request['t1']:
            extra=['--calibration',calibration] if calibration else []
            execute('ASL','src/asl.py','--session',inp,'--supplemental',scanner,'--work',work,'--assets',assets,*extra)
        if mra['status']=='selected':
            execute('mra','src/mra.py','--source',mra['source'],'--anat',work/'anat',
                    '--template',assets/'MNI152_T1_1mm.nii.gz','--work',work,'--prefix',subject+'_'+session)
            from mni import index
            index(work)
        write(work/'mra_selection.json',mra)
        volumes=work.parent/(session+'-volumes')
        surface=work/'func'
        if msm_skip is None:
            surface=work/'msmall-v11'
            os.environ['FNIT_MSM_EXTENSION']=str(msm_path)
            if (surface/'run_all.json').is_file():
                from func_nuisance import verify_registered
                verify_registered(work/'func',surface)
            else:
                execute('MSMAll','src/bip_msmall.py','--anat',work/'anat','--func',work/'func',
                        '--assets',assets,'--out',surface,'--stage','all','--modes','CA_CAT')
            execute('MSMAll_QC','bench/msmall_qc.py','--func',work/'func','--msmall',surface,'--out',work/'comparison/msmall')
        if request['func'] and 'func.surface' not in stages:
            for space,folder in [('volume',work/'func'),('surface',surface)]:
                execute('dualreg_'+space,'src/bip_rest.py','--func',folder,'--assets',assets,'--out',work/'dualreg','--stage',space)
        for module in (['volume_extra','volume_surface'] if request['t1'] else []):
            execute(module,'bench/'+module+'.py','--native',work,'--out',volumes)
        table=work/'tables'
        (work/'logs/export.started').write_text(str(time.time()))
        export(inp,work,table,volumes if request['t1'] else None)
        (work/'logs/export.complete').write_text(str(time.time()))
        comparison=work/'comparison';comparison.mkdir(exist_ok=True)
        if (work/'gre/qsm_reference.json').is_file():execute('QSM_QC','bench/qsm_qc.py','--work',work,'--out',comparison)
        if info and request['t1']:execute('ASL_QC','bench/perf_qc.py','--work',work,'--out',comparison)
        if (work/'anat/bianca_qc.json').is_file():
            execute('WMH_QC','bench/check_wmh.py',work,comparison)
        execute('timing','bench/summarize.py','--native',work,'--out',comparison,'--idp',table)
        extra=[] if stage_only else ['--publish']
        if compact:extra+=['--compact']
        if request['t1']:extra+=['--volumes',volumes]
        if site:extra+=['--site',site]
        execute('finalize','bench/finalize.py','--work',work,'--session',inp,'--idp',table,
              '--assets',assets,'--comparison',comparison,*extra)
        result['manifest_sha256']=digest(path/'validation/files.sha256')
        result.update(directory=str(path),receipt=read(path/'validation/delivery.json'),seconds_this_invocation=time.monotonic()-wall)
        write(work/'complete.json',result)
        print(path,flush=True)
        return result

def run_one(**params):
    from tof_select import select_tof
    from directory_lock import directory_lock
    from mni import index
    os.umask(0o077)
    anatomy=params.pop("anatomy")
    if not params.pop("mra_only"):
        return run_head(**params)
    subject, site, batch = (params[k] for k in ("subject", "site", "batch"))
    if not re.fullmatch('[A-Za-z0-9_-]+',batch) or (site and not re.fullmatch('[A-Za-z0-9_-]+',site)):
        raise ValueError("Invalid site or batch")
    root=Path(params["bids"])
    selection=select_tof(root,subject,params["session"],params["picks"].get("mra"),auto=True)
    visit=selection["session"]
    namespace=Path("site-"+site) if site else Path()
    parent=Path(os.environ["O"])/"angiography"/namespace/batch/(subject+"-FNIT")
    if not anatomy:
        anatomy=Path(os.environ["O"])/"processing"/namespace/batch/(subject+"-FNIT")/visit/"anat"
    anatomy=Path(anatomy)
    template=Path(params["assets"])/"MNI152_T1_1mm.nii.gz"
    report=dict(subject=subject,session=visit,route=selection)
    if selection["status"]=="selected":
        missing=[str(p) for p in [template,*(anatomy/k for k in
                 ("T1.nii.gz","T1_mask.nii.gz","T1_to_MNI_pullras.nii.gz"))] if not p.is_file()]
        if missing:
            selection.update(status="skipped",reason="Missing anatomical prerequisites",missing=missing)
        else:
            from vessels import checkpoint, WEIGHT_SHA256
            checkpoint(params["assets"])
            if not template.with_name("MNI152_T1_1mm_brain_mask.nii.gz").is_file():
                raise FileNotFoundError("Missing MNI152_T1_1mm_brain_mask.nii.gz")
            selection["model_sha256"]=WEIGHT_SHA256
    if params["check_only"]:
        return report
    parent.mkdir(exist_ok=True,parents=True)
    work=parent/visit
    with directory_lock(parent/("."+visit+".lock")):
        if work.exists():
            raise FileExistsError("Choose a new batch to preserve the existing MRA result")
        pending=parent/("."+visit+"-"+str(time.time_ns()))
        pending.mkdir()
        if selection["status"]=="selected":
            from mra import process
            report["qc"]=process(Path(selection["source"]),anatomy,template,pending,subject+"_"+visit)
            index(pending)
        write(pending/"selection.json",selection)
        from qc_gallery import gallery
        report["qc_figures"]=gallery(pending,anatomy)
        pending.rename(work)
    report["directory"]=str(work)
    return report


if __name__=="__main__":
    write(Path(sys.argv[1]),run_one(**json.load(sys.stdin)))

