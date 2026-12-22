"""Subject-level FNIT GPU driver. All quantitative stages run in isolated Python workers."""
import measurement_schema as ms
import argparse,hashlib,json,os,subprocess,sys,time,re
from pathlib import Path
from export import export,write,sha

HERE=Path(__file__).resolve().parent
BENCH=HERE.parent/'bench'
SINGLE_DTI=BENCH/'dti_single.py'
STAGES={
    'anat.core':('anat/qc.json','anat/T1_brain.nii.gz','anat/T1_to_MNI_warp.nii.gz','anat/T1_to_MNI_pullras_2mm.nii.gz','anat/fit_1mm.json'),
    'anat.tissue':('anat/tissue/tissue.json','anat/tissue/tissue_qc.json'),
    'anat.skull':('anat/skull/skull.json','anat/skull/skull_qc.json'),
    'anat.first':('anat/first/T1_first_all_fast_firstseg.nii.gz','anat/first/idps.json','anat/first/first_qc.json'),
    'anat.alignment':('anat/alignment_qc.json',),
    'anat.extended':('anat/bianca_qc.json','anat/WMH_mask.nii.gz'),
    'anat.mesh':('anat/mesh_qc.json','anat/aseg_to_T1.nii.gz','anat/recon/mesh_report.json'),
    'anat.subregions':('anat/subregions_qc.json',),
    'gre.fit':('gre/fit_qc.json','gre/R2star_Hz.nii.gz','gre/T2star_ms.nii.gz'),
    'gre.regions':('gre/regions_qc.json','gre/idps.json'),
    'dwi.core':('dwi/eddy.done.json','dwi/noddi.done.json','dwi/tbss.done.json'),

    'func.motion':('func/motion_qc.json','func/motion_mats.npy','func/motion.par'),
    'func.volume':('func/volume_qc.json','func/clean_native.nii.gz','func/clean_mni.nii.gz',
                   'func/nuisance.tsv','func/nuisance.json','func/confounds.tsv','func/func_mask.nii.gz',
                   'func/func2t1_world.mat','func/idps.json','func/func_mask_mni.nii.gz',
                   'anat/T1_brain_pve_0.nii.gz','anat/T1_brain_pve_2.nii.gz'),
    'func.alignment':('func/alignment_qc.json',),
    'func.surface':('func/surface_qc.json','func/surface/rest.91k.dtseries.nii','func/volume_qc.json',
                    'func/nuisance.json','func/clean_native.nii.gz','func/clean_mni.nii.gz'),
    'dwi.alignment':('dwi/alignment.done.json',),
    'dwi.extended':('dwi/bedpost.done.json','dwi/autoptx.done.json')
}

MAPPING={'anat':'anat','wmh':'anat','regions':'anat','gre':'gre','dwi':'dwi','tracts':'dwi','func':'func'}
for stage in MAPPING:
    STAGES['mni.'+stage]=('mni/'+stage+'/manifest.json',)

def diffusion_acquisition(inp):
    """Prefer the original multishell branch; exclude conventional MSH."""
    if any(inp.glob('dwi/*_acq-NODDI_dwi.nii.gz')):
        return 'NODDI'
    candidates=[p for p in inp.glob('dwi/*_dwi.nii.gz')
                if re.search(r'_acq-DTI(?:64)?_',p.name)]
    if len(candidates)>1:
        raise ValueError('Ambiguous single-shell acquisition: '+', '.join(p.name for p in candidates))
    if not candidates:return None
    return re.search(r'_acq-(DTI(?:64)?)_',candidates[0].name).group(1)

def stage_outputs(name,acquisition,paired=True):
    if name=='dwi.core' and acquisition=='NODDI':
        required=('dwi/native/NODDI_{}.nii.gz','dwi/registration/skeleton/{}.nii.gz')
        return STAGES[name]+('dwi/dtifit.done.json','dwi/registration/skeleton_mask.nii.gz')+tuple(
            path.format(k) for path in required for k in ('ICVF','ISOVF','OD'))
    if name=='dwi.core' and not paired:
        return ('dwi/eddy.done.json','dwi/dtifit.done.json','dwi/tbss.done.json')
    if name=='dwi.core' and acquisition in ('DTI','DTI64'):
        return ('dwi/topup.done.json','dwi/topup/topup_ref.nii.gz',
                'dwi/topup/fieldmap_fout.nii.gz','dwi/eddy.done.json',
                'dwi/dtifit.done.json','dwi/tbss.done.json')
    return STAGES[name]

def stage_order(targets):
    """When both are requested, prepare the DWI TOPUP field before fMRI."""
    ordered=list(targets)
    if 'dwi.core' in ordered:
        pos=next((i for i,key in enumerate(ordered)
                  if key.startswith('func.') or key=='mni.func'),len(ordered))
        if pos<ordered.index('dwi.core'):
            ordered.remove('dwi.core')
            ordered.insert(pos,'dwi.core')
    return ordered

def worker_pythonpath():
    import importlib.util
    mod = importlib.util.find_spec("fnit")
    if not mod or not mod.origin:
        raise ImportError("Install FNIT in the active environment or add its src directory to PYTHONPATH")
    folders = [str(HERE), str(BENCH), str(Path(mod.origin).resolve().parents[1])]
    folders.extend(p for p in os.environ.get("PYTHONPATH", "").split(os.pathsep) if p)
    return os.pathsep.join(dict.fromkeys(folders))

def default_output(subject,session):
    return ms.output_root()/(subject+'-FNIT')/session

def first_root():
    return Path(os.environ.get('FNIT_FIRST_RESOURCES',Path.home()/'fsl/data')).resolve()

def applicable(inp,targets,assets=None,dwi_mni='bip'):
    """Skip absent acquisitions only. Worker-level integrity failures are reported separately."""
    available=lambda s: any(inp.glob(s))
    t1=available('anat/*_acq-wholebrain_T1w.nii.gz')
    flair=available('anat/*_FLAIR.nii.gz')
    paired=available('fmap/*_dir-*_epi.nii.gz')
    requirements={
        'anat':t1,'func':available('func/*_task-rest_bold.nii.gz'),
        'gre':available('anat/*_part-mag_MEGRE.nii.gz'),
        'dwi':diffusion_acquisition(inp) is not None}
    skipped={}
    for name in targets:
        branch,stage=name.split('.')
        if branch=='mni':branch=MAPPING[stage]
        if not requirements[branch]:skipped[name]='Missing '+branch+' input'
        elif name in ('dwi.extended','mni.tracts'):skipped[name]='Tractography disabled for HEAD'
        elif name=='dwi.alignment' and not paired:skipped[name]='No paired TOPUP field'
        elif name in ('anat.extended','mni.wmh') and not flair:skipped[name]='Missing FLAIR'
        elif not t1 and name in {'func.volume','func.alignment','func.surface','gre.regions','dwi.alignment','mni.gre','mni.func'}:
            skipped[name]='Missing whole-brain T1'
    if not (available('fmap/*_acq-bold_fieldmap.nii.gz') or available('func/omit_sdc.json') or
            requirements['dwi'] and paired and _bold_readout(inp)):
        for name in ('func.volume','func.surface','func.alignment','mni.func'):
            if name in targets and name not in skipped:skipped[name]='No matching field or missing PE/readout'
    if assets is not None:
        if 'anat.skull' in targets and t1 and not (assets/'MNI152_T1_2mm_skull.nii.gz').is_file():
            skipped['anat.skull']='Missing skull template'
        if 'anat.first' in targets and t1:
            from fnit.first._resources import FILES as registry
            if any(not (first_root()/f).is_file() for f in registry):
                skipped['anat.first']='Missing official model or FIRST reference template'
    if dwi_mni!='bip':raise ValueError('Expected BIP three-stage FA registration')

    return skipped

def _bold_readout(inp):
    meta=next((inp/'func').glob('*_task-rest_bold.json'),None)
    return bool(meta and set(('PhaseEncodingDirection','EffectiveEchoSpacing','TotalReadoutTime')).issubset(json.loads(meta.read_text())))

def check_code():
    import ast
    forbidden={'nilearn','dipy','nipype','fmriprep','fsl','freesurfer','spm','mrtrix3','afni','ants','SimpleITK'}
    scripts=list(HERE.glob('*.py'))
    scripts.extend(BENCH.glob('*.py'))
    for p in scripts:
        for m in ast.walk(ast.parse(p.read_bytes())):
            names=([i.name for i in m.names] if isinstance(m,ast.Import)
                   else [m.module or ''] if isinstance(m,ast.ImportFrom) else [])
            if any(k.split('.')[0] in forbidden for k in names):
                raise RuntimeError('Non-native neuroimaging dependency '+p.name)
    worker_pythonpath()

def run(bids,subject,session,out=None,assets=None,steps='all',supplemental=None,keep_going=False,dwi_mni='bip'):
    os.umask(0o077)
    for label,pattern in [(subject,r'sub-[a-zA-Z0-9]+'),(session,r'ses-[a-zA-Z0-9]+')]:
        if not re.fullmatch(pattern,label):raise ValueError(label)
    root=Path(bids).resolve()
    inp=root/subject/session
    sup=Path(supplemental).resolve()/subject/session if supplemental else None
    out=(Path(out) if out else default_output(subject,session)).resolve()
    print('Output',out,flush=True)
    if assets is None:assets=Path(os.environ['O'])/'assets'
    assets=Path(assets).resolve()
    ms.configure(assets)
    if not inp.is_dir() or not assets.is_dir() or out==root or root in out.parents:raise ValueError('Check BIDS, output and assets')
    targets=stage_order(list(STAGES) if steps=='all' else steps.split(','))
    if not targets or set(targets)-set(STAGES)-{'export'}:raise ValueError('Unknown stages '+steps)
    if 'export' in targets and len(targets)>1:raise ValueError('Export is automatic after any selected steps')
    log=out/'logs';log.mkdir(parents=True,exist_ok=True)
    from directory_lock import directory_lock
    with directory_lock(out/'.driver.lock'):
        from fnit.head_qsm import units
        from qsm_units import checked,scanner_files
        qsm=scanner_files(sup/'scanner') if sup else []
        if len(qsm)>1:raise ValueError('Ambiguous QSM input')
        vendor=out/'gre/QSM_vendor.nii.gz'
        if vendor.exists() and (steps=='export' or (out/'.pilot.json').is_file()):
            provenance=checked(vendor)['QSMProvenance']
            if sup and (not qsm or sha(qsm[0])!=provenance['SourceSHA256']
                        or sha(units.sidecar(qsm[0]))!=provenance['SourceSidecarSHA256']):
                raise ValueError('QSM inputs changed. Use a fresh batch.')
        if (out/'.pilot.json').is_file():
            from export import read
            pilot=read(out/'.pilot.json')
            if pilot['bids_session']!=str(inp):raise ValueError('Pilot session mismatch')
            if steps=='all':
                accepted=read(out/'validation/delivery.json')
                if (out/'func/volume_qc.json').is_file():
                    from fnit.head_regress import MODEL
                    if read(out/'func/volume_qc.json').get('nuisance',{}).get('model')!=MODEL:
                        raise ValueError('Legacy fMRI output. Select a new batch for nuisance regression.')
                for section in ('main','mni'):
                    for key,value in read(out/'validation'/(section+'_sha256.json')).items():
                        path=out/key
                        if value.startswith('LINK '):
                            if not path.is_symlink() or not path.exists() or os.readlink(path)!=value[5:]:raise ValueError(key)
                        elif not path.is_file() or sha(path)!=value:raise ValueError('Changed pilot output '+key)
                print('Verified existing pilot',accepted['idps_finite'],'values. For new processing, specify a fresh --out.')
                return read(out/'idp/coverage.json')
        if targets==['export']:
            # Reject cross-subject labels for individual stage runs too.
            src=out/'dwi/source.json'
            bound=out/'binding.json'
            if bound.is_file() and json.loads(bound.read_text())['bids_session']!=str(inp):raise ValueError('Wrong session label')
            if src.exists() and json.loads(src.read_text())['session']!=str(inp):raise ValueError('Wrong DWI session')
            return export(inp,out)
        check_code()
        acquisition=diffusion_acquisition(inp)
        single=acquisition in ('DTI','DTI64')
        if single and not SINGLE_DTI.is_file():raise FileNotFoundError(SINGLE_DTI)
        skipped=applicable(inp,targets,assets,dwi_mni)
        write(log/'skipped.json',skipped)
        inputs=list(inp.glob('*/*'))
        reconstruct=not qsm and any(inp.glob('anat/*_part-phase_MEGRE.nii.gz'))
        if sup:inputs+=list((sup/'scanner').glob('*_desc-QSM*_mask.nii*'))+list((sup/'scanner').glob('*_QSM.*'))+list((sup/'scanner').glob('*_SWIcombined.*'))
        binding={'bids_session':str(inp),'assets':str(assets),'supplemental':str(sup),
                 'inputs':{str(p):sha(p) for p in sorted(inputs) if p.is_file() and 'acq-MSH' not in p.name},
                 'code':{p.name:sha(p) for p in HERE.glob('*.py') if '_compare' not in p.name},
                 'schemas':{p.name:sha(p) for p in ms.files()}}
        if any(inp.glob('func/*_task-rest_bold.nii.gz')):
            from fnit import head_regress
            binding['code']['head_regress']=sha(Path(head_regress.__file__))
            binding['fmri_nuisance']=head_regress.MODEL
        if qsm or reconstruct:
            for script in Path(units.__file__).parent.glob('*.py'):
                binding['code']['head_qsm/'+script.name]=sha(script)
        binding.update(dwi_mni=dwi_mni,resources=str(first_root()),skips=applicable(inp,list(STAGES),assets,dwi_mni))
        if single:
            binding['code']['bench/dti_single.py']=sha(SINGLE_DTI)
            binding['dwi_acquisition']=acquisition
        file=out/'binding.json'
        if file.exists():
            if json.loads(file.read_text())!=binding:raise ValueError('Binding changed. Use a new output directory.')
        elif any((out/k).exists() for k in ('anat','gre','dwi','func')):
            raise ValueError('For direct module runs use --steps export or choose a new driver output.')
        else:write(file,binding)
        env=os.environ.copy()
        env['PYTHONPATH']=worker_pythonpath()
        env['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
        env['PYTHONNOUSERSITE']='1'
        for k in ['FSLDIR','FSLOUTPUTTYPE','FREESURFER_HOME','SUBJECTS_DIR','FS_LICENSE']:env.pop(k,None)
        failed={}
        for name in targets:
            if name in skipped:
                print('skip',name,skipped[name],flush=True)
                continue
            mod,stage=name.split('.')
            receipt=log/(name+'.json')
            outputs=[out/x for x in stage_outputs(name,acquisition,any(inp.glob('fmap/*_dir-*_epi.nii.gz')))]
            reusable=True
            if name=='mni.dwi' and acquisition=='NODDI':
                stem=subject+'_'+session+'_space-MNI152_res-2_model-NODDI_'
                outputs.extend(out/'mni/dwi'/(stem+k+'map.nii.gz') for k in ('ICVF','ISOVF','OD'))
            if name=='mni.func':
                stem=subject+'_'+session+'_space-MNI152_res-2_task-rest_desc-AROMA_bold'
                outputs.extend(out/'mni/func'/(stem+ext) for ext in ('.nii.gz','.json'))
                outputs.extend([out/'func/volume_qc.json',out/'func/clean_mni.nii.gz'])
                if any((out/'mni/func').glob('*_desc-preAROMA_bold.*')):
                    raise ValueError('Legacy BOLD output. Select a fresh batch.')
            if qsm and name=='gre.fit':
                outputs.extend([vendor,out/'gre/QSM_vendor.json'])
                if any((sup/'scanner').glob('*_desc-QSMcoverage_mask.nii*')):
                    outputs.append(out/'gre/QSM_input_mask.nii.gz')
            if reconstruct and name=='gre.fit':
                from fnit.head_qsm.reconstruct import reconstruction_files
                outputs.extend(out/'gre'/file for file in reconstruction_files())
            if (qsm or reconstruct) and name=='gre.regions':
                outputs=[out/'gre/regions_qc.json',out/'gre/base_idps.json']
                combined=out/'gre/idps.json'
                if outputs[1].is_file() and combined.is_file():
                    values=json.loads(combined.read_text())
                    reusable=all(values.get(k)==v for k,v in json.loads(outputs[1].read_text()).items())
                else:reusable=False
            if (qsm or reconstruct) and name=='mni.gre':
                stem=subject+'_'+session+'_space-MNI152_res-1_desc-scanner_QSM'
                if reconstruct:stem=stem.replace('desc-scanner','desc-reconstructed')
                outputs.extend(out/'mni/gre'/(stem+ext) for ext in ('.nii.gz','.json'))
            if reusable and receipt.exists() and all(p.is_file() and p.stat().st_size for p in outputs):
                d=json.loads(receipt.read_text())
                if d.get('ok') and all(d['sha256'].get(str(p))==sha(p) for p in outputs):
                    print('verified',name,flush=True)
                    continue
            script=SINGLE_DTI if mod=='dwi' and single else HERE/(mod+'.py')
            args=[sys.executable,'-Bu',str(script),'--stage',stage,'--session',str(inp),
                  '--out',str(out/mod),'--assets',str(assets)]
            if name in ('anat.tissue','anat.skull','anat.first'):
                kind=name.split('.')[1]
                args=[sys.executable,'-Bu',str(HERE/'struct_native.py'),'--stage',kind,'--anat',str(out/'anat'),'--out',str(out/'anat'/kind)]
                args+=['--resources',str(first_root())] if kind=='first' else ['--assets',str(assets)]
            if mod=='mni':args[args.index('--out')+1]=str(out)
            if mod in ('gre','func') or name in ('dwi.alignment','dwi.core'):args+=['--anat',str(out/'anat')]
            if mod=='gre' and sup:args+=['--supplemental',str(sup)]
            if name=='anat.subregions':
                args=[sys.executable,'-Bu',str(HERE/'anat_subregions.py'),'--out',str(out/'anat'),'--assets',str(assets),'--stage','all']
            if name=='func.alignment':
                args=[sys.executable,'-Bu',str(HERE/'func_alignment.py'),'--out',str(out/'func'),'--anat',str(out/'anat')]
            print('start',name,flush=True)
            t=time.perf_counter()
            (log/(name+'.started')).write_text(str(time.time()))
            (log/(name+'.source')).write_text(sha(Path(args[2]))+'  '+str(args[2])+'\n')
            with (log/(name+'.log')).open('a') as fp:
                proc=subprocess.run(args,env=env,stdout=fp,stderr=subprocess.STDOUT)
            ok=proc.returncode==0 and all(p.is_file() and p.stat().st_size for p in outputs)
            write(receipt,dict(ok=ok,exit=proc.returncode,argv=args,seconds=time.perf_counter()-t,
                               sha256={str(p):sha(p) for p in outputs if p.is_file()}))
            if ok:(log/(name+'.complete')).write_text(str(time.time()))
            if not ok:
                failed[name]=str(log/(name+'.log'))
                if not keep_going:break
        if any(k.startswith('mni.') for k in targets) and list((out/'mni').glob('*/manifest.json')):
            from mni import index
            index(out)
        data=export(inp,out)
        if failed:raise RuntimeError(f'Incomplete stages {failed}')
        return data

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',help='Session folder. Default HEAD/derivatives/head/sub-<id>-FNIT/ses-<id>')
    p.add_argument('--assets',help='Default FNIT run assets')
    for k in ['bids','subject','session']:p.add_argument('--'+k,required=True)
    p.add_argument('--supplemental')
    p.add_argument('--steps',default='all',help='all, export, or comma-separated list in execution order: '+','.join(STAGES))
    p.add_argument('--keep-going',action='store_true')
    run(**vars(p.parse_args()))
