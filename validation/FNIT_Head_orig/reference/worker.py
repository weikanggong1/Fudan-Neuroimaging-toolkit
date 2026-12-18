#!/usr/bin/env python3
"""HEAD multi-modal BIDS workflow. Read-only preflight is the default."""
from pathlib import Path
import argparse,sys,os,json,subprocess as sp,atexit,datetime,hashlib,re,shutil
import nibabel as nb
import numpy as np
from dwi_inputs import load_inputs
from susceptibility import discover

here=Path(__file__).resolve().parent
base=Path(os.environ.get('HEAD_REFERENCE_ROOT',Path.cwd())).resolve()
stages='fs_extra anat mra asl asl_reg bianca freesurfer dwi noddi tbss bedpost autoptx gre gre_reg bold surface'.split()
names={'anat':'anat','bianca':'bianca','freesurfer':'subjects','bold':'func'}
deps={'asl_reg':['anat','asl'],'fs_extra':['freesurfer'],'gre_reg':['anat','gre'],'freesurfer':['anat'],'bianca':['anat'],'noddi':['dwi'],'bedpost':['dwi'],'tbss':['noddi'],'autoptx':['tbss','bedpost'],'bold':['anat'],'surface':['bold','freesurfer']}
deps['mra']=['anat']
def fail(msg):raise SystemExit(msg)
def one(path,pattern):
    files=sorted(path.glob(pattern))
    if len(files)!=1:fail(f'Expected one {path}/{pattern}, found {len(files)}')
    return files[0].resolve()
def js(f):return json.loads(Path(f).read_text())
def sha(f):return hashlib.sha256(Path(f).read_bytes()).hexdigest()
def required(f):
    if not Path(f).is_file() or Path(f).stat().st_size<1:fail('missing file '+str(f))
def emit(k,v):os.environ[k]=str(v)
def dt():return datetime.datetime.now().astimezone().isoformat(timespec='seconds')
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--bids',type=Path,default=base/'bids')
    p.add_argument('--out',type=Path,default=base/'derivatives/head-reference')
    p.add_argument('--supplemental',type=Path,default=base/'supplemental')
    p.add_argument('--tools',type=Path,default=base/'tools')
    p.add_argument('--subject',required=True);p.add_argument('--session',default='01')
    p.add_argument('--steps',default='all',help='comma-separated stages. Dependencies are included.')
    p.add_argument('--gradient-frame',choices=['rotated','ukb'],default='rotated')
    p.add_argument('--engine',choices=['cpu','cuda'],default='cpu')
    p.add_argument('--threads',type=int,default=2)
    p.add_argument('--sdc',choices=['gre','topup'],default='gre')
    p.add_argument('--t1-fnirt-mm',choices=('1','2'),default=os.getenv('HEAD_T1_FNIRT_MM','1'))
    p.add_argument('--anat-mm',choices=['1','0.8'],default='1')
    p.add_argument('--surface-reg',choices=['MSMSulc','FS'],default='MSMSulc')
    p.add_argument('--execute',action='store_true',help='actually run planned steps')
    a=p.parse_args()
    if not 1<=a.threads<=128:fail('Check --threads')
    if a.engine=='cuda' and not os.getenv('CUDA_VISIBLE_DEVICES'):fail('Choose an available CUDA_VISIBLE_DEVICES explicitly')
    if a.sdc=='topup':deps['bold'].append('dwi')
    sub='sub-'+a.subject.removeprefix('sub-');ses='ses-'+a.session.removeprefix('ses-')
    for q in (sub,ses):
        if not re.fullmatch(r'(sub|ses)-[A-Za-z0-9]+',q):fail('Use alphanumeric BIDS labels')
    session=a.bids.resolve()/sub/ses
    single=not any(session.glob('dwi/*_acq-NODDI_dwi.nii.gz')) and any(session.glob('dwi/*_acq-DTI64_dwi.nii.gz'))
    label='DTI64' if single else 'NODDI'
    if any(session.glob('anat/*_acq-wholebrain_T1w.nii.gz')):deps['dwi']=['anat']
    if single:deps['tbss']=['dwi']
    requested=stages if a.steps=='all' else a.steps.split(',')
    mra_image=None
    if 'mra' in requested and any(session.glob('anat/*_angio.nii.gz')):
        from mra import discover as discover_mra
        mra_image=discover_mra(session)
    want=set()
    def add(k):
        if k not in stages:fail('Valid steps: '+','.join(stages))
        if single and k=='noddi':return
        if k=='mra' and mra_image is None:return
        want.add(k)
        for d in deps.get(k,[]):add(d)
    for step in requested:add(step)
    plan=[k for k in stages if k in want]
    bids=a.bids.resolve(); data=bids/sub/ses; extras=a.supplemental.resolve()/sub/ses
    root=a.out.resolve(); out=root/sub/ses; tools=a.tools.resolve()
    if bids==root or bids in root.parents or root in bids.parents:fail('Use a separate derivatives root')
    if not data.is_dir():fail('Missing '+str(data))
    required(bids/'dataset_description.json')
    if 'mra' in requested and mra_image is None:
        print('Skipped mra: no eligible 3D TOF angiogram')
        if set(requested)=={'mra'}:return
    if any(not re.fullmatch(r'[/A-Za-z0-9_.+-]+',str(v)) for v in (data,here,out,tools,extras)):fail('Tool paths must not contain spaces or shell metacharacters')
    get=os.environ.get
    if not get('FSLDIR'):fail('Set FSLDIR to your FSL installation')
    if want.intersection({'freesurfer','surface','fs_extra'}) and not get('FREESURFER_HOME'):
        fail('Set FREESURFER_HOME for the requested FreeSurfer steps')
    fsl=Path(get('FSLDIR')).resolve()
    fs=Path(get('FREESURFER_HOME') or tools/'freesurfer').resolve()
    anat=out/'anat'
    env=dict(OUT=out,TOOLS=tools,FSLDIR=fsl,FSLOUTPUTTYPE='NIFTI_GZ',FREESURFER_HOME=fs,SUBJECTS_DIR=out/'subjects',
        FS_SUBJECT=sub+'_'+ses,HCPPIPEDIR=tools/'hcp',BIANCA_MODEL=tools/'bianca/bianca_class_data',
        HPIPE_PYTHON=sys.executable,AMICO_PYTHON=get('AMICO_PYTHON',sys.executable),
        AROMA_PYTHON=get('AROMA_PYTHON',sys.executable),AROMA_DIR=Path(get('AROMA_DIR',tools/'ICA-AROMA')),SURFACE_REG=a.surface_reg,
        T1=anat/'T1.nii.gz',T1BRAIN=anat/'T1_brain.nii.gz',T1MASK=anat/'T1_mask.nii.gz',
        T12MNI=anat/'T1_to_MNI_warp.nii.gz',WMSEG=anat/'wmseg.nii.gz',MNI2=fsl/'data/standard/MNI152_T1_2mm_brain.nii.gz',
        DWI_TOPUP_REF=out/'dwi/topup_ref.nii.gz',DWI_TOPUP_HZ=out/'dwi/topup_hz.nii.gz',
        NTHREADS=a.threads,HEAD_T1_FNIRT_MM=a.t1_fnirt_mm,BOLD_SDC=a.sdc,ANAT_MM=a.anat_mm,ENGINE=a.engine,GRADIENT_FRAME=a.gradient_frame,
        OPENBLAS_NUM_THREADS=1,OMP_NUM_THREADS=a.threads,MKL_NUM_THREADS=1,FS_DISABLE_AUTO_UPDATE=1,
        PYTHONDONTWRITEBYTECODE=1,PYTHONNOUSERSITE=1,FSLSUB_PARALLEL=a.threads)
    for k,v in env.items():emit(k,v)
    emit('PATH',':'.join(map(str,[fsl/'share/fsl/bin',Path(get('WORKBENCH_BIN',tools/'workbench/bin_rh_linux64')),fs/'bin',fs/'fsfast/bin',fs/'mni/bin',fsl/'bin',get('PATH','/usr/bin:/bin')])))
    emit('DIPY_HOME',out/'logs/dipy_cache')
    listing=sp.run(['/usr/bin/ls','/etc/hosts'],capture_output=True)
    if listing.returncode==255:
        alt=here/'compat/ls'
        check=sp.run([alt,'/etc/hosts'],capture_output=True,check=True)
        if check.stdout.strip()!=b'/etc/hosts':fail('Invalid directory listing')
        emit('PATH',str(alt.parent)+':'+os.environ['PATH'])
    os.environ.pop('PYTHONPATH',None)
    if 'anat' in want:
        for k,pat in [('T1_RAW','*_acq-wholebrain_T1w.nii.gz'),('T2_RAW','*_T2w.nii.gz'),('FLAIR_RAW','*_FLAIR.nii.gz')]:
            os.environ.pop(k,None)
            if k!='T1_RAW' and not any((data/'anat').glob(pat)):continue
            f=one(data/'anat',pat);required(str(f)[:-7]+'.json');im=nb.load(f)
            if im.ndim!=3 or not np.isfinite(im.affine).all():fail('Bad anatomy '+str(f))
            emit(k,f)
        required(env['MNI2'])
        if a.t1_fnirt_mm=='1':
            from ukb_resources import verify as verify_t1
            verify_t1(tools/'ukb_oxford_1_9_2',group='t1')
            for ext in ['','_brain','_brain_mask']:
                required(fsl/'data/standard'/('MNI152_T1_1mm'+ext+'.nii.gz'))
    if 'mra' in want:
        from mra import preflight as preflight_mra
        preflight_mra(tools)
        required(mra_image)
        im=nb.load(mra_image)
        if im.ndim!=3 or not np.isfinite(im.affine).all() or min(im.shape)<2:
            fail('Expected a 3D TOF source image: '+str(mra_image))
        required(fsl/'data/standard/MNI152_T1_1mm.nii.gz')
        print('3D TOF MRA:',Path(mra_image).name,im.shape)
    protocol=tools/'head_protocols'/(sub+'_'+ses+'_aslmodel.json')
    if 'asl' in want:
        import asl
        from fnit.head_asl import bind, signals
        acq=asl.discover(data,extras)
        if not acq:fail('No usable perfusion input')
        audit=asl.audit_input(data,extras,acq)
        if acq['mode']=='pairs':
            n=nb.load(acq['image'])
            rows,_,_=asl.pairing(acq['context'],asl.js(asl.side(acq['image'])),n.shape[3])
            print('ASL',len(rows),'differences; PLD (s)',sorted(set(r[0] for r in rows)))
        else:print('ASL scanner subtraction and M0 only')
        if protocol.exists() and asl.js(protocol).get('SourceSHA256')!=asl.sha(acq['image']):fail('ASL protocol mismatch')
    qsm_file=None
    if 'gre' in want and any((extras/'scanner').glob('*_QSM.nii.gz')):
        from fnit.head_qsm import units
        qsm_files=list((extras/'scanner').glob('*_QSM.nii.gz'))
        if len(qsm_files)!=1:fail('Expected one QSM reconstruction')
        qsm_file=qsm_files[0]
        if not qsm_file.name.startswith(sub+'_'+ses+'_'):fail('QSM subject or visit mismatch')
        qsm_values,qsm_meta=units.load_ppb(qsm_file)
        del qsm_values
        print('QSM',qsm_meta['SourceUnits'],'to ppb. Factor',qsm_meta['ScaleToPPB'])
    if 'gre_reg' in want and qsm_file:
        from qsm_templates import verify
        verify(tools/'idp/qsm')
        if not shutil.which('make_bianca_mask'):fail('Missing FSL make_bianca_mask')
    if 'gre' in want:
        _,ref,rr=discover(data);print('MEGRE:',ref.shape,[round(z['TE_s']*1000,4) for z in rr],'ms')
        if qsm_file:
            image=nb.load(qsm_file)
            if image.shape!=ref.shape or not np.allclose(image.affine,ref.affine,rtol=0,atol=.001):
                fail('QSM geometry mismatch')
    if 'dwi' in want:
        emit('DWI',one(data/'dwi',f'*_acq-{label}_dwi.nii.gz'));emit('REV',one(data/'fmap',f'*_acq-{label}_dir-*_epi.nii.gz'))
        im,rev,b,v,shell,*_=load_inputs()
        print(label+':',im.shape,'reverse b0',rev.shape,'shells',dict(zip(*np.unique(shell,return_counts=True))))
        required(fsl/'etc/flirtsch'/('b02b0_1.cnf' if any(n%2 for n in im.shape[:3]) else 'b02b0.cnf'))
    if 'tbss' in want:
        from ukb_resources import verify as verify_tbss
        verify_tbss(tools/'ukb_oxford_1_9_2',group='tbss')
    if 'bold' in want:
        bold=one(data/'func','*_task-rest_bold.nii.gz');emit('BOLD',bold);emit('SBREF',one(data/'func','*_task-rest_sbref.nii.gz') if any(data.glob('func/*_task-rest_sbref.nii.gz')) else '')
        emit('BOLD_JSON',str(bold)[:-7]+'.json')
        j=js(os.environ['BOLD_JSON']);n=nb.load(bold)
        if not j['TaskName'].lower().startswith('rest') or n.ndim!=4 or not np.isclose(n.header.get_zooms()[3],j['RepetitionTime']):fail('Unexpected task or TR')
        print('BOLD:',n.shape,'TR',j['RepetitionTime'],'SDC',a.sdc,'ICA-AROMA')
        if a.sdc=='gre':
            hz=one(data/'fmap','*_acq-bold_fieldmap.nii.gz')
            j=js(str(hz)[:-7]+'.json')
            if j.get('Units')!='Hz' or not any(x.endswith('/'+bold.name) for x in j.get('IntendedFor',[])):fail('Verify GRE fieldmap units and IntendedFor')
            emit('BOLD_FIELDMAP_HZ',hz);emit('BOLD_FIELDMAP_MAG',one(data/'fmap','*_acq-bold_magnitude.nii.gz'))
        for f in ['ICA_AROMA.py','ICA_AROMA_functions.py','mask_edge.nii.gz','mask_csf.nii.gz','mask_out.nii.gz']:required(env['AROMA_DIR']/f)
    if 'surface' in want:
        tr=env['HCPPIPEDIR']
        sp.run(['sha256sum','--quiet','-c','surface-full.sha256'],cwd=tr,check=True)
        print('HCP template manifest:',len((tr/'surface-full.sha256').read_text().splitlines()),'verified')
    if 'autoptx' in want:
        auto=tools/'ukb_diff/bb_autoPtx';protocols=(auto/'structureList').read_text().splitlines()
        if len(protocols)!=27:fail('Check AutoPtx structureList')
        for row in protocols:
            for z in ('seed','target','exclude'):
                f=auto/'protocols'/row.split()[0]/(z+'.nii.gz');required(f)
                if nb.load(f).shape!=(182,218,182):fail('Check protocol '+str(f))
    if 'bianca' in want:
        if not os.environ.get('FLAIR_RAW'):fail('Missing FLAIR')
        for suf,dig in [('', '0888831fb6a4cae5a1bb1081d5b6d30f092cd669baf2bfb78c4bae905965e333'),('_labels','3cf39eb31b87135297e5773f6f8cf308f0a08b62de068600b7a89862ebd3b6a1')]:
            if sha(str(env['BIANCA_MODEL'])+suf)!=dig:fail('Incorrect BIANCA model or labels')
    if 'surface' in want and a.surface_reg=='MSMSulc':
        from msm_hocr import resolve as check_hocr
        path,_=check_hocr(tools,fsl)
        print('Verified HCP strain support',path)
    if 'noddi' in want:
        sp.run([env['AMICO_PYTHON'],'-B','-c','import amico; print("AMICO",amico.__version__,amico.models.NODDI().maps_name)'],env=dict(os.environ,PYTHONPATH=str(tools/'amico_py311')),check=True)
    if 'bold' in want or 'surface' in want:
        import fnit.head_regress as regression
    if 'bold' in want:
        sp.run([env['AROMA_PYTHON'],env['AROMA_DIR']/'ICA_AROMA.py','-h'],env=dict(os.environ,PYTHONPATH=str(tools/'aroma_py39')),stdout=sp.DEVNULL,check=True)
    programs={'asl':'bet flirt mcflirt oxford_asl basil fabber','asl_reg':'flirt convert_xfm applywarp fslmaths','anat':'bet robustfov fast first run_first_all pairreg fslstats flirt fnirt convertwarp invwarp applywarp','bianca':'bianca make_bianca_mask bianca_perivent_deep distancemap fslstats','freesurfer':'recon-all mri_info tcsh',
        'dwi':'topup applytopup epi_reg convert_xfm flirt dtifit eddy_'+a.engine,'bedpost':'bedpostx_gpu xfibres_gpu' if a.engine=='cuda' else 'bedpostx xfibres',
        'autoptx':'probtrackx2_gpu' if a.engine=='cuda' else 'probtrackx2','tbss':'tbss_skeleton fnirt invwarp',
        'surface':'wb_command mris_convert mri_surf2surf','bold':'epi_reg fsl_regfilt melodic mcflirt fugue bc'}
    programs['mra']='flirt convert_xfm applywarp'
    for step in plan:
        for command in programs.get(step,'').split():
            if not shutil.which(command):fail('Not installed: '+command)
    print('Preflight:',','.join(plan),'output',out,flush=True)
    if not a.execute:return
    if a.steps not in stages:fail('Use pipeline.py for multi-stage execution')
    if single and a.steps=='noddi':return
    stage=a.steps
    plan=[stage]
    os.umask(0o077)
    out.mkdir(parents=True,exist_ok=True);meta=out/'logs';meta.mkdir(exist_ok=True)
    for dependency in deps.get(stage,[]):
        required(meta/(dependency+'.done.json'))
    lock=meta/('active-'+stage)
    try:lock.mkdir()
    except FileExistsError:fail('Check existing process before starting another run: '+str(lock))
    owner=lock/'owner.json'
    def release():
        owner.unlink(missing_ok=True)
        lock.rmdir()
    atexit.register(release)
    owner.write_text(json.dumps(dict(host=os.uname().nodename,pid=os.getpid(),time=dt())))
    descr=root/'dataset_description.json'
    if not descr.exists():
        desc={'Name':'HEAD MRI processing','DatasetType':'derivative','BIDSVersion':'1.11.1','GeneratedBy':[{'Name':'headpipe','Version':'3.5'}]}
        try:
            with descr.open('x') as f:json.dump(desc,f,indent=2)
        except FileExistsError:pass
    sig={'t1_fnirt_mm':a.t1_fnirt_mm,'gradient_frame':a.gradient_frame,'bids':str(bids),'session':str(data),'anat_mm':a.anat_mm,'sdc':a.sdc,'surface_reg':a.surface_reg,
         'FSL':str(fsl),'FreeSurfer':str(fs),'tools':str(tools),'code':{f.name:sha(f) for f in here.iterdir() if f.suffix in ('.py','.sh')},
         'supplemental':str(extras),'inputs':{str(f.relative_to(data)):[f.stat().st_size,f.stat().st_mtime_ns] for f in data.rglob('*') if f.is_file()}}
    if 'asl' in want:
        sig['asl_protocol']=sha(protocol) if protocol.is_file() else None
        sig['asl_dicom']=sha(extras/'asl_dicom.json') if audit is not None else None
        sig['asl_readers']=[sha(bind.__file__),sha(signals.__file__)]
    if qsm_file:
        sig['qsm']={'image':qsm_meta['SourceSHA256'],'sidecar':qsm_meta['SourceSidecarSHA256'],
                    'unit_reader':sha(units.__file__)}
    if stage in ('bold','surface'):
        sig['head_regress_sha256']=sha(regression.__file__)
    spec=meta/(stage+'.binding.json')
    if spec.exists() and js(spec)!=sig:fail('Inputs, code or setup changed. Select a separate --out.')
    if not spec.exists():spec.write_text(json.dumps(sig,indent=2)+'\n')
    checks={'asl':'asl/qc.json','asl_reg':'asl_reg/qc.json','fs_extra':'fs_extra/complete.json','anat':'anat/qc.json','bianca':'bianca/wmh_volume.tsv','freesurfer':f'subjects/{sub}_{ses}/scripts/recon-all.done',
            'dwi':'dwi/dti_FA.nii.gz','noddi':'noddi/OD.nii.gz','tbss':'tbss/FA_skeletonised.nii.gz',
            'bedpost':'bedpost/input.bedpostX/merged_th3samples.nii.gz','autoptx':'autoptx/tracts.tsv',
            'gre_reg':'gre_reg/QC.txt','gre':'gre/provenance.json','bold':'func/qc.json','surface':'surface/qc.json'}
    checks['mra']='mra/qc.json'
    for step in plan:
        receipt=meta/(step+'.done.json')
        if receipt.exists():
            from finish_mni import resolve
            if step=='mra':
                from finish_mni import validate_mra_native
                validate_mra_native(out, js(receipt))
            required(resolve(out,checks[step])); print('Already finished:',step);continue
        options=dict(os.environ)
        if step in ('asl','asl_reg'):
            options['PYTHONPATH']=str(Path(bind.__file__).resolve().parents[2])
        if step in ['anat','bianca','freesurfer']:
            cmd=['bash',here/'anatomy.sh',step]
        elif step in ['dwi','noddi','bedpost','tbss','autoptx']:
            if (out/step).exists():fail('Directory without completion receipt. Inspect or choose a new --out: '+str(out/step))
            cmd=['bash',here/'diffusion.sh',step]
        elif step=='asl':
            cmd=[sys.executable,here/'asl.py','--session',data,'--supplemental',extras,'--out',out/'asl','--protocol',protocol]
        elif step=='asl_reg':cmd=['bash',here/'asl_register.sh']
        elif step=='mra':
            cmd=[sys.executable,here/'mra.py','--session',data,'--out',out/'mra',
                 '--tools',tools,'--threads',str(min(8,a.threads))]
        elif step=='gre':
            if qsm_file:
                options['PYTHONPATH']=str(Path(units.__file__).resolve().parents[2])
            cmd=[sys.executable,here/'susceptibility.py','--session',data,'--out',out/'gre']
            if extras.is_dir():cmd+=['--supplemental',extras]
        elif step=='gre_reg':cmd=['bash',here/'gre_register.sh']
        elif step=='bold':
            options['PYTHONPATH']=os.pathsep.join((str(Path(regression.__file__).resolve().parents[2]),str(tools/'aroma_py39')))
            cmd=['bash',here/'bold.sh']
        elif step=='fs_extra':cmd=['bash',here/'fs_extra.sh']
        elif step=='surface':cmd=['bash',here/'surface.sh']
        start=dt(); print(start,'start',step,flush=True)
        with (meta/(step+'.log')).open('a') as f:
            print(start,*cmd,file=f,flush=True)
            sp.run(cmd,env=options,cwd=out,check=True,stdout=f,stderr=sp.STDOUT)
            if step=='gre':
                args=['--session',data,'--supplemental',extras,'--gre',out/'gre']
                sp.run([sys.executable,here/'gre_scanner.py',*args],env=options,cwd=out,stdout=f,stderr=sp.STDOUT,check=True)
                if len(rr)==8 and all(i['phase'] for i in rr) and list((extras/'scanner').glob('*_DeltaP.nii.gz')) and list((extras/'scanner').glob('*_QSM.nii.gz')):
                    qc=out/'gre/phase_consistency.json'
                    sp.run([sys.executable,here/'phase_qc.py',*args,'--out',qc],env=options,cwd=out,stdout=f,stderr=sp.STDOUT,check=True)
        if step=='fs_extra':(out/checks[step]).write_text(json.dumps(dict(completed=dt())))
        required(out/checks[step])
        record={'step':step,'start':start,'end':dt(),'checked':checks[step]}
        if step=='mra':
            from finish_mni import validate_mra_native
            record['files']=validate_mra_native(out)
        temp=receipt.with_suffix('.writing')
        temp.write_text(json.dumps(record,indent=2)+'\n')
        temp.replace(receipt)
        print(dt(),'done',step,flush=True)

if __name__=='__main__':main()
