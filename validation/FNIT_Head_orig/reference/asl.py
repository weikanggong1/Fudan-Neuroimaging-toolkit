"""Native-space 3D HEAD ASL. Separate measured signal from calibrated perfusion."""
from pathlib import Path
import argparse,csv,json,os,subprocess as sp,shutil,tempfile,hashlib
import numpy as np
import nibabel as nb
from nibabel.processing import resample_from_to

def require(value,message):
    if not value:raise ValueError(str(message))
def save_json(p,x):p.write_text(json.dumps(x,indent=2,ensure_ascii=False,allow_nan=False)+'\n')
def js(p):return json.loads(Path(p).read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def side(p):return p.with_name(p.name[:-7]+'.json')
def match(folder,suffix):
    hits=sorted(folder.glob('*_'+suffix+'.nii.gz'))
    require(len(hits)<=1,'Ambiguous '+str(folder)+' '+suffix)
    return hits[0] if hits else None
def same(a,b):return a.shape[:3]==b.shape[:3] and np.allclose(a.affine,b.affine,rtol=0,atol=.002)
def read(p):
    n=nb.load(str(p))
    require(n.ndim in (3,4) and n.get_data_dtype().fields is None and abs(np.linalg.det(n.affine[:3,:3]))>1e-6,'Non-scalar or invalid image '+str(p))
    a=n.get_fdata(dtype=np.float32,caching='unchanged')
    require(np.isfinite(a).all() and np.any(a),'Missing or empty '+str(p))
    return n,a
def put(p,a,ref,dtype=np.float32):
    a=np.asarray(a,dtype=dtype)
    require(a.shape[:3]==ref.shape[:3] and np.isfinite(a).all(),p)
    im=nb.Nifti1Image(a,ref.affine)
    im.set_qform(ref.affine,1);im.set_sform(ref.affine,1)
    im.header.set_xyzt_units('mm')
    nb.save(im,str(p))
def discover(data,extra):
    for folder in (data/'perf',extra/'perf_pending'):
        series=match(folder,'asl')
        if series:
            context=series.with_name(series.name[:-11]+'_aslcontext.tsv')
            meta=js(side(series))
            typ=meta.get('M0Type')
            # A pending series can have a usable registration reference
            # without yet having enough metadata to calibrate perfusion.
            m0=match(folder,'m0scan') if typ in (None,'Separate') else None
            require(context.is_file(),context)
            return dict(mode='pairs',image=series,context=context,m0=m0)
    scanner=extra/'scanner'
    sub=match(scanner,'ASLsubtraction')
    m0=match(scanner,'ASLM0')
    if sub and m0:return dict(mode='scanner',image=sub,m0=m0,vendor=match(scanner,'ASLcbf'))
    return None
def expand_time(v,n):
    if isinstance(v,list):
        require(len(v)==n,'PLD and ASL volume counts differ')
        return v
    return [v]*n

def audit_input(data,extra,src):
    """Accept only timing evidence tied to this visit's actual ASL images."""
    from fnit.head_asl.bind import verify_audit
    audit=verify_audit(extra,data)
    if audit is None:return None
    expected='paired' if src['mode']=='pairs' else 'scanner'
    require(audit['mode']==expected,'DICOM and NIfTI ASL modes differ')
    # verify_audit has checked hashes, volume roles and timings on the bound sidecars.
    expected_files={p.name for key,p in src.items() if key!='mode' and p is not None}
    require(expected_files<=set(audit['images_sha256']),'ASL inputs outside DICOM audit')
    return audit

def pairing(context,meta,n):
    with context.open(encoding='utf-8-sig') as f:labels=[x['volume_type'] for x in csv.DictReader(f,delimiter='\t')]
    require(len(labels)==n and set(labels)<={'control','label','m0scan','deltam'},'Expected control/label, deltam, or m0scan volumes')
    plds=expand_time(meta.get('PostLabelingDelay'),n)
    groups={}
    m0=[]
    for i,lab in enumerate(labels):
        if lab=='m0scan':
            if isinstance(meta.get('PostLabelingDelay'),list):
                require(plds[i]==0,'M0 must have zero PLD in a per-volume delay list')
            m0.append(i);continue
        require(isinstance(plds[i],(int,float)) and not isinstance(plds[i],bool),'Missing or invalid PLD')
        pld=float(plds[i])
        require(np.isfinite(pld) and 0<=pld<12,'Invalid PLD in seconds')
        groups.setdefault(pld,{'control':[],'label':[],'deltam':[]})[lab].append(i)
    require(groups,'No perfusion measurements')
    diff='deltam' in labels
    rows=[]
    for delay,g in sorted(groups.items()):
        c,l,s=g['control'],g['label'],g['deltam']
        if diff:
            require(s and not c and not l,'Mixed perfusion types')
            rows.extend((delay,None,None,j) for j in s)
        else:
            require(c and len(c)==len(l) and not s,'Unmatched control and label within a PLD')
            rows.extend((delay,a,b,None) for a,b in zip(c,l))
    if not diff and 'TotalAcquiredPairs' in meta:require(len(rows)==int(meta['TotalAcquiredPairs']),'ASL pair count')
    return rows,m0,diff

def run(cmd,cwd):
    print(' '.join(map(str,cmd)),flush=True)
    sp.run(list(map(str,cmd)),cwd=cwd,check=True)
def basename(k):return k+'.nii.gz'
def mask_reference(folder,ref):
    run(['bet','reference','ref_brain','-m','-R','-f','.50'],folder)
    im,mask=read(folder/'ref_brain_mask.nii.gz')
    require(same(im,ref),'ASL mask grid')
    mask=mask>.5
    volume=float(mask.sum()*abs(np.linalg.det(ref.affine[:3,:3]))/1000)
    require(200<volume<2800,'Implausible ASL mask volume '+str(volume))
    put(folder/'mask.nii.gz',mask,ref,np.uint8)
    return mask,volume
def scanner(src,work,q,protocol):
    """For a secondary export, preserve the scalar grid and resample its matching M0."""
    ref,arr=read(src['image']);m,m0=read(src['m0'])
    require(arr.ndim==m0.ndim==3,'Expected single subtraction image and M0')
    require('SUB' in js(side(src['image'])).get('ImageType',[]) and 'M0' in js(side(src['m0'])).get('ImageType',[]),'Unverified derived series')
    def edges(n):
        c=np.indices((2,2,2)).reshape(3,-1).T*np.array(n.shape) - .5
        return nb.affines.apply_affine(n.affine,c)
    err=float(np.linalg.norm(edges(ref)-edges(m),axis=1).max())
    require(err<.5,'ASL M0 and subtraction have different fields of view')
    mapped=resample_from_to(nb.Nifti1Image(m0,m.affine),(ref.shape,ref.affine),order=1,mode='nearest')
    put(work/'reference.nii.gz',mapped.get_fdata(),ref)
    put(work/'deltam.nii.gz',arr,ref)
    mask,volume=mask_reference(work,ref)
    recorded=js(side(src['image'])).get('PostLabelingDelay')
    pld=protocol.get('PostLabelingDelay',recorded)
    require(recorded is None or recorded==pld,'Protocol conflicts with recorded scanner PLD')
    if pld is not None:require(type(pld) in (float,int) and 0<=pld<12,'Single scanner PLD')
    q.update(reference_type='M0',reference_source=src['m0'].name,mask_ml=volume,
        pld_s=[pld],repeats=[None],fov_corner_error_mm=err,
        mean_deltam=[float(arr[mask].mean())],signal='scanner subtraction in original units',
        missing=['raw control/label pairs','verified CBF units, scaling and variance','multi-delay ATT'])
    if src.get('vendor'):
        im,v=read(src['vendor'])
        vendor=js(side(src['vendor']))
        require(v.ndim==3 and same(im,ref) and 'CBF' in vendor.get('ImageType',[]),'Nonmatching scanner CBF')
        if pld is not None and vendor.get('PostLabelingDelay') is not None:
            require(vendor['PostLabelingDelay']==pld,'Inconsistent vendor CBF PLD')
        put(work/'vendor_cbf.nii.gz',v,ref)
        q['vendor_CBF']={'units':'unconfirmed scanner units','quantitative':False,'used_for_IDP':False}
def raw(src,work,q,protocol):
    meta=js(side(src['image']))
    ref,x=read(src['image'])
    require(x.ndim==4 and meta.get('MRAcquisitionType')=='3D','Only 3D ASL supported')
    rows,idx0,is_diff=pairing(src['context'],meta,x.shape[3])
    plds=sorted(set(r[0] for r in rows));rpts=[sum(t==pl for t,*_ in rows) for pl in plds]
    q.update(pld_s=plds,repeats=rpts,n_volumes=x.shape[3],n_pairs=None if is_diff else len(rows),
             signal='deltam in input units' if is_diff else 'control minus label in input units')
    with (work/'pairs.tsv').open('w',newline='') as f:
        w=csv.writer(f,delimiter='\t',lineterminator='\n')
        w.writerow(['PLD_s','control_volume','label_volume','deltam_volume'])
        for delay,*indices in rows:w.writerow([delay]+['n/a' if j is None else j+1 for j in indices])
    m0=None
    if idx0:
        require(meta.get('M0Type') in (None,'Included') and not src.get('m0'),'Conflicting M0')
        m0=x[...,idx0].mean(-1)
    elif src.get('m0'):
        m,ma=read(src['m0']);require(same(m,ref),'M0 grid does not match ASL')
        m0=ma if ma.ndim==3 else ma.mean(-1)
    if is_diff:
        require(m0 is not None,'No registration reference for supplied subtraction series')
        delta=x[...,[r[3] for r in rows]]
        q.update(motion_correction='not repeated on supplied difference volumes')
    else:
        ids=[i for i in range(x.shape[3]) if i not in idx0]
        controls=[r[1] for r in rows];labels=[r[2] for r in rows]
        index={v:k for k,v in enumerate(ids)}
        c=x[...,controls]
        med=np.median(c,axis=3);inside=med>np.percentile(med,65)
        target=controls[int(np.argmin(np.mean((c[inside].astype(float)-med[inside,None])**2,axis=0)))]
        put(work/'series.nii.gz',x[...,ids],ref)
        run(['mcflirt','-in','series','-out','motion','-refvol',index[target],'-dof','6','-cost','normcorr','-mats','-plots','-spline_final'],work)
        mi,y=read(work/'motion.nii.gz')
        par=np.loadtxt(work/'motion.par',ndmin=2)
        require(same(mi,ref) and y.shape[-1]==len(ids) and par.shape==(len(ids),6) and np.isfinite(par).all(),'ASL motion output')
        fd=np.abs(np.diff(par,axis=0)*[50,50,50,1,1,1]).sum(1)
        q.update(motion_correction='MCFLIRT 6 DOF, chronological non-M0 series',anchor_volume=target+1,
                 fd_mean_mm=float(fd.mean()),fd_max_mm=float(fd.max()),fd_transitions_above_0p5=int(sum(fd>.5)))
        ctrl=y[...,[index[i] for i in controls]];lab=y[...,[index[i] for i in labels]]
        put(work/'control.nii.gz',ctrl.mean(-1),ref)
        put(work/'label.nii.gz',lab.mean(-1),ref)
        delta=ctrl-lab
        if m0 is not None:
            put(work/'m0_original.nii.gz',m0,ref)
            run(['flirt','-in','m0_original','-ref','control','-out','m0_aligned','-omat','m0_to_asl.mat','-dof','6','-cost','normmi','-nosearch','-interp','trilinear'],work)
            tf=np.loadtxt(work/'m0_to_asl.mat')
            ctr=np.r_[(np.array(ref.shape[:3])-1)*np.array(ref.header.get_zooms()[:3])/2,1]
            q['m0_shift_mm']=float(np.linalg.norm(tf@ctr-ctr))
            require(q['m0_shift_mm']<15 and .99<np.linalg.det(tf[:3,:3])<1.01,'M0 alignment check')
            m0=read(work/'m0_aligned.nii.gz')[1]
    if m0 is not None:
        put(work/'reference.nii.gz',m0,ref)
        q.update(reference_type='M0',reference_source=src['m0'].name if src.get('m0') else 'included in ASL')
    else:
        shutil.copyfile(work/'control.nii.gz',work/'reference.nii.gz')
        q.update(reference_type='control',reference_source='mean of registered control frames')
    mask,volume=mask_reference(work,ref)
    put(work/'differences.nii.gz',delta,ref)
    avg=np.stack([delta[...,[i for i,r in enumerate(rows) if r[0]==pl]].mean(-1) for pl in plds],-1)
    put(work/'deltam.nii.gz',avg if len(plds)>1 else avg[...,0],ref)
    q.update(mask_ml=volume,mean_deltam=avg[mask].mean(0,dtype=np.float64).tolist(),
             median_deltam=np.median(avg[mask],axis=0).tolist(),individual_deltam=delta[mask].mean(0,dtype=np.float64).tolist())
    if min(rpts)>=2:
        sd=np.stack([np.std(delta[...,[i for i,r in enumerate(rows) if r[0]==pl]],-1,ddof=1) for pl in plds],-1)
        put(work/'deltam_sd.nii.gz',sd if len(plds)>1 else sd[...,0],ref)
    model=parameters(meta,protocol,src,q,m0,idx0)
    if not q['missing']:quantify(work,ref,q,model)

def parameters(meta,protocol,src,q,m0,idx0=()):
    cfg=dict(meta)
    for k,v in protocol.items():
        require(k not in cfg or cfg[k]==v,'Protocol conflicts with BIDS '+k)
        cfg[k]=v
    missing=[]
    if src.get('m0') or idx0:
        expected='Separate' if src.get('m0') else 'Included'
        if cfg.get('M0Type') is not None:require(cfg['M0Type']==expected,'Conflicting M0Type')
        m=js(side(src['m0'])) if src.get('m0') and side(src['m0']).is_file() else (meta if idx0 else {})
        # The calibration volume can have a different TR from the ASL pairs.
        tr=m.get('RepetitionTimePreparation')
        if tr is None and not idx0:tr=m.get('RepetitionTime')
        for key,t in [('M0RepetitionTime',tr),('M0EchoTime',m.get('EchoTime'))]:
            if isinstance(t,list):
                if idx0:
                    require(len(t)==q['n_volumes'],'Incorrect volume count for '+key)
                    t=[t[i] for i in idx0]
                if not t or any(x!=t[0] for x in t):
                    missing.append('constant '+key)
                    continue
                t=t[0]
            if t is not None:
                require(type(t) in (int,float) and np.isfinite(t) and t>0,'Invalid '+key)
                if cfg.get(key) is not None:require(np.isclose(cfg[key],t),'Conflicting '+key)
                cfg[key]=t
    # A uniform per-volume duration is equivalent to a scalar for BASIL.
    durations=cfg.get('LabelingDuration')
    if isinstance(durations,list):
        require(len(durations)==q['n_volumes'],'LabelingDuration and ASL volume counts differ')
        require(all(durations[i]==0 for i in idx0),'M0 has a nonzero labeling duration')
        active=[d for i,d in enumerate(durations) if i not in idx0]
        cfg['LabelingDuration']=active[0] if active and all(d==active[0] for d in active) else None
        if cfg['LabelingDuration'] is None:missing.append('constant labeling duration required')
    req={'ArterialSpinLabelingType','BackgroundSuppression','LabelingDuration','EffectiveLabelingEfficiency','M0RelativeGain','M0RepetitionTime','TissueT1','BloodT1','M0Type'}
    missing.extend(k for k in sorted(req) if cfg.get(k) is None)
    if m0 is None:missing.append('M0')
    if cfg.get('M0Type') not in (None,'Separate','Included'):missing.append('measured M0 required')
    if 'ArterialSpinLabelingType' in cfg and cfg['ArterialSpinLabelingType'] not in ('CASL','PCASL'):missing.append('supported 3D CASL or PCASL protocol')
    if 'BackgroundSuppression' in cfg and not isinstance(cfg['BackgroundSuppression'],bool):missing.append('boolean background suppression')
    for k in req-{'ArterialSpinLabelingType','BackgroundSuppression','M0Type'}:
        if k in cfg and cfg[k] is not None:
            require(isinstance(cfg[k],(float,int)) and not isinstance(cfg[k],bool) and 0<float(cfg[k])<1000,'Invalid '+k)
    if cfg.get('EffectiveLabelingEfficiency'):require(cfg['EffectiveLabelingEfficiency']<=1,'Efficiency must be a fraction')
    if cfg.get('M0EchoTime') is not None:
        require(type(cfg['M0EchoTime']) in (int,float) and 0<cfg['M0EchoTime']<1,'M0EchoTime in seconds')
    q.update(missing=missing,model={k:cfg.get(k) for k in sorted(req|{'M0EchoTime'})})
    return cfg

def quantify(work,ref,q,cfg):
    # The differences are already motion-corrected and grouped by inflow time.
    # The calibration image is already registered to that same ASL grid.
    bolus=cfg['LabelingDuration']
    times=','.join(format(d+bolus,'.8g') for d in q['pld_s'])
    args=['oxford_asl','-i','differences.nii.gz','-o','basil','-m','mask.nii.gz','-c','reference.nii.gz',
        '--iaf=diff','--ibf=tis','--rpts='+','.join(map(str,q['repeats'])),'--tis='+times,
        '--casl','--fixbolus','--bolus='+str(bolus),'--spatial','--cmethod=voxel',
        '--alpha='+str(cfg['EffectiveLabelingEfficiency']),'--tr='+str(cfg['M0RepetitionTime']),
        '--cgain='+str(cfg['M0RelativeGain']),'--t1='+str(cfg['TissueT1']),
        '--t1t='+str(cfg['TissueT1']),'--t1b='+str(cfg['BloodT1'])]
    if cfg.get('M0EchoTime') is not None:
        args.append('--te='+format(cfg['M0EchoTime']*1000,'.10g'))
    if len(q['pld_s'])==1:
        if not cfg.get('FixedArrivalTime'):
            q['missing'].append('single-delay fixed arrival time')
            return
        require(0<float(cfg['FixedArrivalTime'])<10,'FixedArrivalTime')
        args+=['--fixbat','--bat='+str(float(cfg['FixedArrivalTime']))]
    q['command']=args
    run(args,work)
    native=work/'basil/native_space'
    if (native/'voxelwise').is_dir():native=native/'voxelwise'
    names={'cbf':['perfusion_calib'],'cbf_var':['perfusion_var_calib','perfusion_calib_var']}
    if len(q['pld_s'])>1:names.update(att=['arrival'],att_var=['arrival_var'])
    mask=read(work/'mask.nii.gz')[1]>.5
    for name,alts in names.items():
        src=next((native/basename(k) for k in alts if (native/basename(k)).is_file()),None)
        require(src,'Missing BASIL output '+name)
        im,a=read(src)
        require(same(im,ref) and a.ndim==3 and np.count_nonzero((a>0)&mask)>10,'Unexpected BASIL output '+name)
        put(work/basename(name),a,ref)
    q.update(quantitative=True,units={'cbf':'mL/100g/min','att':'s'},estimated_ATT='att' in names)

def process(data,extra,folder,protocol=None):
    src=discover(data,extra)
    require(src,'No usable ASL acquisition')
    require(not folder.exists() and not folder.is_symlink(),'Existing ASL output')
    cfg=js(protocol) if protocol and protocol.is_file() else {}
    if cfg:require(cfg.get('SourceSHA256')==sha(src['image']),'ASL configuration must match source SHA256')
    q=dict(mode=src['mode'],quantitative=False,estimated_ATT=False,missing=[],
        inputs={k:dict(file=p.name,sha256=sha(p)) for k,p in src.items() if k!='mode' and p},
        configuration_sha256=sha(protocol) if cfg else None)
    audit=audit_input(data,extra,src)
    if audit is not None:
        q.update(dicom_audit=audit,dicom_audit_sha256=sha(extra/'asl_dicom.json'))
    with tempfile.TemporaryDirectory(dir=folder.parent,prefix='.asl-') as tmp:
        work=Path(tmp)/'results';work.mkdir()
        (raw if src['mode']=='pairs' else scanner)(src,work,q,cfg)
        save_json(work/'qc.json',q)
        print(json.dumps(q,ensure_ascii=False,allow_nan=False),flush=True)
        work.rename(folder)
    return q
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--session',type=Path,required=True)
    p.add_argument('--supplemental',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--protocol',type=Path)
    a=p.parse_args()
    os.umask(0o077)
    os.environ['FSLOUTPUTTYPE']='NIFTI_GZ'
    process(a.session,a.supplemental,a.out,a.protocol)
