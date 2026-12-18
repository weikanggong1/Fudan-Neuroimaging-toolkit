"""CUDA summaries of T1-space FNIT ASL maps using the fixed Oxford BIP 1.9.2 ROIs."""
import measurement_schema as ms
from fnit.head_asl.signals import signal_rows, write_signals
import argparse
import csv
import hashlib
import io
import json
import math
from pathlib import Path
import time

import nibabel as nb
import numpy as np
import torch
from fnit.applywarp import TorchApplyWarp

DEVICE='cuda:0'
BIP_COMMIT='1994e1c3bef167b1056a630a0ed188f874eab857'
ATLAS='MNI_seg_max_prob_masked_RandL'
VASCULAR='VascularTerritories_ero'
LEFT='HO_L_Cerebral_WM_thr80'
RIGHT='HO_R_Cerebral_WM_thr80'
HO='HarvardOxford-sub-prob-2mm.nii.gz'
ORIGIN=np.array([[-2,0,0,90],[0,2,0,-126],[0,0,2,-72],[0,0,0,1]],float)
# Sizes and SHA-256 of the original release. No redistributed templates.
CHECKS={
 'asl_format.txt':(2014,'a4492907e2292356cfbe0c446374c835da7ca40ccd4055903df16e09cd872f78'),
 ATLAS+'.txt':(297,'4ca01c9abc3839cf000a127f8ae5e254669b32e6e55ec536892c2cc62b18ec2e'),
 ATLAS+'.nii.gz':(44264,'a5736bf9ded3528f612825d56e6b3782cb1a038f0c460eb9a4588e7937b3a62e'),
 LEFT+'.txt':(33,'8dfc3e5eae87ebd06cb363c4ffa7da1c50f2e8d5f9c3ad6e782c42b9e38a29e0'),
 LEFT+'.nii.gz':(9641,'7e2ae9ea1ef3eade4f785a586b0e264dc2974e9bc6d4bd17838b3f477429184c'),
 RIGHT+'.txt':(34,'acbeefef069316bea9cdd855099491dce0e2dc5567c5e6a4fc724b7281d304de'),
 RIGHT+'.nii.gz':(9538,'72d4b53129d286f5cb96a6625a6d1ba05517752f9d941b2ae811e5db57e175af'),
 VASCULAR+'.txt':(17,'d402ef625fd1bd90d08ff20e36125144c046a692789cc9132845c7ea780c8373'),
 VASCULAR+'.nii.gz':(35063,'a4626feabdda2e7ef9f4ed204465e3d1dc5382c5965dc4705e37d9afc8542536')}
UNITS={'CBF':'mL/100 g/min','relative':'difference signal units/s','vendor':'scanner units','ATT':'s'}
SOURCES={'CBF':'CBF','relative':'relative_perfusion','vendor':'vendor_signal','ATT':'ATT'}
COLUMNS=('field_id','reference_name','value_name','units','region','region_source','status',
         'n_region','n_valid','n_usable','fraction_usable','mean','precision_weighted_mean',
         'effective_weight_count','value','formal_value')


def require(ok,message):
    if not ok:
        raise ValueError(message)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify(path):
    size,sha=CHECKS[path.name]
    require(path.stat().st_size==size and digest(path)==sha,'Unverified BIP resource '+path.name)


def atomic(path,text):
    tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(text,encoding='utf-8')
    tmp.replace(path)


def save_json(path,value):
    atomic(path,json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n')


def save_table(path,rows):
    stream=io.StringIO()
    writer=csv.DictWriter(stream,fieldnames=COLUMNS,delimiter='\t',lineterminator='\n')
    writer.writeheader()
    for row in rows:
        writer.writerow({k:('nan' if row.get(k) is None else row[k]) for k in COLUMNS})
    atomic(path,stream.getvalue())


def load_tensor(path,ref):
    im=nb.load(path)
    require(im.shape==ref.shape and np.allclose(im.affine,ref.affine,rtol=0,atol=.001),
            'T1 grid mismatch: '+str(path))
    return torch.as_tensor(np.ascontiguousarray(im.dataobj,dtype=np.float32),device=DEVICE)


def template(path):
    im=nb.load(path)
    require(im.shape[:3]==(91,109,91) and np.allclose(im.affine,ORIGIN,rtol=0,atol=.001),
            'Expected FSL MNI152 2 mm image: '+str(path))
    return im


def lookup(assets):
    path=assets/'asl/asl_format.txt'
    verify(path)
    lines=[line.split() for line in path.read_text().splitlines() if line.strip()]
    require(len(lines)==50,'Need exactly 50 BIP region rows')
    for i,(group,name,col) in enumerate(lines):
        j=i%25
        file='region_analysis'+('_arrival' if i>=25 else '')+('_gm' if j<15 else '_wm' if j<19 else '')
        require(group==file and name==lines[j][1] and col=='7','Unexpected BIP ASL output layout')
    for i in range(50):
        row=ms.row(7+i)
        require(row["group"]=="ASL" and row["fmrib_name"], "Missing ASL role")
    return [x[1] for x in lines[:25]]


def atlas_masks(anat,assets,ref,names,qc):
    """Pull one-hot native atlas labels independently. Never interpolate label numbers."""
    folder=assets/'asl/ukb_rois'
    sources={}
    groups={}
    for stem in (ATLAS,LEFT,RIGHT,VASCULAR):
        path,labels=folder/(stem+'.nii.gz'),folder/(stem+'.txt')
        if not path.is_file() or not labels.is_file():
            qc['absent_templates'].append(stem)
            continue
        verify(path)
        verify(labels)
        keys=[s.strip().replace(' ','_') for s in labels.read_text().splitlines() if s.strip()]
        im=template(path)
        x=torch.as_tensor(np.ascontiguousarray(im.dataobj,dtype=np.float32),device=DEVICE)
        require(im.ndim==3 and x.unique().tolist()==list(range(len(keys)+1)),stem+' label range')
        groups[stem]=(im,x)
        qc['templates'][stem]=dict(sha256=digest(path),labels=keys)
        for i,key in enumerate(keys,1):
            require(key not in sources,'Duplicate atlas label '+key)
            sources[key]=(stem,i)
    ho=assets/HO
    cerebral=None
    if ho.is_file():
        geometry=template(ho)
        require(geometry.ndim==4 and geometry.shape[-1]>=13,'HarvardOxford-sub probability image required')
        ho_sha=digest(ho)
        stamp=assets/'asl_HO.json'
        if stamp.is_file():
            m=json.loads(stamp.read_text())
            require(ho_sha==m['sha256'] and ho.stat().st_size==m['size'],'HarvardOxford integrity')
        channels=torch.as_tensor(np.ascontiguousarray(geometry.dataobj,dtype=np.float32),device=DEVICE)
        require(channels.isfinite().all() and channels.min()>=0 and 1<channels.max()<=100,
                'HarvardOxford expected probabilities scaled to 100')
        cerebral=channels[...,0]+channels[...,1]+channels[...,11]+channels[...,12]
        del channels
        qc['templates']['HarvardOxford']=dict(sha256=ho_sha,channels_zero_based=[0,1,11,12])
    else:
        qc['absent_templates'].append(HO)
    example=next((g[0] for g in groups.values()),None)
    if example is None and cerebral is not None:
        example=nb.Nifti1Image(np.asarray(cerebral.cpu().numpy()),geometry.affine)
    plan=None
    if example is not None:
        plan=TorchApplyWarp(device=DEVICE).prepare(example,ref,warp=anat/'MNI_to_T1_warp.nii.gz',
                                    warp_convention='relative',interpolation='trilinear')
        weights=plan._valid.float()
        def sample(data):
            # FNIT f01b9a02 native CUDA frame sampler. Atlas grids checked above.
            return plan._sample_frames(data.float()[None],weights)[0]
        if cerebral is not None:
            cerebral=sample(cerebral)>50
    for i,name in enumerate(names):
        if i in (0,15):
            yield None,'FAST tissue PVE',True
        elif i in (1,16):
            yield cerebral,'HarvardOxford cerebral probability > 50%',cerebral is not None
        elif name in sources:
            stem,value=sources[name]
            mask=sample(groups[stem][1]==value)>.5
            yield mask,stem+' label '+str(value),True
        else:
            yield None,'missing BIP atlas for '+name,False


def signal_map(key,image,variance,precision,ref):
    values=load_tensor(image,ref)
    good=torch.isfinite(values)
    weights=None
    if variance is not None or precision is not None:
        require(variance is None or precision is None,key+' cannot use both precision and variance')
        param=load_tensor(variance if variance is not None else precision,ref)
        good&=torch.isfinite(param)&(param>0)
        weights=torch.zeros_like(values,dtype=torch.float64)
        weights[good]=param[good].double().reciprocal() if variance is not None else param[good].double()
    return dict(key=key,values=values,good=good,weights=weights)


def summarize(data,valid,mask):
    n=int(mask.sum())
    raw=mask&valid
    result=dict(n_region=n,n_valid=int(raw.sum()))
    if data is None:
        return dict(result,status='not_acquired',n_usable=0)
    usable=raw&data['good']
    k=int(usable.sum())
    result.update(n_usable=k,fraction_usable=k/n if n else None)
    if k<10:
        return dict(result,status='fewer_than_10_T1_voxels')
    x=data['values'][usable].double()
    result['mean']=float(x.mean())
    if data['weights'] is None:
        return dict(result,status='descriptive_only',value=result['mean'])
    weights=data['weights'][usable]
    weights/=weights.sum()
    value=float((weights*x).sum())
    require(math.isfinite(value),'Nonfinite weighted mean')
    return dict(result,value=value,precision_weighted_mean=value,
                effective_weight_count=float(weights.square().sum().reciprocal()),status='computed')


def anatomy_checks(anat,ref,brain,gm,wm):
    """Separately named anatomical summaries, never substitutes for BIP labels."""
    for name in ('aseg_to_T1','GMatlas_to_T1'):
        path=anat/(name+'.nii.gz')
        if not path.is_file():
            continue
        seg=load_tensor(path,ref)
        require(torch.equal(seg,seg.round()),'Non-integral '+name)
        if name=='aseg_to_T1':
            for side,ids in [('L',(11,12,10,3,2,8)),('R',(50,51,49,42,41,47))]:
                for label,code,tissue in zip(('Caudate','Putamen','Thalamus','Cortex','CerebralWM','Cerebellum'),
                                             ids,(brain,brain,brain,gm,wm,gm)):
                    yield label+'_'+side,name+' label '+str(code),(seg==code)&tissue
        else:
            yield 'Cortex',name+' labels 1-96',gm&(seg>=1)&(seg<=96)
            for side,ids in [('L',(99,101,97)),('R',(100,102,98))]:
                for label,code in zip(('Caudate','Putamen','Thalamus'),ids):
                    yield label+'_'+side,name+' label '+str(code),brain&(seg==code)


def measured_signals(asl,ref,brain,meta,flow,transit):
    # Registration support is independent of whether the kinetic fit succeeded.
    coverage=brain&(load_tensor(asl/'registration_valid_mask_to_T1.nii.gz',ref)>.5)
    def image(stem):
        path=asl/(stem+'_to_T1.nii.gz')
        return load_tensor(path,ref),path.name
    if meta['signal']=='vendor':
        sub,name=image('deltam')
        yield coverage,sub,name,meta.get('subtraction_pld_s'),None,'deltaM'
        yield coverage,flow['values'],'vendor_to_T1.nii.gz',meta.get('vendor_pld_s'),None,'vendor_CBF'
        return
    m0,_=image('M0_aligned')
    for delay in meta['pld_s']:
        sub,name=image('deltam_'+str(round(1000*delay))+'ms')
        yield coverage,sub,name,delay,m0,'deltaM'
    if not meta['calibrated']:
        reliable=coverage&(image('reliable')[0]>.5)
        yield reliable,flow['values'],'relative_to_T1.nii.gz',None,None,'conditional_relative'
        if not meta['att_verified']:
            yield reliable,transit['values'],'ATT_to_T1.nii.gz',None,None,'conditional_ATT'


@torch.no_grad()
def run(anat_dir,asl_dir,assets,*,conditional=True,signal='CBF',flow=None,flow_var=None,
        att=None,att_var=None,valid_mask=None,flow_precision=None,att_precision=None,fit_meta=None):
    """Read T1-aligned ASL maps. Only a confirmed calibrated run writes numbered IDPs."""
    start=time.monotonic()
    anat,asl,assets=map(Path,(anat_dir,asl_dir,assets))
    require(torch.cuda.is_available(),'A CUDA device is required')
    require(signal in ('CBF','relative','vendor') and isinstance(conditional,bool),'Invalid ASL mode')
    require(conditional or signal=='CBF','Uncalibrated signal is only supported in conditional mode')
    if signal=='vendor':
        require(all(x is None for x in (flow_var,flow_precision,att,att_var,att_precision)),
                'The uncalibrated vendor branch accepts no variance or ATT maps')
    torch.cuda.set_device(0)
    out=asl/('conditional' if conditional else 'confirmed')
    out.mkdir(exist_ok=True,parents=True)
    def location(given,stem):
        return Path(given) if given is not None else asl/(stem+'_to_T1.nii.gz')
    ref=nb.load(anat/'T1_brain.nii.gz')
    require(ref.ndim==3,'Expected T1 brain image')
    brain=load_tensor(anat/'T1_mask.nii.gz',ref)>.5
    pve=[load_tensor(anat/f'T1_brain_pve_{i}.nii.gz',ref) for i in (1,2)]
    require(all(x.isfinite().all() and x.min()>=-.001 and x.max()<=1.001 for x in pve),'Invalid FAST PVE')
    gm,wm=brain&(pve[0]>.7),brain&(pve[1]>.9)
    del pve
    mask=load_tensor(location(valid_mask,'valid_mask'),ref)
    require(((mask==0)|(mask==1)).all(),'valid mask must contain only 0 and 1')
    valid=brain&mask.bool()
    if signal!='vendor' and flow_precision is None:
        flow_var=location(flow_var,signal+'_var')
    f=signal_map(signal,location(flow,signal),flow_var,flow_precision,ref)
    transit=None
    if signal!='vendor':
        if att_precision is None:
            att_var=location(att_var,'ATT_var')
        transit=signal_map('ATT',location(att,'ATT'),att_var,att_precision,ref)
        transit['good']&=f['good']
    names=lookup(assets)
    att_verified=fit_meta['att_verified'] if fit_meta is not None else not conditional
    signals=list(measured_signals(asl,ref,brain,fit_meta,f,transit)) if fit_meta is not None else []
    descriptions=[]
    qc=dict(conditional=conditional,signal=signal,bip_commit=BIP_COMMIT,device=DEVICE,
            templates={},absent_templates=[],grid='T1, not original ASL sampling',
            thresholds={'GM':.7,'WM':.9,'warped_probability':.5,'minimum_grid_voxels':10},
            input_mask_voxels=int(mask.sum()),brain_mask_voxels=int(brain.sum()),
            valid_in_brain=int(valid.sum()),weighting='inverse variance' if signal!='vendor' else 'none',
            source_units=UNITS[signal],ATT_units='s' if transit is not None else None,
            calibration_confirmed=not conditional,att_verified=att_verified,
            official_software_equivalence_verified=False)
    rows,values,idps=[],{},{}
    for i,(roi,description,available) in enumerate(atlas_masks(anat,assets,ref,names,qc)):
        tissue=gm if i<15 else wm if i<19 else brain
        region=tissue if roi is None else tissue&roi
        if available:
            for support,data,source,delay,m0,measure in signals:
                descriptions.extend(signal_rows(names[i],region&support,data,source,delay,m0,measure))
        for j,(modality,data) in enumerate(((signal,f),('ATT',transit))):
            index=ms.key(7+i+25*j)
            name=ms.row(7+i+25*j)["fmrib_name"]
            region_name=ms.row(7+i)["fmrib_name"].split("_", 3)[-1]
            key=SOURCES[modality]+'_'+region_name
            row=dict(field_id=index,reference_name=name,
                     value_name=key,units=UNITS[modality],region=names[i],region_source=description)
            if not available:
                row.update(status='missing_template')
            else:
                row.update(summarize(data,valid,region))
                if row.get('value') is not None:
                    values[key]=row['value']
                    if not conditional or (j==1 and att_verified):
                        idps[index]=row['value']
                        row['formal_value']=row['value']
                    elif row['status']=='computed':
                        row['status']='conditional'
            rows.append(row)
    rows.sort(key=lambda row:row['field_id'])
    save_table(out/'regions.tsv',rows)
    save_json(out/'regional_values.json',values)
    if signals:
        write_signals(asl/'asl_signal_regions.csv',descriptions)
        qc.update(signal_rows=len(descriptions),signal_rows_available=sum(math.isfinite(r['Value']) for r in descriptions),
                  signal_source='asl_signal_regions.csv',signal_mean='arithmetic, ratio computed voxelwise with M0 > 0',
                  signal_mask='T1 ROI and registration support, reliable fits for conditional signals')
    if not conditional or att_verified:
        confirmed=asl/'confirmed'
        confirmed.mkdir(exist_ok=True)
        save_json(confirmed/'idps.json',idps)
        if fit_meta is not None:
            qc['idps_sha256']=digest(confirmed/'idps.json')
            qc['fit_sha256']=digest(asl/'fit_qc.json')
    exploratory=[]
    for label,source,region in anatomy_checks(anat,ref,brain,gm,wm):
        for data in (f,transit):
            if data is None:
                continue
            key=data['key']
            row=dict(region=label,region_source=source,value_name=SOURCES[key]+'_'+label,units=UNITS[key])
            row.update(summarize(data,valid,region))
            if row['status']=='computed':
                row['status']='anatomical_check_only'
            exploratory.append(row)
    save_table(out/'anatomical_checks.tsv',exploratory)
    torch.cuda.synchronize()
    qc.update(n_rows=len(rows),n_signal=sum('value' in row for row in rows[:25]),
              n_ATT=sum('value' in row for row in rows[25:]),n_formal=len(idps),
              n_descriptive_checks=len(exploratory),seconds=time.monotonic()-start,
              peak_allocated_bytes=torch.cuda.max_memory_allocated(),
              result_folder=out.name)
    save_json(out/'region_qc.json',qc)
    print('ASL region summaries',signal,qc['n_signal'],qc['n_ATT'],'confirmed',len(idps),flush=True)
    return qc


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ('anat','out','assets'):
        parser.add_argument('--'+key,type=Path,required=True)
    parser.add_argument('--signal',choices=('relative','vendor','CBF'),required=True)
    parser.add_argument('--confirmed',action='store_true')
    args=parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA is required')
    torch.cuda.set_per_process_memory_fraction(min(.95,18.e9/torch.cuda.get_device_properties(0).total_memory),0)
    torch.backends.cuda.matmul.allow_tf32=True
    torch.backends.cudnn.allow_tf32=True
    torch.set_num_threads(2)
    run(args.anat,args.out,args.assets,conditional=not args.confirmed,signal=args.signal)

