"""Prepare HEAD NODDI or DTI64 with its own reverse PE b0. Exclude clinical MSH."""
import os,json,sys,subprocess,tempfile
from pathlib import Path
import numpy as np
import nibabel as nb

def require(q,msg):
    if not q:raise ValueError(msg)

NODDI_PARAMS=('ICVF','OD','ISOVF')

def acquisition(path):
    """Select only explicitly labelled HEAD acquisitions, never by shape alone."""
    name=Path(path).name
    for acq in ('NODDI','DTI64'):
        tag='acq-'+acq+'_dwi.nii.gz'
        if name==tag or name.endswith('_'+tag):
            return acq
    raise ValueError('Expected acq-NODDI_dwi or acq-DTI64_dwi')

def _shells(b,acq):
    require(b.ndim==1 and np.isfinite(b).all() and (b>=0).all(),'invalid b-values')
    shell=np.round(b/100)*100
    expected={0.,1000.} if acq=='DTI64' else {0.,1000.,2000.}
    require(set(shell.tolist())==expected,'b-value shells do not match '+acq)
    if acq=='DTI64':
        require((shell==0).sum()==1 and (shell==1000).sum()==64,
                'DTI64 requires one b0 and 64 b1000 volumes')
    return shell

def acquisition_from_output(out):
    """Use the original BIDS basename even if the input tree is no longer mounted."""
    meta=json.loads((Path(out)/'dwi/inputs.json').read_text())
    acq=acquisition(meta['main'])
    require(meta.get('acquisition',acq)==acq,'acquisition metadata mismatch')
    if 'bvals_raw' in meta:
        _shells(np.asarray(meta['bvals_raw'],dtype=float),acq)
    return acq

def active_maps(keys,acq):
    require(acq in ('NODDI','DTI64'),'unknown diffusion acquisition')
    return tuple(k for k in keys if acq=='NODDI' or k not in NODDI_PARAMS)

def metadata(f):
    return json.loads(Path(str(f)[:-7]+'.json').read_text())

def get_pe(j,im):
    pe=j['PhaseEncodingDirection']
    require(pe in ['i','i-','j','j-','k','k-'],'unknown phase encoding')
    v=np.zeros(3,dtype=int)
    idx='ijk'.index(pe[0])
    v[idx]=-1 if '-' in pe else 1
    if idx==0 and np.linalg.det(im.affine[:3,:3])>0:v[0]*=-1
    t=float(j['TotalReadoutTime'])
    require(0<t<1,'readout time not in seconds')
    if 'EffectiveEchoSpacing' in j:
        require(np.isclose(j['EffectiveEchoSpacing']*(im.shape[idx]-1),t,rtol=.005),'readout mismatch')
    return v,t

def load_inputs():
    f,r=[os.environ[k] for k in ('DWI','REV')]
    acq=acquisition(f)
    require(('_acq-'+acq+'_dir-') in ('_'+Path(r).name) and Path(r).name.endswith('_epi.nii.gz'),
            'expected matching reverse '+acq+' EPI')
    x,y=nb.load(f),nb.load(r)
    a,c=metadata(f),metadata(r)
    ap,t=get_pe(a,x);pa,t2=get_pe(c,y)
    require((ap==-pa).all() and np.isclose(t,t2,rtol=.005),'expected opposite PE with matched readout')
    require(x.ndim==4 and y.ndim in (3,4) and y.shape[:3]==x.shape[:3] and np.allclose(x.affine,y.affine,atol=.002),'b0 grid mismatch')
    nrev=y.shape[3] if y.ndim==4 else 1
    require(nrev>=1,'empty reverse b0 series')
    # BIDS fmap EPI may have no gradient table. Check supplied b-values
    # when present, retaining every verified reverse b0 volume.
    rev_bval=Path(r[:-7]+'.bval')
    if rev_bval.is_file():
        rb=np.loadtxt(rev_bval,ndmin=1).ravel()
        require(len(rb)==nrev and ((rb>=0)&(rb<=50)).all(),'expected only reverse b0 volumes')
    if 'DiffusionBValue' in c:
        rb=np.asarray(c['DiffusionBValue'],dtype=float).reshape(-1)
        require(len(rb) in (1,nrev) and ((rb>=0)&(rb<=50)).all(),'reverse EPI is not b0')
    refs=c.get('IntendedFor',[])
    if isinstance(refs,str):refs=[refs]
    if refs:require(Path(f).name in {Path(q).name for q in refs},'reverse b0 association')
    b=np.loadtxt(f[:-7]+'.bval');v=np.loadtxt(f[:-7]+'.bvec')
    require(b.shape==(x.shape[3],) and v.shape==(3,len(b)),'mismatched gradients')
    require(np.allclose(np.linalg.norm(v,axis=0),(b>50).astype(float),atol=.01),'invalid bvec lengths')
    shell=_shells(b,acq)
    for s in np.unique(shell[shell>0]):
        i,j,k=v[:,shell==s]
        require(np.linalg.matrix_rank([i*i,j*j,k*k,i*j,i*k,j*k])==6,'tensor design rank')
    return x,y,b,v,shell,ap,t,pa,t2

def representative_b0(stack,affine):
    """Mean pairwise correlation after six-DOF registration. BIP 1.9.2 choose_best_B0."""
    n=stack.shape[-1]
    if n==1:return 0,dict(scores=None,selected=0,low_correlation=False)
    score=np.zeros((n,n))
    with tempfile.TemporaryDirectory(prefix='b0-',dir='.') as tmp:
        files=[Path(tmp)/('b0_%04d.nii.gz'%i) for i in range(n)]
        for i,f in enumerate(files):nb.save(nb.Nifti1Image(stack[...,i],affine),f)
        out=Path(tmp)/'aligned.nii.gz'
        for j in range(1,n):
            for i in range(j):
                subprocess.run([str(Path(os.environ['FSLDIR'])/'bin/flirt'),'-in',files[i],'-ref',files[j],
                                '-nosearch','-dof','6','-out',out],check=True)
                r=float(np.corrcoef(nb.load(out).get_fdata().ravel(),stack[...,j].ravel())[0,1])
                require(np.isfinite(r),'invalid b0 pair correlation')
                score[i,j]=score[j,i]=r
    ave=score.sum(1)/(n-1)
    best=0 if ave[0]>.98 else int(ave.argmax())
    return best,dict(scores=ave.tolist(),selected=best,low_correlation=bool(ave[best]<.95))

def topup_mean():
    pair=[nb.load(name+'.nii.gz') for name in ['main_jac','reverse_jac']]
    a,b=(im.get_fdata(dtype=np.float32).reshape(im.shape[:3]) for im in pair)
    require(a.shape==b.shape and np.allclose(pair[0].affine,pair[1].affine,atol=.001),'bad b0 grids')
    data=np.stack((np.where(a==0,b,a),np.where(b==0,a,b)),-1)
    require(np.isfinite(data).all(),'invalid TOPUP reference')
    for name,v in [('topup_corrected',data),('topup_ref',data.mean(-1))]:
        nb.save(nb.Nifti1Image(v,pair[0].affine),name+'.nii.gz')

def prepare():
    x,y,b,v,shell,ap,t,pa,t2=load_inputs()
    b0=np.where(shell==0)[0]
    full=np.asanyarray(x.dataobj)
    main=full[...,b0].astype('f4')
    rev=y.get_fdata(dtype=np.float32)
    if rev.ndim==3:rev=rev[...,None]
    for data in [main,rev]:
        require(np.isfinite(data).all() and (np.ptp(data,axis=(0,1,2))>0).all(),'empty/nonfinite b0')
    mi,qm=representative_b0(main,x.affine)
    ri,qr=representative_b0(rev,x.affine)
    stack=np.stack([main[...,mi],rev[...,ri]],axis=-1)
    info=np.array([np.r_[ap,t],np.r_[pa,t2]])
    Path('eddy_reference.txt').write_text(str(int(b0[mi])))
    Path('topup_config.txt').write_text('b02b0_1.cnf' if any(n%2 for n in x.shape[:3]) else 'b02b0.cnf')
    for name,data in zip(('main_b0','reverse_b0'),(stack[...,0],stack[...,1])):
        nb.save(nb.Nifti1Image(data,x.affine),name+'.nii.gz')
    nb.save(nb.Nifti1Image(stack,x.affine),'b0pair.nii.gz')
    np.savetxt('acqparams.txt',info,fmt='%d %d %d %.9f')
    np.savetxt('index.txt',np.ones((1,len(b)),int),fmt='%d')
    np.savetxt('bvals',b[None,:],fmt='%.7g')
    np.savetxt('bvecs',v,fmt='%.9g')
    np.savetxt('shells.bval',shell[None,:],fmt='%d')
    acq=acquisition(os.environ['DWI'])
    (Path('inputs.json')).write_text(json.dumps(dict(main=os.environ['DWI'],reverse=os.environ['REV'],
        acquisition=acq,fit_noddi=acq=='NODDI',bedpostx_model=1 if acq=='DTI64' else 2,
        b0_selection=dict(main=qm,reverse=qr,selected_main_volume0=int(b0[mi])),
        main_b0_indices0=b0.tolist(),reverse_count=rev.shape[-1],acqparams=info.tolist(),
        bvals_raw=b.tolist(),bvals_for_model=shell.tolist()),indent=2)+'\n')

def select():
    x=nb.load('data.nii.gz')
    v=np.loadtxt('eddy.eddy_rotated_bvecs')
    b=np.loadtxt('bvals')
    require(v.shape==(3,len(b)) and len(b)==x.shape[3] and np.allclose(np.linalg.norm(v,axis=0),b>50,atol=.02),'EDDY gradients invalid')
    np.savetxt('rotated.bvec',v,fmt='%.10g')
    mode=os.environ.get('GRADIENT_FRAME','rotated')
    require(mode in ('ukb','rotated'),'unrecognized gradient frame')
    if mode=='ukb':v=np.loadtxt('bvecs')
    np.savetxt('model.bvec',v,fmt='%.10g')
    info=json.loads(Path('inputs.json').read_text())
    info['gradient_frame']=mode
    info['bvals_for_model']=(50*np.round(b/50)).tolist()
    info['mask_source']=Path('mask_source.txt').read_text().strip()
    Path('inputs.json').write_text(json.dumps(info,indent=2)+'\n')
    ids=(b<100)|(np.abs(b-1000)<100)
    np.savetxt('tensor.bval',b[None,ids],fmt='%.7g')
    np.savetxt('tensor.bvec',v[:,ids],fmt='%.10g')
    raw=x.get_fdata(dtype=np.float32)
    require(np.isfinite(raw).all(),'nonfinite corrected data')
    nb.save(nb.Nifti1Image(raw[...,ids],x.affine),'tensor.nii.gz')
    nb.save(nb.Nifti1Image(raw[...,b<=50].mean(-1),x.affine),'b0_corrected.nii.gz')

if __name__=='__main__':
    if sys.argv[1]=='acquisition':
        print(acquisition_from_output(os.environ['OUT']))
    else:
        {'prepare':prepare,'topup_mean':topup_mean,'select':select,'check':load_inputs}[sys.argv[1]]()
