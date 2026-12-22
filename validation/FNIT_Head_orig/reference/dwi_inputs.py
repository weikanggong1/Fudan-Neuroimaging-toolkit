"""Prepare HEAD NODDI or DTI64 with optional matched reverse PE b0. Exclude clinical MSH."""
import os,json,sys,subprocess,tempfile,re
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

def _protocol(path):
    m = re.search(r'(?:^|_)acq-([A-Za-z0-9]+)_', Path(path).name)
    label = m[1] if m else ''
    require(label in ('NODDI', 'DTI64', 'DTI32'),
            'unsupported acquisition (clinical MSH, DSI and unknown DWI excluded)')
    return label

def _shells(b, acq=None):
    require(b.ndim == 1 and np.isfinite(b).all() and (b >= 0).all(), 'invalid b-values')
    b0 = b <= 50
    low = np.abs(b - 1000) < 100
    require(b0.any(), 'no b0')
    require(low.sum() >= 6, 'fewer than six b1000 volumes')
    # Nominal shells identify the acquisition. Fitting retains the measured b-values.
    shell = np.rint(b / 100) * 100
    shell[b0] = 0
    shell[low] = 1000
    require(np.all((shell == 0) == b0) and np.all((shell == 1000) == low),
            'ambiguous shell assignment')
    mode = 'NODDI' if np.any(~(low | b0)) else 'DTI64'
    if acq is not None:
        require(acq == mode, 'gradient shells do not match selected branch')
    return shell

def _tensor_rank(v):
    i, j, k = v
    require(np.linalg.matrix_rank([i*i, j*j, k*k, i*j, i*k, j*k]) == 6,
            'insufficient independent directions for tensor fit')

def metadata(f):
    return json.loads(Path(str(f)[:-7]+'.json').read_text(encoding='utf-8-sig'))

def get_pe(j, im):
    pe = j.get('PhaseEncodingDirection')
    require(pe in ('i', 'i-', 'j', 'j-', 'k', 'k-'), 'missing/invalid PhaseEncodingDirection')
    v = np.zeros(3, dtype=int)
    idx = 'ijk'.index(pe[0])
    v[idx] = -1 if '-' in pe else 1
    if idx == 0 and np.linalg.det(im.affine[:3,:3]) > 0:
        v[0] *= -1
    require('TotalReadoutTime' in j, 'missing TotalReadoutTime')
    t = float(j['TotalReadoutTime'])
    require(0 < t < 1, 'readout time not in seconds')
    if 'EffectiveEchoSpacing' in j:
        require(np.isclose(float(j['EffectiveEchoSpacing'])*(im.shape[idx]-1), t, rtol=.005),
                'readout mismatch')
    return v, t

def _signal(arr):
    for index in range(arr.shape[-1]):
        vol = arr[..., index]
        require(np.isfinite(vol).all() and float(vol.max()) > float(vol.min()),
                'empty or nonfinite diffusion volume (zero-based index %d)' % index)

def _read(path, reverse=None, signal=False):
    f = str(path)
    protocol = _protocol(f)
    require(f.endswith('_dwi.nii.gz'), 'expected BIDS DWI')
    x = nb.load(f)
    require(x.ndim == 4 and np.isfinite(x.affine).all() and
            abs(np.linalg.det(x.affine[:3,:3])) > 1e-8, 'invalid DWI geometry')
    a = metadata(f)
    ap, t = get_pe(a, x)
    b = np.loadtxt(f[:-7]+'.bval', ndmin=1)
    v = np.loadtxt(f[:-7]+'.bvec', ndmin=2)
    require(b.shape == (x.shape[3],) and v.shape == (3, len(b)), 'mismatched gradients')
    shell = _shells(b)
    require(np.allclose(np.linalg.norm(v, axis=0), (b>50).astype(float), atol=.01),
            'invalid bvec lengths')
    for s in np.unique(shell[shell > 0]):
        _tensor_rank(v[:, shell == s])
    if signal:
        _signal(x.get_fdata(dtype=np.float32, caching='unchanged'))
    if not reverse:
        return x, None, b, v, shell, ap, t, None, None
    r = str(reverse)
    require(_protocol(r) == protocol and '_dir-' in r and r.endswith('_epi.nii.gz'),
            'expected matching reverse EPI')
    y = nb.load(r)
    c = metadata(r)
    pa, t2 = get_pe(c, y)
    require((ap == -pa).all() and np.isclose(t, t2, rtol=.005),
            'expected opposite PE with matched readout')
    require(y.ndim in (3, 4) and y.shape[:3] == x.shape[:3] and
            np.allclose(x.affine, y.affine, rtol=0, atol=.002), 'reverse b0 grid mismatch')
    nrev = y.shape[3] if y.ndim == 4 else 1
    require(nrev >= 1, 'empty reverse b0 series')
    rev_bval = Path(r[:-7]+'.bval')
    if rev_bval.is_file():
        rb = np.loadtxt(rev_bval, ndmin=1).ravel()
        require(len(rb) == nrev and ((rb >= 0) & (rb <= 50)).all(), 'expected only reverse b0 volumes')
    if 'DiffusionBValue' in c:
        rb = np.asarray(c['DiffusionBValue'], dtype=float).reshape(-1)
        require(len(rb) in (1, nrev) and ((rb >= 0) & (rb <= 50)).all(), 'reverse EPI is not b0')
    refs = c.get('IntendedFor', [])
    if isinstance(refs, str):
        refs = [refs]
    if refs:
        require(Path(f).resolve().name in {Path(q).name for q in refs}, 'reverse b0 association')
    if signal:
        _signal(y.get_fdata(dtype=np.float32, caching='unchanged').reshape((*y.shape[:3], nrev)))
    return x, y, b, v, shell, ap, t, pa, t2

def classify(path, reverse=None, signal=False):
    """Check one real acquisition and, if supplied, one reverse-PE candidate."""
    result = dict(eligible=False, mode=None, reason='', branches=[], topup=False,
                  b0=0, b1000=0, shells=[])
    try:
        _, rev, _, _, shell, *_ = _read(path, reverse, signal=signal)
        shells = sorted(set(map(int, shell)))
        multi = len(shells) > 2
        result.update(eligible=True, mode='NODDI' if multi else 'DTI64',
                      topup=rev is not None, b0=int((shell == 0).sum()),
                      b1000=int((shell == 1000).sum()), shells=shells,
                      branches=['dwi', 'tbss'] + (['noddi'] if multi else []))
    except (ImportError, MemoryError):
        raise
    except Exception as exc:
        result['reason'] = type(exc).__name__ + ': ' + str(exc)
    return result


def acquisition_from_output(out):
    """Use the original BIDS basename even if the input tree is no longer mounted."""
    meta=json.loads((Path(out)/'dwi/inputs.json').read_text())
    if 'source_protocol' in meta:
        require(_protocol(meta['main'])==meta['source_protocol'], 'source protocol changed')
        acq=meta['acquisition']
        require(acq in ('DTI64','NODDI') and 'bvals_raw' in meta,'incomplete acquisition')
    else:
        acq=acquisition(meta['main'])
    require(meta.get('acquisition',acq)==acq,'acquisition metadata mismatch')
    if 'bvals_raw' in meta:
        _shells(np.asarray(meta['bvals_raw'],dtype=float),acq)
    return acq

def active_maps(keys,acq):
    require(acq in ('NODDI','DTI64'),'unknown diffusion acquisition')
    return tuple(k for k in keys if acq=='NODDI' or k not in NODDI_PARAMS)

def load_inputs():
    path = os.environ['DWI']
    data = _read(path, os.environ.get('REV'))
    _shells(data[2], acquisition(path))
    return data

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
    x, y, b, v, shell, ap, t, pa, t2 = load_inputs()
    b0 = np.flatnonzero(shell == 0)
    full = x.get_fdata(dtype=np.float32, caching='unchanged')
    _signal(full)
    main = full[..., b0]
    del full
    mi, qm = representative_b0(main, x.affine)
    nb.save(nb.Nifti1Image(main[..., mi], x.affine), 'main_b0.nii.gz')
    info = np.array([np.r_[ap, t]])
    qr = None
    nrev = 0
    if y is not None:
        rev = y.get_fdata(dtype=np.float32)
        if rev.ndim == 3:
            rev = rev[..., None]
        _signal(rev)
        nrev = rev.shape[-1]
        ri, qr = representative_b0(rev, x.affine)
        stack = np.stack([main[..., mi], rev[..., ri]], axis=-1)
        nb.save(nb.Nifti1Image(rev[..., ri], x.affine), 'reverse_b0.nii.gz')
        nb.save(nb.Nifti1Image(stack, x.affine), 'b0pair.nii.gz')
        info = np.array([np.r_[ap, t], np.r_[pa, t2]])
        Path('topup_config.txt').write_text('b02b0_1.cnf' if any(n%2 for n in x.shape[:3])
                                            else 'b02b0.cnf')
    Path('eddy_reference.txt').write_text(str(int(b0[mi])))
    np.savetxt('acqparams.txt', info, fmt='%d %d %d %.9f')
    np.savetxt('index.txt', np.ones((1, len(b)), int), fmt='%d')
    np.savetxt('bvals', b[None,:], fmt='%.7g')
    np.savetxt('bvecs', v, fmt='%.9g')
    np.savetxt('shells.bval', shell[None,:], fmt='%d')
    acq = acquisition(os.environ['DWI'])
    source=Path(os.environ['DWI']).resolve()
    record = dict(main=str(source), source_protocol=_protocol(source),
                  reverse=str(Path(os.environ['REV']).resolve()) if y is not None else None,
                  topup=y is not None, acquisition=acq, fit_noddi=acq=='NODDI',
                  fit_tractography=False, bedpostx_model=None,
                  b0_selection=dict(main=qm, reverse=qr, selected_main_volume0=int(b0[mi])),
                  main_b0_indices0=b0.tolist(), reverse_count=nrev, acqparams=info.tolist(),
                  bvals_raw=b.tolist(), bvals_for_model=shell.tolist())
    Path('inputs.json').write_text(json.dumps(record, indent=2)+'\n')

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
    require(np.allclose(b, info['bvals_raw'], atol=.001), 'b-values changed during EDDY')
    shell = _shells(b, info['acquisition'])
    ids = (shell == 0) | (shell == 1000)
    _tensor_rank(v[:, shell == 1000])
    info['tensor_indices0'] = np.flatnonzero(ids).tolist()
    info['tensor_shells'] = [0, 1000]
    info['bvals_for_model']=(50*np.round(b/50)).tolist()
    info['mask_source']=Path('mask_source.txt').read_text().strip()
    Path('inputs.json').write_text(json.dumps(info,indent=2)+'\n')
    np.savetxt('tensor.bval',b[None,ids],fmt='%.7g')
    np.savetxt('tensor.bvec',v[:,ids],fmt='%.10g')
    raw=x.get_fdata(dtype=np.float32)
    _signal(raw)
    nb.save(nb.Nifti1Image(raw[...,ids],x.affine),'tensor.nii.gz')
    nb.save(nb.Nifti1Image(raw[...,b<=50].mean(-1),x.affine),'b0_corrected.nii.gz')

if __name__=='__main__':
    if sys.argv[1]=='acquisition':
        print(acquisition_from_output(os.environ['OUT']))
    else:
        {'prepare':prepare,'topup_mean':topup_mean,'select':select,'check':load_inputs}[sys.argv[1]]()
