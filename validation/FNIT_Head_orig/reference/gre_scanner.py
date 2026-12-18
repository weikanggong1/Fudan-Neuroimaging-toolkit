"""Gather available scanner images with explicit provenance; no QSM unit conversion."""
from pathlib import Path
import argparse, json, shutil, hashlib
import numpy as np
import nibabel as nb
def digest(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def collect(session,extra,out):
    if session.parts[-2:]!=extra.parts[-2:] or out==extra or extra in out.parents:raise ValueError('Invalid session pairing')
    meta=json.loads((out/'susceptibility.json').read_text())
    ref=nb.load(out/'magnitude_echo1.nii.gz')
    valid=np.asarray(nb.load(out/'fit_mask.nii.gz').dataobj)>0
    p=nb.load(out/'R2star_Hz.nii.gz').get_fdata(dtype=np.float32)
    q=nb.load(out/'T2star_ms.nii.gz').get_fdata(dtype=np.float32)
    if not valid.any() or not np.allclose((p*q)[valid],1000,rtol=2e-6):raise ValueError('T2star reciprocity check failed')
    original=nb.load(session/'anat'/meta['echoes'][0]['magnitude'])
    # susceptibility.magnitude writes float32 after NIfTI slope/intercept.
    # Comparing against the float64 proxy expansion rejects valid scaled data.
    if (ref.shape!=original.shape or not np.allclose(ref.affine,original.affine,rtol=0,atol=.001)
            or not np.array_equal(ref.get_fdata(dtype=np.float32),original.get_fdata(dtype=np.float32))):
        raise ValueError('Echo 1 changed')
    s=np.zeros(ref.shape,'f8')
    for echo in meta['echoes']:
        v=nb.load(session/'anat'/echo['magnitude']).get_fdata()
        if not np.isfinite(v).all():raise ValueError('Nonfinite magnitude')
        s+=np.square(v)
    rms=np.sqrt(s/len(meta['echoes'])).astype('f4')
    nb.save(nb.Nifti1Image(rms,ref.affine),'%s/magnitude_rms.nii.gz'%out)
    audit={'EchoCount':len(meta['echoes']),'MagneticFieldStrength':meta['echoes'][0]['field_T'],
           'Echo1MatchesSource':True,'RMS':'across magnitude echoes for image registration, not sum-of-squares across coils',
           'ValidFitVoxels':int(valid.sum()),'MaxAbsReciprocityError':float(np.max(np.abs((p*q)[valid]-1000))),
           'ScannerMaps':{},'NewQSMInversion':False}
    for tags,label in [(('SWIcombined','SWI'),'SWI_vendor'),(('QSM',),'QSM_vendor')]:
        for tag in tags:
            files=[f for f in (extra/'scanner').glob('*_'+tag+'.nii.gz') if '_echo-' not in f.name]
            if files:break
        if not files:continue
        if len(files)!=1:raise ValueError('Ambiguous '+tag)
        f=files[0];x=nb.load(f)
        if x.shape!=ref.shape or not np.allclose(x.affine,ref.affine,rtol=0,atol=.001):raise ValueError(tag+' geometry mismatch')
        if not np.isfinite(np.asanyarray(x.dataobj)).all():raise ValueError(tag+' nonfinite scanner values')
        dest=out/(label+'.nii.gz')
        shutil.copyfile(f,dest)
        if digest(f)!=digest(dest):raise ValueError('copy mismatch')
        audit['ScannerMaps'][label]=dict(SourceFile=f.name,SourceSHA256=digest(f),UnitsConfirmed=False,
            ScannerMap=tag,Units='original scanner units',EchoCount=len(meta['echoes']),
            Description='Original scanner output. No conversion to ppm or ppb.')
        (out/(label+'.json')).write_text(json.dumps(audit['ScannerMaps'][label],indent=2)+'\n')
    (out/'provenance.json').write_text(json.dumps(audit,indent=2)+'\n')
    print(audit)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for name in ['session','supplemental','gre']:p.add_argument('--'+name,type=Path,required=True)
    a=p.parse_args();collect(a.session.resolve(),a.supplemental.resolve(),a.gre.resolve())
