"""Gather scanner reconstructions and normalize only validated QSM to ppb."""
from pathlib import Path
import argparse, json, shutil, hashlib
import numpy as np
import nibabel as nb
def digest(f):return hashlib.sha256(f.read_bytes()).hexdigest()


def ppb_proof(g):
    """Check the actual image, sidecar and provenance before quantitative use."""
    path=g/'QSM_vendor.nii.gz'
    info=json.loads((g/'QSM_vendor.json').read_text())
    provenance=json.loads((g/'provenance.json').read_text())['ScannerMaps']['QSM_vendor']
    if (info!=provenance or info.get('Units')!='ppb' or not info.get('UnitsConfirmed')
            or info.get('SignInverted') is not False
            or info.get('ScaleToPPB')!={'ppb':1.,'ppm':1000.}.get(info.get('SourceUnits'),-1)
            or info.get('ImageSHA256')!=info.get('OutputSHA256') or digest(path)!=info.get('OutputSHA256')
            or (info.get('SourceUnits')=='ppb' and info.get('SourceSHA256')!=info.get('OutputSHA256'))):
        raise ValueError('QSM output or ppb provenance mismatch. Recheck the DICOM conversion.')
    return info


def normalize_qsm(src,dst):
    from fnit.head_qsm.units import load_ppb
    values,meta=load_ppb(src)
    if meta['Units']!='ppb' or meta['SourceUnits'] not in ('ppb','ppm') or meta['SourceSHA256']!=digest(src):
        raise ValueError('QSM source changed or units were not verified')
    if meta['SourceUnits']=='ppb':
        # Keep the original signed pixels, NIfTI scaling and compressed bytes.
        shutil.copyfile(src,dst)
    else:
        # Values already include NIfTI slope/intercept and the ppm-to-ppb conversion.
        source=nb.load(src)
        converted=nb.Nifti1Image(values,source.affine,source.header.copy())
        converted.set_data_dtype(np.float32)
        converted.header.set_slope_inter(1.,0.)
        nb.save(converted,dst)
    actual=nb.load(dst)
    if (not np.allclose(actual.affine,nb.load(src).affine,rtol=0,atol=.001)
            or not np.array_equal(actual.get_fdata(dtype=np.float32),values)):
        raise ValueError('QSM ppb readback mismatch')
    h=digest(dst)
    if meta['SourceUnits']=='ppb' and h!=meta['SourceSHA256']:
        raise ValueError('QSM copy mismatch')
    return dict(meta,UnitsConfirmed=True,ImageSHA256=h,OutputSHA256=h,
                Description='Scanner reconstruction in ppb before CSF referencing. Original polarity retained.')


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
        dest=out/(label+'.nii.gz')
        if tag=='QSM':
            info=normalize_qsm(f,dest)
        else:
            if not np.isfinite(np.asanyarray(x.dataobj)).all():raise ValueError(tag+' nonfinite scanner values')
            shutil.copyfile(f,dest)
            if digest(f)!=digest(dest):raise ValueError('copy mismatch')
            info=dict(SourceSHA256=digest(f),UnitsConfirmed=False,Units='original scanner units',
                      Description='Original SWI scanner output.')
        audit['ScannerMaps'][label]=dict(info,SourceFile=f.name,ScannerMap=tag,EchoCount=len(meta['echoes']))
        (out/(label+'.json')).write_text(json.dumps(audit['ScannerMaps'][label],indent=2)+'\n')
    (out/'provenance.json').write_text(json.dumps(audit,indent=2)+'\n')
    print(audit)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for name in ['session','supplemental','gre']:p.add_argument('--'+name,type=Path,required=True)
    a=p.parse_args();collect(a.session.resolve(),a.supplemental.resolve(),a.gre.resolve())
