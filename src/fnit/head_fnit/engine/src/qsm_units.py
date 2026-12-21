"""Bind each FNIT susceptibility image to a single verified ppb conversion."""
import json

from fnit.head_qsm.units import digest, load_ppb, sidecar


def scanner_files(folder):
    return sorted(p for p in folder.glob('*_QSM.nii*')
                  if p.is_file() and p.name.endswith(('_QSM.nii', '_QSM.nii.gz')))


def source(path):
    """Accept only explicit units. Do not infer polarity or apply vendor scale twice."""
    try:
        data, info = load_ppb(path)
    except (ValueError, OSError, KeyError) as exc:
        raise ValueError(f'Invalid QSM input {path.name}. Repeat DICOM conversion and verify the JSON sidecar: {exc}') from exc
    if info.get('Units') != 'ppb' or info.get('SignInverted') is not False:
        raise ValueError('QSM conversion did not preserve polarity in ppb')
    return data, info


def metadata(path, info, reference='vendor'):
    if reference=='vendor' and info.get('Reconstruction')=='FNIT':reference='unreferenced'
    return dict(Units='ppb', units='ppb', UnitsConfirmed=True, ImageSHA256=digest(path),
                PhysicalPolarityConfirmed=info['PhysicalPolarityConfirmed'],
                SignInverted=False, QSMProvenance=info, reference=reference)


def checked(path, reference='vendor'):
    """Reject unlabelled legacy products or sidecars belonging to another image."""
    side = sidecar(path)
    if not (side.is_file() and path.is_file()):
        raise ValueError(f'Incomplete QSM output {path.name}. Use a fresh batch.')
    row = json.loads(side.read_text(encoding='utf-8'))
    provenance = row.get('QSMProvenance', {})
    if reference=='vendor' and provenance.get('Reconstruction')=='FNIT':reference='unreferenced'
    if (row.get('Units') != 'ppb' or row.get('units') != 'ppb'
            or row.get('UnitsConfirmed') is not True or row.get('reference') != reference or row.get('SignInverted') is not False
            or provenance.get('Units') != 'ppb' or provenance.get('SignInverted') is not False
            or row.get('ImageSHA256') != digest(path)):
        raise ValueError(f'Changed or unverified ppb image {path.name}. Use a fresh batch.')
    return row


def check_reference(g, record):
    raw = checked(raw_path(g))
    fixed = checked(g/'QSM_csf.nii.gz', 'CSF')
    if (record.get('Units') != 'ppb' or record.get('units') != 'ppb'
            or record.get('source_sha256') != raw['ImageSHA256']
            or record.get('csf_sha256') != fixed['ImageSHA256']
            or record.get('QSMProvenance') != raw['QSMProvenance']
            or fixed['QSMProvenance'] != raw['QSMProvenance']
            or fixed.get('offset') != record.get('offset')):
        raise ValueError('Stale QSM reference. Recompute GRE and CSF in a fresh batch.')


def raw_path(folder):
    paths = [folder / ('QSM_' + name + '.nii.gz') for name in ('vendor', 'recon')]
    present = [p for p in paths if p.is_file()]
    if len(present) > 1:
        raise ValueError('Mixed scanner and reconstructed maps. Use a fresh batch.')
    return present[0] if present else paths[0]
