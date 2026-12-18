"""ASL measures from calibrated, non-PVC BASIL native ASL maps.

Definition: https://git.fmrib.ox.ac.uk/falmagro/uk_biobank_pipeline_v_1.5/-/tree/41a97c95/bb_asl_pipeline
See bb_asl_proc, oxford_asl_ukb_dir/{oxford_asl,oxford_asl_roi_stats.py},
bb_asl_get_IDPs and DATA_public.tar.gz:bb_data/bb_asl_format.txt.
Use Oxford reports when the input grids, registration, maps and masks match.
Otherwise apply the equivalent non-PVC ROI definitions to HEAD native maps.
No intensity calibration, background-suppression or labelling assumptions here.
"""
from reference_config import CONFIGURED, field_number
import csv
import json
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import nibabel as nb
import numpy as np
from finish_mni import resolve


# Position i denotes matching positions in the CBF and ATT groups. The two WM hemispheres
# are left/right. All other bilateral pairs are right/left in this order.
ROIS = (
    '70%+GM', 'gmmask_pure_cort', 'Right_Cerebellum', 'Left_Cerebellum',
    'Right_Frontal_Lobe', 'Left_Frontal_Lobe', 'Right_Occipital_Lobe',
    'Left_Occipital_Lobe', 'Right_Parietal_Lobe', 'Left_Parietal_Lobe',
    'Right_Temporal_Lobe', 'Left_Temporal_Lobe', 'RICA', 'LICA', 'VBA',
    '90%+WM', 'wmmask_pure_cereb', 'Left_Cerebral_White_Matter_80%+',
    'Right_Cerebral_White_Matter_80%+', 'Right_Caudate', 'Left_Caudate',
    'Right_Putamen', 'Left_Putamen', 'Right_Thalamus', 'Left_Thalamus',
)
FIELDS = {str(base+i): (measure, i) for base, measure in ((field_number('flow_begin'), 'cbf'), (field_number('transit_begin'), 'att'))
          for i in range(len(ROIS))} if CONFIGURED else {}
UNITS = {'cbf': 'mL/100g/min', 'att': 's'}
CUSTOM = {
    'MNI_seg_max_prob_masked_RandL': range(2, 12),
    'VascularTerritories_ero': (12, 13, 14),
    'HO_L_Cerebral_WM_thr80': (17,),
    'HO_R_Cerebral_WM_thr80': (18,),
}
DEEP = range(19, 25)
NAN = float('nan')


def _json(path):
    data = json.loads(path.read_text(encoding='utf-8'))
    if not isinstance(data, dict):
        raise ValueError('Invalid ' + path.name)
    return data


def _grid(im, ref):
    if im.shape[:3] != ref.shape[:3] or not np.allclose(im.affine, ref.affine, atol=1e-3, rtol=0):
        raise ValueError('ASL voxel grid mismatch')


def _image(path, ref):
    if not path.is_file():
        raise FileNotFoundError(str(path))
    im = nb.load(path)
    _grid(im, ref)
    if im.shape not in (ref.shape[:3], ref.shape[:3]+(1,)):
        raise ValueError('Expected one 3D volume in ' + path.name)
    return im.get_fdata(dtype=np.float64).reshape(ref.shape[:3])


def _mask(path, ref):
    data = _image(path, ref)
    if not np.isfinite(data).all() or not np.any(data > 0):
        raise ValueError('Invalid or empty mask ' + path.name)
    return data > 0


def _report_name(measure, i):
    tissue = '_gm' if i < 15 else '_wm' if i < 19 else ''
    return 'region_analysis' + ('_arrival' if measure == 'att' else '') + tissue


def _normal(name):
    return name.strip().replace(', ', '_-_').replace(' ', '_')


def _read_report(path):
    """Oxford bb_asl_get_IDPs takes column 7 of the LAST matching row."""
    with path.open(encoding='utf-8-sig', newline='') as fp:
        rows = csv.reader(fp)
        header = next(rows, [])
        if header[:2] != ['name', 'Nvoxels'] or header[6:7] != ['Precision-weighted mean']:
            raise ValueError('Unexpected Oxford ASL column order')
        return [(_normal(row[0]), int(row[1]), row[6]) for row in rows if len(row) >= 7]


def _official(native, ref, mask, maps, t1_to_asl, todo):
    """Only reuse full UKB-style reports tied to these same calibrated inputs."""
    directory = native/'region_analysis'
    if not directory.is_dir() or (native/'pvcorr').exists():
        return {}
    matrix = np.loadtxt(native/'asl2struct.mat')
    if matrix.shape != (4, 4) or not np.allclose(matrix @ t1_to_asl, np.eye(4), atol=1e-3):
        return {}
    if not np.array_equal(mask, _mask(native/'mask.nii.gz', ref)):
        return {}
    for measure, (values, variance) in maps.items():
        stem, var = (('perfusion_calib', 'perfusion_var_calib') if measure == 'cbf'
                     else ('arrival', 'arrival_var'))
        for name, x in ((stem, values), (var, variance)):
            if not np.allclose(x, _image(native/(name+'.nii.gz'), ref), equal_nan=True):
                return {}
    tables = {}
    for name in {_report_name(m, i) for m, i in todo.values()}:
        table = _read_report(directory/(name+'.csv'))
        keys = {row[0] for row in table}
        if not set(ROIS[:19]).issubset(keys):
            return {}
        tables[name] = table
    result = {}
    for k, (measure, i) in todo.items():
        # BIP 1.9.2 requires equality after normalization. A prefix can
        # accidentally select a different ROI (for example a suffixed mask).
        rows = [row for row in tables[_report_name(measure, i)] if row[0] == ROIS[i]]
        # The first deep label is from MNI. Harvard-Oxford must also be present.
        if len(rows) < (2 if i in DEEP else 1):
            continue
        _, n, text = rows[-1]
        value = float(text) if text and n >= 10 else NAN
        if np.isfinite(value):
            result[k] = value, f'Oxford BASIL {ROIS[i]} 逆方差加权，{UNITS[measure]}，n={n}'
        else:
            result[k] = NAN, f'Oxford BASIL {ROIS[i]} 无有效估计，n={n}'
    return result


def _fsldir(out, resources):
    if os.environ.get('FSLDIR'):
        return Path(os.environ['FSLDIR']).resolve()
    for name in ('asl.binding.json', 'asl_reg.binding.json', 'binding.json'):
        binding = out/'logs'/name
        if binding.is_file():
            root = _json(binding).get('FSL')
            if root:
                return Path(root).resolve()
    return (resources/'fsl').resolve()


def _warp(fsl, tmp, source, reference, matrix, warp=None):
    """Reproduce Oxford _transform, taking the input from T1 or MNI to ASL."""
    cmd = [str(fsl/'bin/applywarp'), '--ref='+str(reference), '--in='+str(source),
           '--out='+str(tmp/'mapped.nii.gz'), '--interp=trilinear', '--paddingsize=1',
           '--rel', '--super', '--superlevel=a', '--datatype=float']
    if warp is None:
        cmd.append('--premat='+str(matrix))
    else:
        if not warp.is_file():
            raise FileNotFoundError(str(warp))
        cmd.extend(['--warp='+str(warp), '--postmat='+str(matrix)])
    env = dict(os.environ, FSLDIR=str(fsl), FSLOUTPUTTYPE='NIFTI_GZ',
               OMP_NUM_THREADS='1', LC_ALL='C')
    target = tmp/'mapped.nii.gz'
    target.unlink(missing_ok=True)
    proc = subprocess.run(cmd, cwd=tmp, env=env, capture_output=True, text=True, timeout=600)
    if proc.returncode != 0 or not target.is_file():
        raise RuntimeError('applywarp failed ' + (proc.stderr or proc.stdout)[-240:].strip())
    image = nb.load(target)
    _grid(image, nb.load(reference))
    # Detach from the output file before the next applywarp invocation.
    array = np.array(image.dataobj, dtype=np.float32, copy=True)
    if not np.isfinite(array).all():
        raise ValueError('Non-finite projected atlas')
    return array


def _custom(directory, base, positions):
    from asl_templates import verify
    path = directory/(base+'.nii.gz')
    text = directory/(base+'.txt')
    for p in (path, text):
        verify(p.name, p.read_bytes())
    im = nb.load(path)
    data = im.get_fdata(dtype=np.float32)
    labels = np.unique(data[data != 0])
    names = [_normal(s) for s in text.read_text().splitlines() if s.strip()]
    if len(labels) != len(names) or len(set(names)) != len(names):
        raise ValueError('Atlas labels mismatch ' + base)
    by_name = dict(zip(names, labels))
    indices = [by_name[ROIS[i]] for i in positions]
    # Oxford keeps each label's integer value before interpolation. The
    # post-interpolation cutoff is 0.5 for each label, regardless of its ID.
    masks = np.stack([np.where(data == label, data, 0) for label in indices], axis=-1)
    return im.affine, masks


def _harvard(fsl):
    # The four channels below are bilateral cerebral WM and cortex.
    # UKB bb_asl_get_IDPs chooses the last duplicate for deep structures,
    # hence the Harvard-Oxford *probability* atlas and not the MNI labels.
    atlas = fsl/'data/atlases'
    im = nb.load(atlas/'HarvardOxford/HarvardOxford-sub-prob-2mm.nii.gz')
    if im.shape != (91, 109, 91, 21):
        raise ValueError('HarvardOxford-sub-prob-2mm expected 21 channels')
    sub = im.get_fdata(dtype=np.float32)
    indices = (15, 4, 16, 5, 14, 3)
    cortex = sub[..., [0, 1, 11, 12]].sum(axis=-1)
    return im.affine, np.concatenate((cortex[..., None], sub[..., indices]), axis=-1)


def _regions(out, resources, refpath, tmp, requested):
    fsl = _fsldir(out, resources)
    matrix = out/'asl_reg/t1_to_asl.mat'
    inverse = resolve(out, 'anat/MNI_to_T1_warp.nii.gz')
    masks, errors = {}, {}
    positions = {}
    for channel, group, cutoff in ((1, range(15), .7), (2, range(15, 19), .9)):
        keys = requested.intersection(group)
        if not keys:
            continue
        try:
            source = out/f'anat/fast/T1_brain_pve_{channel}.nii.gz'
            pve = _warp(fsl, tmp, source, refpath, matrix)
            if pve.ndim != 3 or pve.min() < -.001 or pve.max() > 1.001:
                raise ValueError('Invalid FAST PVE')
            tissue = pve > cutoff
            masks[group.start] = tissue
            positions.update({i: tissue for i in keys})
        except Exception as e:
            errors.update({i: str(e) for i in keys})
    batches = list(CUSTOM.items()) + [('HarvardOxford', [1, 16, *DEEP])]
    for name, group in batches:
        keys = requested.intersection(group) - errors.keys()
        if not keys:
            continue
        try:
            harvard = name == 'HarvardOxford'
            if harvard:
                affine, data = _harvard(fsl)
            else:
                affine, data = _custom(resources/'idp/asl', name, group)
            source = tmp/'atlas.nii'
            nb.save(nb.Nifti1Image(data, affine), source)
            mapped = _warp(fsl, tmp, source, refpath, matrix, inverse)
            if mapped.ndim == 3:
                mapped = mapped[..., None]
            if mapped.shape[3] != data.shape[3]:
                raise ValueError('applywarp returned incorrect channel count')
            for j, i in enumerate(group):
                if i not in keys:
                    continue
                if harvard:
                    roi = mapped[..., 0] >= 50 if i in (1, 16) else mapped[..., j-1] > 50
                else:
                    roi = mapped[..., j] > .5
                masks[i] = roi if i in DEEP else roi & positions[i]
        except Exception as e:
            errors.update({i: str(e) for i in keys})
    return masks, errors


def signal_regions(out, resources, destination, *, conditional=False):
    """Standalone descriptive means. No field IDs and no assumed calibration."""
    from fnit.head_asl.signals import signal_rows, write_signals
    from mni_asl import inputs, sha

    out, resources, dest = map(Path, (out, resources, destination))
    dest.mkdir(parents=True, exist_ok=True)
    src, reg = out/'asl', out/'asl_reg'
    qa, qc = _json(reg/'qc.json'), _json(src/'qc.json')
    if (qa.get('pass') is not True or any(qa.get(k) != v for k, v in inputs(out).items())
            or qa['matrix_sha256'] != sha(reg/'asl_to_t1.mat')
            or qa['valid_mask_sha256'] != sha(reg/'valid_brain.nii.gz')):
        raise ValueError('Invalid or changed ASL registration')
    pair = np.loadtxt(reg/'t1_to_asl.mat') @ np.loadtxt(reg/'asl_to_t1.mat')
    if pair.shape != (4, 4) or not np.allclose(pair, np.eye(4), atol=.001, rtol=0):
        raise ValueError('Inconsistent ASL/T1 transforms')
    refpath = src/'reference.nii.gz'
    ref = nb.load(refpath)
    support = _mask(reg/'valid_brain.nii.gz', ref) & _mask(src/'mask.nii.gz', ref)
    delays = qc['pld_s']
    dm = nb.load(src/'deltam.nii.gz').get_fdata(dtype=np.float32)
    if dm.ndim == 3:
        dm = dm[..., None]
    raw = qc['mode'] == 'pairs'
    m0 = _image(refpath, ref) if raw and qc['reference_type'] == 'M0' else None
    outside = 0
    if m0 is not None and (src/'m0_to_asl.mat').is_file():
        # FLIRT may fill out-of-FOV samples with a positive background value.
        # They are not observed M0, even when they pass a simple M0 > 0 check.
        acquired = _m0_support(nb.load(src/'m0_original.nii.gz'), ref, np.loadtxt(src/'m0_to_asl.mat'))
        outside = int(np.count_nonzero(support & ~acquired))
        m0 = np.where(acquired, m0, np.nan)
    vendor = _image(src/'vendor_cbf.nii.gz', ref) if 'vendor_cbf' in qa['images'] else None
    vendor_delay = qc.get('dicom_audit', {}).get('series', {}).get('cbf', {}).get('delays_s', [])
    if vendor is not None and vendor_delay and vendor_delay != delays:
        raise ValueError('Vendor CBF and subtraction DICOM delays differ')
    if conditional:
        fit = _json(dest/'fit_qc.json')
        if not raw or fit.get('conditional') is not True or fit.get('calibrated') is not False:
            raise ValueError('Expected a conditional multi-delay profile fit')
        reliable = _image(dest/'reliable.nii.gz', ref)
        if not np.isin(reliable, (0, 1)).all():
            raise ValueError('Invalid conditional reliability mask')
        fitted = {key: _image(dest/(key+'.nii.gz'), ref) for key in ('relative', 'ATT')}
    # Keep the exact native ASL masks from registration for the optional
    # profile fit. Older reference visits may not have this cache.
    cache = reg/'asl_signal_masks.npz'
    if conditional and cache.is_file():
        receipt = _json(reg/'asl_signal_regions.json')
        if (receipt.get('masks_sha256') != sha(cache)
                or receipt.get('registration_sha256') != sha(reg/'qc.json')):
            raise ValueError('ASL region masks changed after registration')
        with np.load(cache, allow_pickle=False) as saved:
            regions = saved['regions']
        if regions.shape != (len(ROIS), *ref.shape) or regions.dtype != np.bool_:
            raise ValueError('ASL region mask geometry')
        unavailable = receipt['unavailable_regions']
    else:
        with TemporaryDirectory(prefix='.asl-regions-', dir=dest) as scratch:
            masks, errors = _regions(out, resources, refpath, Path(scratch), set(range(len(ROIS))))
        regions = np.zeros((len(ROIS), *ref.shape), dtype=bool)
        for i, mask in masks.items():
            if i not in errors:
                regions[i] = support & mask
        unavailable = [ROIS[i] for i in sorted(errors)]
        if dest == reg:
            np.savez_compressed(cache, regions=regions)
    rows = []
    for i, name in enumerate(ROIS):
        # Always retain the row when a template or adequate coverage is missing.
        selected = regions[i] & support
        for j, delay in enumerate(delays):
            source = 'pld_means.nii.gz' if len(delays) > 1 else 'deltam.nii.gz'
            rows.extend(signal_rows(name, selected, dm[..., j], source, delay, m0))
        if vendor is not None:
            rows.extend(signal_rows(name, selected, vendor, 'vendor.nii.gz',
                                    vendor_delay[0] if vendor_delay else None, measure='vendor_CBF'))
        if conditional:
            for key, image in fitted.items():
                rows.extend(signal_rows(name, selected & (reliable > 0), image, key+'.nii.gz',
                                        measure='conditional_'+key))
    table = dest/'asl_signal_regions.csv'
    write_signals(table, rows)
    report = dict(grid='native ASL', statistic='arithmetic mean', minimum_voxels=10,
                  coverage='ASL mask intersected with registered T1 brain',
                  ratio='Mean of voxelwise deltaM/M0 for finite positive M0 within the source grid' if m0 is not None else None,
                  m0_outside_grid_voxels=outside,
                  reference_type=qc['reference_type'], signal=qc['signal'], pld_s=delays,
                  quantitative=False, used_for_IDP=False, conditional=conditional,
                  conditional_mask='reliable.nii.gz' if conditional else None,
                  dicom_audit_sha256=qc.get('dicom_audit_sha256'),
                  registration_sha256=sha(reg/'qc.json'),
                  masks_sha256=sha(cache) if cache.is_file() else None,
                  unavailable_regions=unavailable,
                  rows=len(rows), finite=sum(int(np.isfinite(r['Value'])) for r in rows),
                  table_sha256=sha(table))
    table.with_suffix('.json').write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
    return report


def _m0_support(moving, reference, moving_to_reference):
    """Locate target voxel centres with complete trilinear support in M0."""
    from mni_asl import axes
    to_voxel = np.linalg.inv(axes(moving)) @ np.linalg.inv(moving_to_reference) @ axes(reference)
    ijk = np.indices(reference.shape, dtype=np.float64).reshape(3, -1)
    xyz = to_voxel[:3, :3] @ ijk + to_voxel[:3, 3:4]
    last = np.asarray(moving.shape)[:, None] - 1
    return ((xyz >= -1e-6) & (xyz <= last + 1e-6)).all(axis=0).reshape(reference.shape)


def _stat(values, variance, eligible, measure, index):
    valid = eligible & np.isfinite(values) & np.isfinite(variance) & (variance > 0)
    n = int(valid.sum())
    if n < 10:
        return NAN, f'{ROIS[index]} 有效体素不足 10 个，n={n}'
    weights = 1.0 / variance[valid].astype(np.float64)
    result = np.average(values[valid], weights=weights)
    if not np.isfinite(result):
        return NAN, '无有效逆方差加权估计'
    # The Oxford region_analysis CSV stores calibrated estimates at 2 d.p.
    return float('%.2f' % result), f'HEAD BASIL {ROIS[index]} 逆方差加权，{UNITS[measure]}，n={n}'


def extract(out, resources, fields):
    """Return {str(Field_ID): (number or NaN, provenance or missing reason)}."""
    out, resources = Path(out).resolve(), Path(resources).resolve()
    todo = {k: FIELDS[k] for k in fields if k in FIELDS}
    if not todo:
        return {}
    result = {}

    def unmeasured(reason):
        return {k: result.get(k, (NAN, str(reason))) for k in todo}

    asl, reg = out/'asl', out/'asl_reg'
    try:
        qc = _json(asl/'qc.json')
        missing = qc.get('missing', [])
        if qc.get('quantitative') is not True or qc.get('pass', True) is not True or missing:
            detail = '、'.join(map(str, missing)) if isinstance(missing, list) else str(missing)
            return unmeasured('ASL 定量未通过' + ('，缺少 '+detail if detail else '，未确认标记、背景抑制或 M0 校准'))
        units = qc.get('units', {})
        if units.get('cbf') != UNITS['cbf']:
            return unmeasured('CBF 单位与 mL/100g/min 不符')
        if _json(reg/'qc.json').get('pass') is not True:
            return unmeasured('ASL 到 T1 的配准未通过质控')
        refpath = asl/'cbf.nii.gz'
        ref = nb.load(refpath)
        if len(ref.shape) != 3 or not np.isfinite(ref.affine).all():
            raise ValueError('Invalid native ASL reference')
        mask = _mask(asl/'mask.nii.gz', ref) & _mask(reg/'valid_brain.nii.gz', ref)
        cbf = _image(refpath, ref)
        var = _image(asl/'cbf_var.nii.gz', ref)
        good = mask & np.isfinite(cbf) & np.isfinite(var) & (var > 0)
        if good.sum() < 10:
            return unmeasured('校准 CBF 和有效方差共同覆盖少于 10 个体素')
        matrix = np.loadtxt(reg/'t1_to_asl.mat')
        if (matrix.shape != (4, 4) or not np.isfinite(matrix).all() or
                np.linalg.det(matrix[:3, :3]) <= 0 or not np.allclose(matrix[3], (0, 0, 0, 1))):
            raise ValueError('Invalid T1 to native ASL matrix')
    except Exception as e:
        return unmeasured('ASL 定量或配准输入缺失或无效，'+str(e))
    maps = {'cbf': (cbf, var)}
    if any(m == 'att' for m, _ in todo.values()):
        try:
            if qc.get('estimated_ATT') is not True or len(set(qc.get('pld_s', [])) - {None}) < 2:
                raise ValueError('未独立估计 ATT，固定到达时间不作测量值')
            if units.get('att') != UNITS['att']:
                raise ValueError('ATT 单位与秒不符')
            maps['att'] = _image(asl/'att.nii.gz', ref), _image(asl/'att_var.nii.gz', ref)
        except Exception as e:
            for k, (m, _) in todo.items():
                if m == 'att':
                    result[k] = NAN, 'ATT 图或方差图缺失或无效，'+str(e)
    remaining = {k: pair for k, pair in todo.items() if k not in result}
    try:
        result.update(_official(asl/'basil/native_space', ref, mask, maps, matrix, remaining))
    except (OSError, ValueError, csv.Error, nb.filebasedimages.ImageFileError):
        # No compatible set of finished Oxford reports, derive from maps below.
        pass
    requested = {i for k, (_, i) in remaining.items() if k not in result}
    if not requested:
        return result
    try:
        tmp = out/'idp/tmp'
        tmp.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(prefix='asl_idp_', dir=tmp) as d:
            masks, errors = _regions(out, resources, refpath, Path(d), requested)
        for k, (measure, i) in remaining.items():
            if k in result:
                continue
            if i in errors or i not in masks:
                result[k] = NAN, f'{ROIS[i]} 分区不可用，'+errors.get(i, '无掩膜')
            else:
                result[k] = _stat(*maps[measure], good & masks[i], measure, i)
    except Exception as e:
        return unmeasured('ASL 区域统计失败，'+str(e))
    return result
