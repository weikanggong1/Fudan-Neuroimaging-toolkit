"""Repackage a completed HEAD visit with the FNIT directory vocabulary.

This is a filesystem and table adapter, not an invocation of either pipeline.
The optional comparison visit contributes only schema and file names. The source
visit remains authoritative, including its missing values and voxel grids.
"""
import argparse
import csv
import datetime
import hashlib
import json
import math
import os
import re
import shutil
import tempfile
import time
from collections import Counter, defaultdict
from pathlib import Path


HEADER = ['UKB field id', 'IDP name', 'Value']
VOXEL_HEADER = ('group', 'label', 'resolution_mm', 'shape', 'voxel_count_nonzero',
                'interpolation', 'source', 'file', 'sha256')
MRA = {'MRATOF': 'angio', 'MRASupport': 'desc-coverage_mask',
       'MRAVesselMask': 'desc-vessels_mask', 'MRAVesselScore': 'desc-vesselness_map'}
TOF_NAMES = {'brain_mask.nii.gz': 'desc-brain_mask.nii.gz',
             'vessel_mask.nii.gz': 'desc-vessels_mask.nii.gz',
             'vessel_score.nii.gz': 'desc-vesselness_map.nii.gz',
             'mra_to_t1.mat': 'tof_to_T1.mat', 'angio_to_T1.nii.gz': 'space-T1w_angio.nii.gz',
             'vessel_mask_to_T1.nii.gz': 'space-T1w_desc-vessels_mask.nii.gz',
             'coverage_to_T1.nii.gz': 'space-T1w_desc-coverage_mask.nii.gz',
             'vessel_score_to_T1.nii.gz': 'space-T1w_desc-vesselness_map.nii.gz'}
LABELS = {
    'anat': dict(T1w='T1w', T2w='T2w', FLAIR='FLAIR', Brain='desc-brain_mask',
                 FASTCSF='label-CSF_probseg', FASTGM='label-GM_probseg', FASTWM='label-WM_probseg',
                 FIRST='desc-FIRST_dseg', FAST='desc-FAST_dseg', FSaseg='desc-aseg_dseg',
                 FSaparcAseg='desc-aparc_dseg', FSaparcA2009sAseg='desc-a2009s_dseg',
                 FSaparcDKTAseg='desc-DKT_dseg', FSwmparc='desc-wmparc_dseg',
                 FSbrainMask='desc-FSbrain_mask'),
    'wmh': dict(WMH='desc-WMHmask_mask', BIANCA='desc-biancaprobability_probseg'),
    'regions': dict(FSthalamicNuclei='desc-thalamus_dseg', FSbrainstem='desc-brainstem_dseg',
                    FShippoAmygL='desc-hippoamygdalaleft_dseg', FShippoAmygR='desc-hippoamygdalaright_dseg'),
    'gre': dict(MagnitudeEcho1='echo-1_part-mag_MEGRE', MagnitudeRMS='desc-RMS_magnitude',
                SWI='desc-scanner_SWI', QSMvendor='desc-scanner_QSM', R2star='R2starmap',
                T2star='T2starmap', FitR2='desc-fitR2_statmap', T2starFit='desc-valid_mask',
                GREcoverage='desc-coverage_mask'),
    'qsm': dict(QSM='desc-CSFreferenced_QSM', QSMcoverage='desc-QSMcoverage_mask'),
    'perf': dict(ASLCoverage='registrationSupport', ASLVendorCBF='scannerCBF'),
    'func': dict(AROMA='task-rest_desc-AROMA_bold', BOLDcoverage='task-rest_desc-brain_mask',
                 MeanBOLD='task-rest_desc-mean_map', StdBOLD='task-rest_desc-std_map',
                 tSNR='task-rest_desc-tSNR_map'),
    'dwi': dict(dwiMask='desc-brain_mask', dwiTensorValid='desc-tensorValid_mask',
                dwiB0='desc-eddy_b0', dwiEddy='desc-eddy_dwi'),
    'tbss': dict(tbssSkeleton='desc-skeleton_mask'),
    'mra': MRA,
}


def require(ok, msg):
    if not ok:
        raise ValueError(str(msg))


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(2**20), b''):
            h.update(chunk)
    return h.hexdigest()


def read(path):
    require(path.is_file() and not path.is_symlink(), path)
    return json.loads(path.read_text(encoding='utf-8-sig'))


def new_file(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    require(not path.exists() and not path.is_symlink(), 'Duplicate output ' + str(path))
    return path


def write(path, data):
    new_file(path).write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False)
                              + '\n', encoding='utf-8')


def table(path, rows, delimiter=','):
    with new_file(path).open('x', encoding='utf-8-sig' if delimiter == ',' else 'utf-8',
                             newline='') as fp:
        csv.writer(fp, delimiter=delimiter, lineterminator='\n').writerows(rows)


def records(path):
    with path.open(encoding='utf-8-sig', newline='') as fp:
        return list(csv.DictReader(fp, delimiter='\t'))


def relative(name):
    require(name and not Path(name).is_absolute() and '..' not in Path(name).parts and
            not any(c in name for c in '\n\r\t\\:'), 'Unsafe relative path')
    return name


def safe(root, name):
    p = root / relative(name)
    require(root in p.resolve().parents and p.is_file(), 'Missing or external file ' + name)
    return p


def label_for(key, asl):
    """Return the output group, manifest label and filename suffix."""
    if key == 'ASLReference':
        label = 'M0' if asl.get('reference_type') == 'M0' else 'ASLReference'
        return 'perf', label, 'desc-' + label + '_map'
    if key.startswith('ASLDeltaM'):
        delays = asl.get('labels_by_delay', [])
        match = next((d for d in delays if d.get('label') == key), None)
        require(match is not None, 'Unbound ASL delay')
        label = 'meanDeltaM' if len(delays) == 1 else 'deltaMPLD%dms' % round(match['pld_s'] * 1000)
        return 'perf', label, 'desc-' + label + '_map'
    for group, labels in LABELS.items():
        if key in labels:
            label = labels[key]
            if group == 'perf':
                return group, label, 'desc-' + label + ('_mask' if key == 'ASLCoverage' else '_map')
            return group, label, label
    if re.fullmatch('autoPtx[A-Z]+', key):
        group, label = 'tracts', 'tract-' + key[7:].lower() + '_probmap'
    elif re.fullmatch('tbssSkeleton[A-Z0-9]+', key):
        group, label = 'tbss', 'desc-skeleton_' + key[len('tbssSkeleton'):] + 'map'
    elif re.fullmatch('(dwi|noddi)[A-Z0-9]+', key):
        group = 'dwi'
        label = 'model-NODDI_' + key[5:] + 'map' if key.startswith('noddi') else 'model-dti_' + key[3:] + 'map'
    else:
        raise ValueError('No vetted map correspondence for ' + key)
    return group, label, label


def copy_independent(src, dst, expected=None):
    """Never hard-link mutable delivery files back into a frozen visit."""
    signature = src.stat()
    digest = sha(src)
    require(expected is None or digest == expected, 'Source checksum mismatch ' + src.name)
    shutil.copyfile(src, new_file(dst))
    require(sha(dst) == digest and src.stat().st_mtime_ns == signature.st_mtime_ns,
            'Copy does not match source ' + src.name)
    return digest


def network_key(name):
    m = re.search(r'\[(volume|surface), (edge|node) \d+,', name)
    dim = re.search(r'dimension (\d+)', name)
    require(m and dim, 'Unrecognized node or edge name')
    method = 'AMP' if m[2] == 'node' else ('partial FC' if 'partial' in name.lower() else 'FC')
    return f'{m[1]}_d{dim[1]}_{method}'


def tables(source, out, subject, session):
    start = time.monotonic()
    old = source/'idp'
    dst = out/'idp'
    coverage, audit = read(old/'coverage.json'), read(old/'audit.json')
    filename = f'{subject}_{session}_desc-UKB_idp.csv'
    require((coverage['subject'], coverage['session'], coverage['table']) == (subject, session, filename),
            'IDP visit mismatch')
    require(not coverage.get('errors') and coverage['sha256'] == sha(safe(old, filename)), 'Invalid IDP source')
    with (old/filename).open(encoding='utf-8-sig', newline='') as fp:
        rows = list(csv.reader(fp))
    require(rows.pop(0) == HEADER and len(rows) == coverage['schema'] == 8890, 'IDP schema')
    require(len({(k, name) for k, name, value in rows}) == len(rows), 'Duplicate field/name key')
    require([k for k, _, _ in rows[:len(audit)]] == list(audit) and len(audit) == 2299,
            'Scalar audit order or count mismatch')
    missing = [['UKB field id', 'IDP name', 'Group', 'Reason']]
    nets, groups, sources = defaultdict(Counter), defaultdict(Counter), defaultdict(dict)
    expanded = defaultdict(list)
    for key, name, val in rows:
        ok = math.isfinite(float(val))
        require(ok or val == 'nan', 'Nonstandard missing value')
        if key in audit:
            a = audit[key]
            require(a['available'] == ok, 'Availability mismatch for ' + key)
            group, why = a['group'], a['method_or_reason']
            groups[group]['available' if ok else 'missing'] += 1
            owner = {'ASL': 'perf', 'SWI_QSM': 'gre', 'rest_volume': 'func', 'rest_surface': 'func',
                     'dMRI': 'dwi', 'TBSS': 'dwi', 'AutoPtx': 'dwi'}.get(group, 'anat')
            a['source'] = owner if ok else None
            if ok:
                sources[owner][key] = float(val)
        else:
            group, why = 'rfMRI', 'Network input unavailable in the source visit'
            nets[network_key(name)]['available' if ok else 'missing'] += 1
            expanded[key].append((name, val))
        if not ok:
            missing.append([key, name, group, why])
    require(len(expanded) == 12 and len(missing) - 1 == coverage['missing'], 'Network or missing count mismatch')
    table(dst/filename, [HEADER, *rows])
    table(dst/'missing.csv', missing)
    write(dst/'audit.json', audit)
    hashes = {}
    for group, values in sources.items():
        file = out/group/'idps.json'
        write(file, values)
        hashes[group] = sha(file)
    bulk, networks = read(old/'networks.json'), {}
    for fid, entries in expanded.items():
        rel = bulk.get(fid, {}).get('path')
        if not rel:
            require(all(v == 'nan' for _, v in entries), 'Missing source network')
            continue
        file = safe(old, rel)
        require(file.parent == old/'func_bulk' and file.name.startswith(fid + '_') and
                file.suffix == '.tsv', 'Incorrect network file')
        with file.open(encoding='utf-8-sig', newline='') as fp:
            data = list(csv.reader(fp, delimiter='\t'))
        require(len(data) == len(entries)+1, 'Wrong network row count')
        for r, (name, val) in zip(data[1:], entries):
            col = 1 if 'amplitude' in data[0] else 2
            require(re.findall(r'IC(\d+)', name) == r[:col] and float(val) == float(r[col]),
                    'Network key or value mismatch in ' + file.name)
        path = 'func/networks/' + file.with_suffix('.csv').name
        table(out/path, data)
        networks[fid] = path
    write(dst/'networks.json', networks)
    nscalar = sum(len(v) for v in sources.values())
    nnet = sum(v['available'] for v in nets.values())
    require(nscalar+nnet == coverage['available'] == len(rows)-len(missing)+1, 'Count mismatch')
    meta = dict(subject=subject, session=session, table=filename, schema=len(rows),
                available=nscalar+nnet, scalar_count=len(audit), scalar_available=nscalar,
                missing=len(missing)-1, network_rows=len(rows)-len(audit), network_available=nnet,
                by_network=nets, by_group=groups, sha256=sha(dst/filename),
                fields_sha256=coverage['fields_sha256'], sources=hashes, extra_sources={},
                warning='HEAD original software. IDP values and missingness are unchanged. See audit.json.')
    if coverage.get('QSMUnits')=='ppb':
        require(any(entry.get('units')=='ppb' and entry.get('available') for entry in audit.values()),
                'Missing QSM unit evidence in IDP audit')
        meta['QSMUnits']='ppb'
    write(dst/'coverage.json', meta)
    write(dst/'export_time.json', {'seconds': time.monotonic()-start, 'operation': 'layout conversion'})
    return meta, rows


def voxel_maps(src, out, prefix, extra):
    """Keep the original compressed image bytes. Check grid, shape and checksum."""
    import nibabel as nb
    import numpy as np
    roots = [src] if extra is None or extra == src else [src, extra]
    index = []
    for root in roots:
        tab = root/'mni/voxelwise.tsv'
        if root == src:
            rows = records(tab) if tab.is_file() else []
        else:
            rows = read(root/'mni/mra/manifest.json')['files']
        if root != src:
            require({r['label'] for r in rows} == set(MRA), 'Incomplete MRA supplement')
        asl_info = root/'mni/asl/manifest.json'
        asl = read(asl_info)['qc'] if asl_info.exists() else {}
        for item in rows:
            # FNIT exposes axial diffusivity as L1. Collapse only byte-identical aliases.
            alias={'dwiAD':'dwiL1','tbssSkeletonAD':'tbssSkeletonL1'}.get(item['label'])
            if alias and any(x['label']==alias and x['sha256']==item['sha256'] for x in rows):
                require(sha(safe(root,'mni/'+relative(item['relative_path'])))==item['sha256'],
                        'Changed axial diffusivity alias')
                continue
            rel = relative(item['relative_path'])
            require(root==src or rel.startswith('mra/'), 'Non-MRA supplement')
            file = safe(root, 'mni/' + rel)
            require(file.name.startswith(prefix + '_') and file.name.endswith('.nii.gz'), 'Map visit mismatch')
            group, key, suffix = label_for(item['label'], asl)
            mm = 2 if group in ('dwi', 'tracts', 'tbss', 'func') else 1
            img = nb.load(file)
            shape = 'x'.join(map(str, img.shape))
            affine = [[-mm,0,0,90],[0,mm,0,-126],[0,0,mm,-72],[0,0,0,1]]
            require(int(item['resolution_mm']) == mm and shape == item['shape'] and
                    img.shape[:3] == tuple(x//mm for x in (182,218,182)) and
                    np.allclose(img.affine, affine, atol=1e-4, rtol=0) and
                    np.allclose(img.header.get_zooms()[:3], mm), 'Unexpected MNI grid: ' + rel)
            dst = f'mni/{group}/{prefix}_space-MNI152_res-{mm}_{suffix}.nii.gz'
            h = copy_independent(file, out/dst, item['sha256'])
            meta = read(file.with_name(file.name[:-7] + '.json'))
            source = meta['Source']
            if group == 'mra':
                leaf = Path(source).name
                source = 'TOF acquisition support' if leaf=='coverage.nii.gz' else 'mra/' + TOF_NAMES.get(leaf, leaf)
            row = dict(group=group, label=key, resolution_mm=mm, shape=shape,
                       voxel_count_nonzero=int(meta['nonzero']), interpolation=meta['Interpolation'],
                       source=source, file=dst, sha256=h)
            side=dict(row=row, sha256=h, description=meta['Interpolation'],
                      affine=img.affine.tolist(), original=meta, original_file='mni/'+rel)
            if item['label']=='AROMA':
                volume_qc=read(root/'func/qc.json')
                binding=volume_qc.get('nuisance')
                if volume_qc.get('sdc')=='none':
                    require(meta.get('sdc')=='none' and meta.get('sdc_applied') is False,
                            'Missing no-SDC metadata in MNI BOLD')
                    side.update(sdc='none',sdc_applied=False)
                require(binding and meta.get('NuisanceRegression')==binding,
                        'Regenerate BOLD with WM, CSF and motion regression before packaging')
                side.update(nuisance=binding,description=meta.get('Note','Regressed BOLD'))
            if item['label'] in ('QSM','QSMvendor') and meta.get('Units')=='ppb':
                require(meta.get('ImageSHA256')==h and meta.get('PhysicalUnitsConfirmed') is True
                        and meta.get('SignInverted') is False,'Unverified QSM units')
                side.update(Units='ppb',ImageSHA256=h,UnitsConfirmed=True,PhysicalPolarityConfirmed=False,
                            SignInverted=False,CSFReferenced=item['label']=='QSM',UnitSource=meta['UnitSource'])
                if item['label']=='QSM':
                    side.update(CSFReferenceValue=meta['CSFReferenceValue'],CSFReferenceUnits='ppb')
            write(out/(dst[:-7]+'.json'),side)
            index.append(row)
    if extra:
        require(sum(r['group']=='mra' for r in index) == len(MRA), 'Missing MRA maps')
        qc=read(extra/'mra/qc.json') if (extra/'mra/qc.json').is_file() else {}
        inputs=dict(qc.get('inputs',{}))
        if qc:
            inputs.update(tof=qc['source_sha256'],t1=qc['t1_sha256'],mask=qc['t1_mask_sha256'],
                          field=sha(src/'mni/transforms/anat/T1_to_MNI_warp.nii.gz'))
        write(out/'mni/mra/manifest.json',dict(files=[r for r in index if r['group']=='mra'],
              inputs=inputs,
              method='Original HEAD software. Coverage represents the acquired TOF slab.',
              original_qc=read(extra/'mni/mra/manifest.json')['qc']))
    index.sort(key=lambda r: (r['group'],r['label']))
    return index


def add_supplements(src, out, folder, rows):
    """Verify and import separately calculated products. Never read any peer image."""
    import nibabel as nb
    import numpy as np
    prefix=src.parent.name+'_'+src.name
    require(folder.parts[-2:]==src.parts[-2:], 'Different supplemental visit')
    binding=sha(src/'mni/finalized.json')
    manifests=sorted(folder.glob('*/complete.json'))
    require(manifests,'No completed map supplements')
    for file in manifests:
        group=read(file)
        require(group['receipt']==binding and group['source']==prefix and
                group['task']==file.parent.name,'Wrong original visit')
        for rel,h in group['files'].items():
            require('prearoma' not in rel.lower(),'Only regressed MNI time series may be exported')
            require(Path(relative(rel)).parts[0] in {'anat','perf','dwi','mni'},'Supplement folder')
            require(rel.endswith(('.nii.gz','.json','.tsv')) or rel=='perf/asl_signal_regions.csv',
                    'Supplement extension')
            copy_independent(safe(file.parent,rel),out/rel,h)
        for r in group['rows']:
            name=r['file']
            require(name.startswith('mni/'+r['group']+'/') and group['files'][name]==r['sha256'],
                    'Unbound supplement map')
            im=nb.load(out/name)
            mm=2 if r['group'] in ('dwi','func') else 1
            expected=np.diag([-mm,mm,mm,1]);expected[:3,3]=[90,-126,-72]
            require(r['resolution_mm']==mm and im.shape[:3]==tuple(v//mm for v in (182,218,182)) and
                    r['shape']=='x'.join(map(str,im.shape)) and np.allclose(im.affine,expected,atol=1e-4),
                    'Supplement grid mismatch')
            rows.append(r)
        write(out/'validation/supplements'/file.parent.name/'complete.json',group)
    require(len(rows)==len({r['file'] for r in rows}),'Duplicate map')


def overview(out, index):
    """Draw actual MNI slices at the same world coordinates in both grids."""
    if not index:
        return
    import nibabel as nb
    import numpy as np
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    by_key = {(r['group'],r['label']):r for r in index}
    def load(group, key):
        row = by_key.get((group,key))
        if row:
            return nb.load(out/row['file']).get_fdata(dtype=np.float32)
    mask=load('anat','desc-brain_mask')
    qsm_title='QSM / CSF'
    qsm=by_key.get(('qsm','desc-CSFreferenced_QSM'))
    if qsm and read(out/(qsm['file'][:-7]+'.json')).get('Units')=='ppb':
        qsm_title+=' (ppb)'
    columns=[('anat','T1w','T1w'),('anat','T2w','T2w'),('anat','FLAIR','FLAIR + WMH'),
             ('dwi','model-dti_FAmap','FA'),('dwi','model-dti_MDmap','MD'),
             ('dwi','model-NODDI_ICVFmap','ICVF'),('gre','desc-scanner_SWI','SWI'),
             ('gre','R2starmap','R2*'),('qsm','desc-CSFreferenced_QSM',qsm_title),
             ('func','task-rest_desc-mean_map','BOLD mean'),('func','task-rest_desc-tSNR_map','BOLD tSNR'),
             ('perf','meanDeltaM','ASL difference'),('mra','angio','TOF + vessels')]
    available=[c for c in columns if c[:2] in by_key]
    if not available:return
    bg='#0b1726'
    fig=Figure(figsize=(2.9*5,2.83*len(available)+1),facecolor=bg)
    FigureCanvasAgg(fig)
    slices=[-14,0,14,28,42]
    grid=fig.subplots(len(available),5,squeeze=False)
    fig.subplots_adjust(left=.02,right=.98,bottom=.012,top=1-.81/fig.get_figheight(),wspace=.014,hspace=.17)
    fig.suptitle('HEAD    /    '+out.parent.parent.name+'    /    '+out.name+
                 '       MNI152     '+ '    '.join(f'z {s:+d}' for s in slices)+' mm     L = image left',
                 y=1-.18/fig.get_figheight(),fontsize=13,color='#b6f3ec')
    for axes,(g,k,title) in zip(grid,available):
        arr=load(g,k)
        mm=int(by_key[g,k]['resolution_mm'])
        valid=np.isfinite(arr)&(arr!=0)
        if mask is not None:valid&=mask[::mm,::mm,::mm]>.5
        arr[~valid]=0
        lo,hi=np.percentile(arr[valid],[1,97 if k=='R2starmap' else 99.6]) if valid.any() else (0,1)
        cmap='gray'
        if g in ('qsm','perf'):
            hi=max(abs(lo),abs(hi),1e-8)
            lo,cmap=-hi,'coolwarm'
        else:lo=0
        overlay=load('wmh','desc-WMHmask_mask') if k=='FLAIR' else load('mra','desc-vessels_mask') if g=='mra' else None
        for j,(ax,z) in enumerate(zip(axes,slices)):
            i=(z+72)//mm
            slab=slice(i-6,i+7) if g=='mra' else i
            def section(a):
                b=a[::-1,:,slab]
                return (b.max(2) if b.ndim==3 else b).T
            ax.set_axis_off()
            ax.imshow(np.ma.masked_where(section(valid)==0,section(arr)),origin='lower',
                      vmin=lo,vmax=max(hi,1e-8),cmap=cmap,interpolation='nearest')
            if overlay is not None:
                color=np.array([1,.4,.05]) if k=='FLAIR' else np.array([.05,1,.76])
                rgba=np.zeros((*section(arr).shape,4),dtype=np.float32)
                rgba[...,:3]=color
                rgba[...,3]=.82*(section(overlay)>.5)
                ax.imshow(rgba,origin='lower',interpolation='nearest')
            if j==0:ax.set_title(title,fontsize=11,loc='left',color='#eefaff',pad=2)
        del arr
    fig.savefig(out/'qc/01_multimodal.png',dpi=130,facecolor=bg)
    fig.clear()
    perf_keys=[k for g,k in by_key if g=='perf' and (k.startswith('deltaMPLD') or k in
               ('meanDeltaM','scannerCBF','conditionalATT','conditionalReliable'))]
    if not perf_keys:return
    perf_keys.sort(key=lambda k:int(k[9:-2]) if k.startswith('deltaMPLD') else 99999)
    fig=Figure(figsize=(14,2.75*len(perf_keys)+1),facecolor=bg)
    FigureCanvasAgg(fig)
    grid=fig.subplots(len(perf_keys),5,squeeze=False)
    fig.subplots_adjust(left=.02,right=.98,bottom=.02,top=1-.85/fig.get_figheight(),wspace=.015,hspace=.2)
    fig.suptitle('ASL     /     MNI152     /     signal differences and available maps     /     independent scales',
                 color='#b6f3ec',fontsize=13,y=1-.15/fig.get_figheight())
    for axes,key in zip(grid,perf_keys):
        arr=load('perf',key)
        valid=np.isfinite(arr)&(arr!=0)
        if mask is not None:valid&=mask>.5
        hi=max(float(np.percentile(np.abs(arr[valid]),98)),1e-8) if valid.any() else 1
        signed='delta' in key.lower()
        for j,(ax,z) in enumerate(zip(axes,slices)):
            a=arr[::-1,:,z+72].T
            ax.set_axis_off()
            ax.imshow(np.ma.masked_where(~valid[::-1,:,z+72].T,a),origin='lower',interpolation='nearest',
                      cmap='coolwarm' if signed else 'viridis',vmin=-hi if signed else 0,vmax=hi)
            if not j:ax.set_title(key,loc='left',fontsize=11,color='#eefaff',pad=2)
    fig.savefig(out/'qc/05_asl.png',dpi=130,facecolor=bg)
    fig.clear()


def qc_index(out,index):
    """Create a portable QC gallery inside this visit."""
    import html
    (out/'qc').mkdir()
    overview(out,index)
    aliases={'mip.png':'02_tof.png','struct_anat.png':'03_wmh.png','regional_medians.png':'04_qsm.png',
             'asl_qc.png':'06_asl_registration.png','bold_registration.png':'07_bold.png','struct_surface.png':'08_surface.png',
             'mra_qc.png':'09_tof_validation.png','mni_mra_qc.png':'10_tof_mni.png',
             'bold_temporal.png':'11_bold_temporal.png','bold_registration_detail.png':'12_bold_detail.png',
             'dwi_qc.png':'13_dwi.png','mni_alignment.png':'14_mni.png'}
    for png in sorted((out/'comparison').glob('*.png')):
        copy_independent(png,out/'qc'/aliases.get(png.name,png.name))
    items=[]
    files=[]
    for png in sorted((out/'qc').glob('*.png')):
        from PIL import Image
        with Image.open(png) as photo:
            require(photo.format=='PNG','Bad QC PNG')
            width,height=photo.size
            photo.verify()
        files.append(dict(file=png.name,width=width,height=height,sha256=sha(png)))
        name=html.escape(png.name,quote=True)
        items.append(f'<figure><figcaption>{name}</figcaption><a href="{name}"><img loading="lazy" src="{name}" alt="{name}"></a></figure>')
    if not items:return 0
    write(out/'qc/manifest.json',dict(files=files))
    (out/'qc/index.html').write_text(
        '<!doctype html><html lang="zh"><meta charset="utf-8"><title>HEAD · QC</title>'
        '<style>body{font:16px system-ui;background:#101d2b;color:#eef5ff;margin:auto;max-width:1050px}figure{margin:24px 0}img{width:100%}figcaption{padding:12px;color:#80ddce}</style>'
        '<h1>HEAD · '+html.escape(out.parent.parent.name)+' · '+html.escape(out.name)+'</h1>'
        '<p>点击查看原始分辨率。总览由左至右为 MNI 轴位切片，图像左侧为解剖左侧。橙色表示白质高信号，绿色表示血管候选。各行独立调节窗宽。</p>'+''.join(items)+'</html>',encoding='utf8')
    (out/'comparison/index.html').write_text('<meta charset="utf-8"><meta http-equiv="refresh" content="0;url=../qc/index.html"><a href="../qc/index.html">查看质控图</a>',encoding='utf8')
    return len(items)


# Only anatomically equivalent products share a name. Source-specific native
# outputs stay in their modality folder, outside the shared voxel index.
NATIVE = {
    'bianca/WMH_mask': 'anat/WMH_mask',
    'bianca/bianca_probability': 'anat/bianca_probability',
    'bianca/T1_unbiased_bianca_mask': 'anat/T1_bianca_mask',
    'bianca/T1_unbiased_ventmask': 'anat/T1_ventmask',
    'bianca/pwmh_dwmh_output/deepwm_map_10mm': 'anat/WMH_deep',
    'bianca/pwmh_dwmh_output/perivent_map_10mm': 'anat/WMH_periventricular',
    'dwi/b0pair': 'dwi/topup/B0_AP_PA', 'dwi/topup_hz': 'dwi/topup/fieldmap_fout',
    'dwi/topup_corrected': 'dwi/topup/fieldmap_iout', 'dwi/topup_fieldcoef': 'dwi/topup/fieldmap_out_fieldcoef',
    'dwi/eddy': 'dwi/eddy/data', 'dwi/b0_corrected': 'dwi/eddy/b0_corrected',
    'dwi/brain_mask': 'dwi/eddy/nodif_brain_mask',
    'dwi/tensor': 'dwi/native/data_1_shell', 'tbss/fa': 'dwi/registration/dti_FA_preprocessed',
    'asl/reference': 'perf/ASL_ref', 'asl/mask': 'perf/brain_mask',
    'asl/m0_aligned': 'perf/M0_aligned', 'asl/motion': 'perf/asl_mc',
    'asl/vendor_cbf': 'perf/vendor', 'asl/deltam_sd': 'perf/pld_sd',
    'asl_reg/valid_brain': 'perf/registration_valid_mask',
    'asl_reg/valid_brain_to_T1': 'perf/registration_valid_mask_to_T1',
    'gre_reg/QSMcsf': 'gre/QSM_csf', 'gre_reg/QSMcsf_to_T1': 'gre/QSM_csf_to_T1',
    'gre_reg/QSMcsfCoverage': 'gre/QSM_support_mask',
    'gre_reg/mag_brain': 'gre/magnitude_brain',
    'mni/transforms/tbss/FA_to_MNI_warp': 'mni/transforms/dwi/registration/dti_FA_to_MNI_warp',
}
EXACT = {
    'gre_reg/QSMcsf.json':'gre/QSM_csf.json',
    'gre_reg/QSMcsf_to_T1.json':'gre/QSM_csf_to_T1.json',
    'bianca/wmh_volume.tsv': 'anat/wmh_volume.tsv',
    'dwi/index.txt': 'dwi/eddy/eddy_index.txt', 'dwi/acqparams.txt': 'dwi/topup/acqparams.txt',
    'dwi/topup_movpar.txt': 'dwi/topup/fieldmap_out_movpar.txt',
    'dwi/T1_to_b0.mat': 'dwi/bip_mask/T1_to_b0.mat', 'dwi/b0_to_T1.mat': 'dwi/bip_mask/b0_to_T1.mat',
    'dwi/inputs.json': 'dwi/source.json', 'func/qc.json': 'func/volume_qc.json',
    'asl/m0_to_asl.mat': 'perf/M0_to_ASL.mat', 'asl/qc.json': 'perf/sources.json',
    'asl_reg/qc.json': 'perf/registration_qc.json', 'asl_reg/asl_to_t1.mat': 'perf/ASL_to_T1.mat',
    'asl_reg/t1_to_asl.mat': 'perf/T1_to_ASL.mat', 'gre_reg/qc.json': 'gre/regions_qc.json',
    'gre_reg/gre_qc.png': 'comparison/gre_qc.png',
    'mni/work/surface/rest.91k.dtseries.nii': 'mni/func/surface/rest.91k.dtseries.nii',
    'mni/transforms/tbss/FA_to_MNI.mat': 'mni/transforms/dwi/registration/dti_FA_to_MNI_affine.mat',
}
EXACT.update({k+'.nii.gz': v+'.nii.gz' for k, v in NATIVE.items()})
EXACT.update({'dwi/tensor.'+k: 'dwi/native/data_1_shell.'+k for k in ('bval','bvec')})


def native_route(rel, prefix, run_name, multi):
    p = Path(rel)
    group, name = p.parts[0], p.name
    # A live tree contains bare group directories, unlike flat ZIP member lists.
    if len(p.parts) < 2 or any(k.startswith('.') for k in p.parts):
        return None
    if rel in EXACT:
        return EXACT[rel]
    if rel.startswith('mni/transforms/anat/'):
        return rel
    if rel.startswith('mni/transforms/tbss/'):
        return 'mni/transforms/dwi/registration/'+name
    if group == 'anat':
        if len(p.parts)==2:
            return rel if not name.endswith(('.log','.bak')) else None
        if p.parts[1]=='fast' and name.startswith('T1_brain_'):
            return 'anat/'+name
        if p.parts[1]=='first' and (name.endswith('.vtk') or name=='T1_first_all_fast_firstseg.nii.gz'):
            return rel
    if rel.startswith('subjects/'+prefix+'/'):
        if p.parts[2] in ('mri','surf','stats','label') and not name.endswith(('.log','.bak','~')):
            return 'anat/recon/' + Path(*p.parts[2:]).as_posix()
    if rel.startswith('fs_extra/subjects/'+prefix+'/mri/'):
        if name.endswith('.txt') and 'Volumes' in name or 'volumes.txt' in name:
            return 'validation/volumes/'+name
        if name.startswith(('ThalamicNuclei','brainstemSsLabels','lh.hippoAmygLabels','rh.hippoAmygLabels')):
            return 'anat/subregions/original/'+name
    if group=='dwi':
        if name.startswith('dti_'):
            return 'dwi/native/'+name
        if name.startswith('eddy.eddy_') and not name.endswith(('.nii.gz','command_txt','all_input_parameters')):
            return 'dwi/eddy/data.'+name[5:]
        if name in ('topup_ref.nii.gz','main_jac.nii.gz','reverse_jac.nii.gz'):
            return 'dwi/topup/'+name
        if name in ('T1_mask_dil.nii.gz','T1_mask_b0.nii.gz','b0_to_T1.nii.gz'):
            return 'dwi/bip_mask/'+name
        if name in ('model.bvec','rotated.bvec','shells.bval','bvals','bvecs'):
            return 'dwi/native/'+name
    if group=='noddi' and len(p.parts)==2 and name in ('ISOVF.nii.gz','ICVF.nii.gz','OD.nii.gz','RMSE.nii.gz'):
        return 'dwi/native/NODDI_'+name
    if rel.startswith('bedpost/input.bedpostX/') and len(p.parts)==3 and name.endswith('.nii.gz'):
        return 'dwi/bedpostX/'+name
    if group=='autoptx' and name=='status.json' and len(p.parts)==3:
        return 'dwi/autoPtx/'+p.parts[1]+'/track.done.json'
    if group=='autoptx' and name in ('tracts.tsv','summary.json'):
        return 'dwi/autoPtx/'+name
    if group=='gre' or group=='gre_reg':
        if len(p.parts)==2 and name.endswith(('.mat','.nii.gz','.json')) and name!='csf_reference.json':
            return 'gre/'+name
    if group in ('asl','asl_reg') and len(p.parts)==2:
        if name.startswith('deltam') and multi:
            return 'perf/'+name.replace('deltam','pld_means')
        if name.endswith(('.mat','.nii.gz','.par')):
            return 'perf/'+name
    if group=='func':
        if len(p.parts)==2:
            return rel
        if p.parts[1]!=run_name:
            return None
        if len(p.parts)==3 and name in ('scaled.nii.gz','func2t1.nii.gz','t12func.mat','realigned.nii.gz'):
            return 'func/'+name
        if name=='intensity_scaling.json':
            return 'func/feat_scaling.json'
        if name in ('classified_motion_ICs.txt','feature_scores.txt'):
            return 'func/ica/'+name
    if group=='surface':
        return 'func/'+rel
    if rel.startswith('idp/func_bulk/') and name.endswith(('_timeseries.tsv','_metadata.json')):
        return 'func/networks/'+name
    return None


def write_asl(src, out, delays):
    """Separate delay volumes without resampling or inventing calibration."""
    import nibabel as nb
    import numpy as np
    for suffix in ('','_to_T1'):
        p=out/('perf/pld_means'+suffix+'.nii.gz')
        if not p.exists():
            continue
        im=nb.load(p)
        a=np.asanyarray(im.dataobj)
        require(a.ndim==4 and a.shape[3]==len(delays),'Delay axis mismatch')
        for row in delays:
            i=int(row['source_volume_index'])
            require(0<=i<a.shape[3],'Delay index invalid')
            label='deltam_%dms'%round(1000*row['pld_s'])
            dst=new_file(p.parent/(label+suffix+'.nii.gz'))
            sub=nb.Nifti1Image(a[...,i],im.affine,im.header.copy())
            sub.set_data_dtype(a.dtype)
            nb.save(sub,dst)
            require(np.array_equal(np.asanyarray(nb.load(dst).dataobj),a[...,i]),'Delay readback')
    if (src/'asl/pairs.tsv').is_file():
        with (src/'asl/pairs.tsv').open(encoding='utf-8-sig') as fp:
            table(out/'perf/pairs.csv',csv.reader(fp,delimiter='\t'))


def write_native(src, out, prefix, supplemental, qc, rows, compact=False):
    import nibabel as nb
    import numpy as np
    run_name=read(src/'func/qc.json').get('work_dir') if (src/'func/qc.json').exists() else None
    meta=src/'mni/asl/manifest.json'
    delays=read(meta)['qc'].get('labels_by_delay',[]) if meta.exists() else []
    report=[]
    def publish(root, rel, path, expected=None):
        f=safe(root,rel)
        check=copy_independent(f,out/relative(path),expected)
        report.append([rel,path,check])
    for file in sorted(src.rglob('*')):
        rel=file.relative_to(src).as_posix()
        path=native_route(rel,prefix,run_name,len(delays)>1)
        if not path or not file.is_file():
            continue
        if path.endswith(('.nii','.nii.gz')) and not path.startswith('mni/'):
            im=nb.load(safe(src,rel))
            require('mni' not in file.name.lower() and im.shape[:3] not in ((91,109,91),(182,218,182))
                    and not file.name.endswith('.dtseries.nii'),'Unexpected MNI image '+rel)
        publish(src,rel,path)
    if (src/'surface/qc.json').is_file():
        publish(src,'surface/qc.json','func/surface_qc.json')
    if (src/'asl').is_dir():
        write_asl(src,out,delays)
    # Preserve native subregion indices, even when IDs differ between engines.
    for f in sorted((out/'anat/subregions/original').glob('*.FSvoxelSpace.mgz')):
        region=None
        if f.name.startswith('ThalamicNuclei.'):
            region='thalamus'
        elif f.name.startswith('brainstemSsLabels.'):
            region='brainstem'
        elif re.fullmatch(r'[lr]h\.hippoAmygLabels-[^.]+\.v\d+\.FSvoxelSpace\.mgz',f.name):
            region='hippo-amygdala-'+('left' if f.name.startswith('lh.') else 'right')
        if region:
            im=nb.load(f)
            x=np.asarray(im.dataobj)
            dest=new_file(out/'anat/subregions'/region/'subregions_native.nii.gz')
            nb.save(nb.Nifti1Image(x,im.affine),dest)
            require(np.array_equal(nb.load(dest).dataobj,x),'Subregion conversion')
    csf=src/'gre_reg/csf_reference.json'
    if csf.is_file():
        ref=read(csf)
        if ref.get('units')=='ppb':
            proof=read(out/'gre/QSM_vendor.json')
            require(ref.get('physical_units_confirmed') is True and proof.get('Units')=='ppb'
                    and proof.get('UnitsConfirmed') is True
                    and ref['source_sha256']['QSM_vendor.json']==sha(out/'gre/QSM_vendor.json')
                    and ref['source_sha256']['QSM_vendor.nii.gz']==proof['ImageSHA256']==sha(out/'gre/QSM_vendor.nii.gz'),
                    'CSF source or ppb provenance changed')
            for stem in ('QSM_csf','QSM_csf_to_T1'):
                side=read(out/'gre'/(stem+'.json'))
                require(side.get('Units')=='ppb' and side.get('CSFReferenceValue')==ref['reference_value']
                        and side.get('ImageSHA256')==sha(out/'gre'/(stem+'.nii.gz')),
                        'CSF ppb image or sidecar mismatch')
        ref.update(offset=ref['reference_value'],reference_voxels=ref['voxel_count'],
                   fields={k:dict(after=float(v)) for k,n,v in rows
                           if n.startswith('Median magnetic susceptibility') and v!='nan'})
        write(out/'gre/qsm_reference.json',ref)
    if supplemental:
        folder=supplemental/'mra'
        q=read(folder/'qc.json')
        require(q.get('pass') is True,'Unverified MRA')
        for name,field in [('T1.nii.gz','t1_sha256'),('T1_mask.nii.gz','t1_mask_sha256')]:
            require(sha(src/'anat'/name)==q[field],'MRA T1 mismatch')
        receipt=supplemental/'logs/mra.done.json'
        rec=read(receipt)
        hashes=rec['files']
        require(rec.get('step')=='mra' and rec.get('checked')=='mra/qc.json' and hashes,
                'MRA completion missing')
        manifest=read(supplemental/'mni/mra/manifest.json')
        require(manifest['receipt']==sha(receipt),'Stale MRA maps')
        if 'warp_sha256' in rec:
            require(sha(src/'mni/transforms/anat/T1_to_MNI_warp.nii.gz')==rec['warp_sha256'],
                    'MRA T1 deformation mismatch')
        for name in set(hashes)|{'angio.nii.gz','brain_mask.nii.gz','vessel_mask.nii.gz','vessel_score.nii.gz',
                                'vessel_skeleton.nii.gz','mra_to_t1.mat','t1_to_mra.mat','qc.json','metrics.json',
                                'mra_qc.png','angio_to_T1.nii.gz','vessel_mask_to_T1.nii.gz'}:
            require(Path(name).name==name,'MRA receipt path')
            if name=='qc.json':
                publish(supplemental,'mra/'+name,'validation/mra_original_qc.json',hashes.get(name))
                write(out/'mra/qc.json',dict(q,inputs=read(out/'mni/mra/manifest.json')['inputs']))
            else:
                publish(supplemental,'mra/'+name,'mra/'+TOF_NAMES.get(name,name),hashes.get(name))
        for name in ('mip.png','metrics.csv','tof_to_T1_ras.txt','vessel_score_to_T1.nii.gz','coverage_to_T1.nii.gz'):
            if (folder/name).exists() and name not in hashes:
                publish(supplemental,'mra/'+name,'mra/'+TOF_NAMES.get(name,name))
        for rel in ('mni/mra/mni_mra_qc.png','mra/mni_mra_qc.png','comparison/mni_mra_qc.png'):
            if (supplemental/rel).exists():
                publish(supplemental,rel,'mni/mra/mni_mra_qc.png')
                publish(supplemental,rel,'comparison/mni_mra_qc.png')
                break
        for name in ['mip.png','mra_qc.png']:
            if (folder/name).is_file():
                publish(supplemental,'mra/'+name,'comparison/'+name,hashes.get(name))
    if qc is not None and (qc/'final.json').exists():
        manifest=read(qc/'final.json')
        require('sub-'+manifest['subject']+'_'+src.name==prefix and manifest['final'] and
                manifest['files'][prefix+'_desc-UKB_idp.csv']==sha(src/'idp'/(prefix+'_desc-UKB_idp.csv')),
                'Wrong QC products')
        for name, h in manifest['files'].items():
            if name.endswith('.png'):
                require(name==Path(name).name,'Unsafe QC name')
                publish(qc,name,'comparison/'+name,h)
    elif qc is not None:
        # A plain QC folder must be bound to this visit by its manifest.
        manifest=read(qc/'qc_manifest.json')
        require(manifest['visit']==prefix and manifest['source_receipt']==sha(src/'mni/finalized.json'),
                'QC subject or visit differs')
        for name,h in manifest['files'].items():
            require(name==Path(name).name and name.endswith('.png'),'Unexpected QC file')
            publish(qc,name,'comparison/'+name,h)
    if rows and (out/'func/networks').is_dir():
        from fnit.head_regress.delivery import network_manifest
        network_manifest(out)
        for row in report:
            if row[1].startswith('func/networks/') and row[1].endswith('_metadata.json'):
                row[2]=sha(out/row[1])
    if compact:
        from fnit.head_regress.compact import compact_surface
        removed=set(compact_surface(out))
        report=[row for row in report if row[1] not in removed]
    table(out/'validation/native_files.tsv',[['source','file','sha256'],*sorted(report)],'\t')


def verify(root):
    """Verify the whole file set, including the column/visit and map bindings."""
    root=Path(root).resolve(strict=True)
    files = root/'validation/files.sha256'
    entries=[s.split('  ',1) for s in files.read_text(encoding='utf-8').splitlines()]
    disk={p.relative_to(root).as_posix() for p in root.rglob('*') if p.is_file() and p!=files}
    require(len(entries)==len(disk) and {p for h,p in entries}==disk,'File set changed')
    for h,p in entries:
        require(sha(safe(root,p))==h,'Checksum mismatch '+p)
    receipt=read(root/'validation/delivery.json')
    if receipt['idp_sha256'] is not None:
        cv=read(root/'idp/coverage.json')
        require(cv['sha256']==receipt['idp_sha256']==sha(safe(root/'idp',cv['table'])),'IDP mismatch')
    vox=records(root/'mni/voxel_files.tsv')
    require(len(vox)==receipt['total_maps']==len({r['file'] for r in vox}),'Voxel index mismatch')
    hashes={p:h for h,p in entries}
    for r in vox:
        require(hashes.get(r['file'])==r['sha256'],'Voxel checksum')
    if receipt.get('bold_regression') is not None:
        from fnit.head_regress.delivery import verify_delivery
        require(verify_delivery(root)==receipt['bold_regression'],'BOLD regression receipt changed')
    return receipt


def layout_report(out, peer, rows, prefix, index):
    info=dict(implementation='HEAD original software', template='FNIT-compatible layout',
              note='Values and processing methods originate exclusively from the specified HEAD visit.',
              method_notes=['MSMSulc', 'Conditional ASL maps have no absolute calibration',
                            'Identical AD and L1 aliases are represented by L1',
                            'Original intermediate working trees remain in the source archive.'])
    if (out/'mra').is_dir():
        info['mra']={'method':read(out/'mra/qc.json').get('model'),
                     'vesselness':'Model response, not calibrated probability',
                     'coverage':'TOF acquisition support, separate from the intracranial mask'}
    if peer is not None:
        cv=read(peer/'idp/coverage.json')
        require(cv['subject']+'_'+cv['session']==prefix,'Wrong comparison visit')
        file=safe(peer/'idp',cv['table'])
        require(sha(file)==cv['sha256'],'Comparison table changed')
        with file.open(encoding='utf-8-sig',newline='') as fp:
            ref=list(csv.reader(fp))
        require(not rows or (ref[0]==HEADER and [r[:2] for r in ref[1:]]==[r[:2] for r in rows]),
                'Field or component names differ in comparison visit')
        reference={r['file']:r for r in records(peer/'mni/voxel_files.tsv')}
        target=set(reference)
        actual={r['file'] for r in index}
        info['metadata_differences']={r['file']:[k for k in ('label','group','shape','resolution_mm')
                                      if str(r[k])!=reference[r['file']][k]] for r in index if r['file'] in target}
        info['metadata_differences']={k:v for k,v in info['metadata_differences'].items() if v}
        info.update(idp_names_match=True if rows else None, shared_voxel_files=len(target & actual),
                    peer_only_voxel_files=sorted(target-actual), original_only_voxel_files=sorted(actual-target),
                    availability_disagreements=sum((a[2]=='nan')!=(b[2]=='nan') for a,b in zip(rows,ref[1:])))
    write(out/'validation/layout.json',info)


def convert(source, destination=None, *, mra=None, peer=None, qc=None, supplement=None, compact=False):
    source=Path(source).resolve(strict=True)
    subject,session=source.parent.name,source.name
    prefix=subject+'_'+session
    require(re.fullmatch('sub-[A-Za-z0-9]+',subject) and re.fullmatch('ses-[A-Za-z0-9]+',session),
            'Expected source ending in sub-<ID>/ses-<visit>')
    label=subject if compact else subject+'-FNIT_Head_orig'
    dest=Path(destination) if destination else source.parents[2]/'head'/label/session
    require(not dest.exists() and not dest.is_symlink(),'The destination must be new')
    dest=dest.resolve()
    require(dest.parent.name==label and dest.name==session,'Destination visit mismatch')
    peer=Path(peer).resolve(strict=True) if peer else None
    qc=Path(qc).resolve(strict=True) if qc else None
    extra=Path(mra).resolve(strict=True) if mra else source if (source/'mra/qc.json').exists() else None
    supplement=Path(supplement).resolve(strict=True) if supplement else None
    for path in (source,peer,qc,extra,supplement):
        if path:
            require(path!=dest and path not in dest.parents and dest not in path.parents,'Overlapping paths')
    if extra:
        require(extra.parent.name==subject and extra.name==session,'Wrong MRA visit')
        require(extra==source or not (source/'mra/qc.json').exists(),'Two MRA sources')
        missing=extra/'logs/mra.missing.json'
        if missing.is_file():
            require(read(missing).get('status')=='missing' and not (extra/'mra').exists()
                    and not (extra/'mni/mra').exists(), 'Conflicting MRA state')
            extra=None
    locked=read(source/'mni/finalized.json')
    require(locked.get('mni_outside')==[] and 'idp' in locked,'Source not finalized')
    has_table=locked['idp'] is not None
    cv=read(source/'idp/coverage.json') if has_table else {'sha256':None}
    if has_table:require(locked['idp']['sha256']==cv['sha256'],'Source IDP mismatch')
    else:require(not (source/'idp/coverage.json').exists(),'Ambiguous image-only archive')
    dest.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent,prefix='.layout-') as tmp:
        out=Path(tmp)/session
        out.mkdir()
        (out/'comparison').mkdir()
        if has_table:
            meta,rows=tables(source,out,subject,session)
        else:
            meta=dict(subject=subject,session=session,schema=0,available=0,scalar_available=0,
                      network_available=0,sha256=None)
            rows=[]
        index=voxel_maps(source,out,prefix,extra)
        write_native(source,out,prefix,extra,qc,rows,compact)
        if supplement:add_supplements(source,out,supplement,index)
        index.sort(key=lambda r:(r['group'],r['label']))
        table(out/'mni/voxel_files.tsv', [VOXEL_HEADER,*([r[k] for k in VOXEL_HEADER] for r in index)], '\t')
        figures=qc_index(out,index)
        layout_report(out,peer,rows,prefix,index)
        skipped={}
        progress=source/'logs/progress.json'
        if progress.is_file():
            skipped={k:a.get('missing',[]) for k,a in read(progress).items() if a.get('status')=='missing'}
        if not extra:
            skipped['mra']=['No verified 3D angiogram provided']
        selection=dict(session=session,rejected={},eligible=[],status='skipped')
        if extra:
            name=Path(read(extra/'mra/qc.json')['source']).name
            selection.update(source=name,eligible=[name],status='selected')
        else:
            selection.update(reason=skipped['mra'][0])
        write(out/'validation/mra_selection.json',selection)
        write(out/'validation/skipped.json',skipped)
        write(out/'validation/input_selection.json',dict(subject=subject,session=session,skipped=skipped,
              ready=locked['stages'],mra=bool(extra),source_version=cv.get('exporter_version'),
              source_sha256=cv['sha256'],source='HEAD original software'))
        (out/'README_FNIT.md').write_text(
            '# HEAD original software outputs\n\nThis visit uses FNIT-compatible paths. '
            'It was processed with the original HEAD software. See validation/layout.json for differences. '
            'Open qc/index.html for quality control. Use mni/voxel_files.tsv for standard-space maps '
            'and idp/missing.csv for unavailable fields when an IDP schema was supplied.\n',
            encoding='utf-8')
        series={r['label']:list(map(int,r['shape'].split('x'))) for r in index if r['shape'].count('x')==3}
        cifti=out/'mni/func/surface/rest.91k.dtseries.nii'
        if 'surface' in locked['stages']:
            import nibabel as nb
            series['CIFTI']=list(nb.load(cifti).shape)
            require(series['CIFTI']==[series['task-rest_desc-AROMA_bold'][3],91282],'Mismatched surface series')
        receipt={k:meta[k] for k in ('subject','session','schema','available','scalar_available','network_available')}
        receipt.update(idp_sha256=meta['sha256'], qc_figures=figures, maps=Counter(r['group'] for r in index),
                       total_maps=len(index),series=series,
                       verified=datetime.datetime.now().astimezone().isoformat())
        if 'bold' in locked['stages'] or 'surface' in locked['stages'] or any((out/'mni/func').glob('*_bold.nii.gz')):
            from fnit.head_regress.delivery import verify_delivery
            volume_qc=read(out/'func/volume_qc.json')
            if volume_qc.get('sdc')=='none':
                require(volume_qc.get('sdc_applied') is False, 'Missing no-SDC BOLD provenance')
                receipt.update(bold_sdc='none',bold_sdc_applied=False)
            receipt['bold_regression']=verify_delivery(out)
            require(receipt['bold_regression'], 'No regressed BOLD series')
        if compact:
            receipt.update(compact=True,source_sha256=sha(source/'mni/finalized.json'))
            if mra or peer or qc:
                receipt['custom_supplements']=True
        write(out/'validation/delivery.json',receipt)
        data=[sha(p)+'  '+p.relative_to(out).as_posix()+'\n' for p in sorted(out.rglob('*')) if p.is_file()]
        (out/'validation/files.sha256').write_text(''.join(data),encoding='utf-8')
        require(not dest.exists() and read(source/'mni/finalized.json')==locked,'Visit changed during conversion')
        os.rename(out,dest)
    return receipt


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    mode=parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--source',type=Path,help='Archived original HEAD visit')
    mode.add_argument('--verify',type=Path,help='Verify an existing converted visit without writing')
    parser.add_argument('--destination',type=Path,help='New destination visit directory')
    parser.add_argument('--compact',action='store_true',help='Use sub-<ID>/ses-<visit> and retain fsLR series')
    parser.add_argument('--mra',type=Path,help='Optional matching 3D TOF supplement visit')
    parser.add_argument('--peer',type=Path,help='Optional corresponding FNIT visit for layout comparison only')
    parser.add_argument('--qc',type=Path,help='Optional original products directory containing final.json')
    parser.add_argument('--supplement',type=Path,help='Matching completed additional reference maps visit')
    args=parser.parse_args(argv)
    if args.verify:
        result=verify(args.verify)
    else:
        result=convert(args.source,args.destination,mra=args.mra,peer=args.peer,qc=args.qc,
                       supplement=args.supplement,compact=args.compact)
    print(json.dumps(result,indent=2,ensure_ascii=False))


if __name__=='__main__':
    main()
