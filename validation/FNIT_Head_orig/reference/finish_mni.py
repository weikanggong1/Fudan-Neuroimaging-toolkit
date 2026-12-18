"""Finalize one HEAD session's FSL MNI152 layout after processing and QC.

Dry run by default. --execute moves work files, then discards the approved
nonfunctional, nondiffusion 2 mm scalar intermediates. --restore --execute
only moves retained files back. Both directions are safe to repeat.
Use 'with view(out) as readable:' to run legacy IDP or audit readers.
Warp fields are registration parameters and keep their fitting grids.
"""
from reference_config import CONFIGURED, field_text, check_visit
import argparse
import csv
import hashlib
import json
import math
import os
import re
import stat
import tempfile
import uuid
from collections import Counter
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path


FOLDERS = dict(anat='anat', mra='mra', asl_reg='asl', bianca='bianca', gre_reg='gre', freesurfer='freesurfer',
               fs_extra='fs_extra', tbss='dwi', autoptx='autoptx', bold='func')
MRA_LABELS = frozenset(('MRATOF', 'MRASupport', 'MRAVesselMask', 'MRAVesselScore'))
MRA_NATIVE = ('qc.json', 'metrics.json', 'mra_qc.png', 'mip.png', 'mra_to_t1.mat', 't1_to_mra.mat',
              'metrics.csv','coverage.nii.gz','coverage_to_T1.nii.gz','vessel_score_to_T1.nii.gz','tof_to_T1_ras.txt',
              'angio.nii.gz', 'brain_mask.nii.gz', 'vessel_mask.nii.gz', 'vessel_score.nii.gz',
              'vessel_skeleton.nii.gz', 'angio_to_T1.nii.gz', 'vessel_mask_to_T1.nii.gz')
TRACTS = ('ar_l ar_r atr_l atr_r cgc_l cgc_r cgh_l cgh_r cst_l cst_r fma fmi '
          'ifo_l ifo_r ilf_l ilf_r mcp ml_l ml_r ptr_l ptr_r slf_l slf_r '
          'str_l str_r unc_l unc_r').split()
ALIASES = {
    'tbss/AD_MNI.nii.gz': 'L1_MNI.nii.gz',
    'tbss/AD_skeletonised.nii.gz': 'L1_skeletonised.nii.gz',
    'bianca/T1_to_MNI_linear.mat': '../anat/T1_to_MNI_linear.mat',
    'bianca/MNI_to_T1_warp.nii.gz': '../anat/MNI_to_T1_warp.nii.gz',
}
GRE = {'magnitude_echo1': 'MagnitudeEcho1', 'magnitude_rms': 'MagnitudeRMS',
       'valid_brain': 'T2starFit', 'R2star_Hz': 'R2star', 'T2star_ms': 'T2star',
       'QSM_vendor': 'QSMvendor', 'SWI_vendor': 'SWI'}
# Only these individual paths are eligible for removal, and only on the
# scalar 91 x 109 x 91 FSL grid. FIRST and SIENAX may use a 1 mm grid.
DISCARD = {
    'anat/T1_brain_to_MNI.nii.gz': 'T1w',
    'anat/T2w_brain_to_MNI.nii.gz': 'T2w',
    'anat/FLAIR_brain_to_MNI.nii.gz': 'FLAIR',
    'anat/T1_to_MNI_jac.nii.gz': 'T1w',
    'anat/first/T1_brain_to_std_sub.nii.gz': 'FIRST',
    'anat/sienax/I2std.nii.gz': 'T1w',
    **{'gre_reg/'+k+'_to_MNI.nii.gz': v for k, v in GRE.items()},
}
METRICS = {'anat/T1_to_MNI_jac.nii.gz': field_text('deformation')} if CONFIGURED else {}


def require(test, message):
    if not test:
        raise ValueError(str(message))


def relative(rel):
    p = Path(rel)
    require(not p.is_absolute() and p.parts and '..' not in p.parts, 'Invalid session path '+str(p))
    return p


def resolve(out, rel):
    """Find a session-relative file in its working or final location, without moving it."""
    out, rel = Path(out), relative(rel)
    for base in (out, out/'mni/work', out/'mni/transforms'):
        if (base/rel).exists():
            return base/rel
    return out/rel


def _mirror(source, dest, dirs, *, native=False):
    """Materialize real directories and absolute leaf links, never following links in a walk."""
    for entry in os.scandir(source):
        src, dst = Path(entry.path), dest/entry.name
        if native and entry.name in ('mni', 'idp', 'logs'):
            require(entry.is_dir(follow_symlinks=False), 'Unexpected special directory '+str(src))
            dst.symlink_to(src, target_is_directory=True)
        elif entry.is_dir(follow_symlinks=False):
            if dst not in dirs:
                dst.mkdir(mode=0o700)
                dirs.add(dst)
            _mirror(src, dst, dirs)
        else:
            require(entry.is_file(follow_symlinks=False) or entry.is_symlink(),
                    'Unsupported session entry '+str(src))
            require(not dst.is_symlink() and not dst.exists(), 'Conflicting source '+str(dst))
            dst.symlink_to(src)


@contextmanager
def view(out):
    """Yield a session-shaped path for read-only consumers of a finalized layout.

    Before archival this yields the working session. Afterwards directory
    structure is private to the reader, including func/run.* and surface.
    File symlinks expose the source inodes. Never open them for writing.
    The idp and logs links intentionally allow normal reporting to persist.
    This helper is a path adapter for known readers, not an access sandbox.
    """
    import fcntl
    out = Path(out).resolve(strict=True)
    # Re-entrant callers may already be using the temporary view.
    if (out/'mni').is_symlink():
        real = (out/'mni').resolve(strict=True)
        require(out.parent.parent.parent == real/'.temp' and
                (out.parent.name,out.name) == (real.parent.parent.name,real.parent.name),
                'Unexpected MNI directory symlink')
        yield out
        return
    root = os.open(out, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        fcntl.flock(root, fcntl.LOCK_SH)
        mni = out/'mni'
        layers = [mni/'work',mni/'transforms']
        if not any(p.exists() for p in layers):
            yield out
            return
        require(re.fullmatch(r'ses-[A-Za-z0-9]+', out.name) and
                re.fullmatch(r'sub-[A-Za-z0-9]+', out.parent.name),
                'Expected real sub-*/ses-* output')
        base = mni/'.temp'
        base.mkdir(mode=0o700,exist_ok=True)
        require(stat.S_ISDIR(base.lstat().st_mode), 'Unsafe view root')
        with tempfile.TemporaryDirectory(prefix='read-',dir=base) as temp:
            readable = Path(temp)/out.parent.name/out.name
            readable.mkdir(mode=0o700,parents=True)
            dirs = {readable}
            _mirror(out,readable,dirs,native=True)
            for layer in layers:
                if not layer.exists():
                    continue
                require(stat.S_ISDIR(layer.lstat().st_mode), 'Unsafe archived directory')
                _mirror(layer,readable,dirs)
            try:
                for directory in dirs:
                    directory.chmod(0o500)
                yield readable
            finally:
                for directory in dirs:
                    if not directory.is_symlink() and directory.is_dir():
                        directory.chmod(0o700)
    finally:
        os.close(root)


def read(path):
    require(not path.is_symlink() and path.is_file(), 'Missing or linked file '+str(path))
    return json.loads(path.read_text(encoding='utf-8'))


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(2**20), b''):
            h.update(block)
    return h.hexdigest()


def validate_mra_native(out, receipt=None):
    """Check native and T1-space products and bind their bytes to the MRA receipt."""
    folder = Path(out)/'mra'
    require(not folder.is_symlink() and folder.is_dir(), 'Missing or linked MRA directory')
    require(read(folder/'qc.json').get('pass') is True, 'MRA registration or segmentation failed QC')
    require(isinstance(read(folder/'metrics.json'), dict), 'Invalid MRA metrics')
    files = {}
    for name in MRA_NATIVE:
        p = folder/name
        require(not p.is_symlink() and p.is_file() and p.stat().st_size > 0, 'Invalid MRA product '+str(p))
        files[name] = digest(p)
    if receipt is not None:
        require(receipt.get('step') == 'mra' and receipt.get('checked') == 'mra/qc.json'
                and receipt.get('files') == files, 'MRA products do not match completion receipt')
    return files


def stamp(s):
    # Moving a second name for the same hard-linked inode can change ctime.
    return (s.st_dev, s.st_ino, s.st_mode, s.st_nlink, s.st_size, s.st_mtime_ns)


def inspect_path(out, rel):
    """lstat each component, allowing absent destinations but never linked ancestors."""
    path = out
    for part in relative(rel).parent.parts:
        path = path/part
        try:
            require(stat.S_ISDIR(path.lstat().st_mode), 'Unsafe directory '+str(path))
        except FileNotFoundError:
            return None
    try:
        return (out/rel).lstat()
    except FileNotFoundError:
        return None


def idle(out):
    busy = list((out/'logs').glob('active-*'))
    for rel in ('idp/.exporting', 'mni/.publishing'):
        if inspect_path(out, rel) is not None:
            busy.append(out/rel)
    require(not busy, 'Active workers or publishers '+str(busy))


def grid(path):
    import nibabel as nb
    import numpy as np
    im = nb.load(path)
    for mm, dims in ((1, (182, 218, 182)), (2, (91, 109, 91))):
        if im.shape[:3] != dims:
            continue
        affine = np.diag([-mm, mm, mm, 1.])
        affine[:3, 3] = (90, -126, -72)
        if np.allclose(im.affine, affine, atol=.001, rtol=0) and np.allclose(im.header.get_zooms()[:3], mm):
            return mm, im
    raise ValueError('Unexpected MNI grid '+str(path))


def cifti_info(out, path):
    """Check both fsLR and the embedded MNI volume of the dense time series."""
    import nibabel as nb
    import numpy as np
    qc = read(out/'surface/qc.json')
    image = nb.load(path)
    require(isinstance(image,nb.Cifti2Image) and image.shape==(qc['frames'],91282), path)
    series = image.header.get_axis(0)
    brain = image.header.get_axis(1)
    affine = np.diag([-2.,2.,2.,1.])
    affine[:3,3] = (90,-126,-72)
    require(math.isclose(float(series.step),float(qc['TR_s']),abs_tol=.0001) and
            tuple(brain.volume_shape)==(91,109,91) and
            np.allclose(brain.affine,affine,rtol=0,atol=.001), 'CIFTI TR or subcortical grid')
    counts = dict(total=91282,volume=int(brain.volume_mask.sum()),surface=int(brain.surface_mask.sum()))
    require(counts==qc['grayordinates'] and counts['volume']+counts['surface']==91282
            and min(counts.values())>0, 'CIFTI grayordinates')
    return dict(shape=list(image.shape),resolution_mm=2,grayordinates=counts,
                volume_shape=list(map(int,brain.volume_shape)),TR_s=float(series.step))


def table_metrics(table):
    """Read cached structural measurements from current CSV or historical TSV."""
    csv_format = table.suffix.lower()=='.csv'
    require(csv_format or table.suffix.lower()=='.tsv','Unknown IDP table format')
    with table.open(encoding='utf-8-sig',newline='') as f:
        rows = csv.reader(f,delimiter=',' if csv_format else '\t')
        header = next(rows)
        expected = ['UKB field id','IDP name','Value'] if csv_format else [
            'UKB Field id','IDP的名字','具体的IDP数值']
        require([s.strip().casefold() for s in header]==[s.casefold() for s in expected],
                'Unknown scalar table columns')
        metrics = {}
        for row in rows:
            require(len(row)==3,'Unexpected scalar table row')
            field,_,value = row
            if field not in METRICS.values():
                continue
            number = float(value)
            if math.isnan(number):
                continue
            require(math.isfinite(number) and metrics.get(field,number)==number,
                    'Conflicting structural QC measurements '+field)
            metrics[field] = number
    return metrics


def validate(out):
    """Bind each published series to its stage receipt and the scalar table to its audit."""
    logs = out/'logs'
    receipts = {}
    for p in logs.glob('*.done.json'):
        stage = p.name[:-10]
        r = read(p)
        require(r['step'] == stage and r['end'] and resolve(out, r['checked']).is_file(), p)
        if stage == 'mra':
            validate_mra_native(out, r)
        receipts[stage] = digest(p)
    progress = logs/'progress.json'
    if progress.exists() or (logs/'driver.json').exists():
        state = read(progress)
        for k, v in state.items():
            require(v['status'] in ('missing','skipped') or
                    (k in receipts and (v['status']=='done' or (k=='autoptx' and v['status']=='partial'))),
                    'Incomplete stage '+k)
    for p in logs.glob('*.binding.json'):
        require(p.name[:-13] in receipts, 'Unfinished worker '+p.name)
    if 'autoptx' in receipts:
        q = read(out/'autoptx/summary.json')
        require(q['completed']==len(TRACTS) and 0<q['success']<=len(TRACTS) and
                q['success']+q.get('empty',0)+q.get('failed',0)==len(TRACTS),
                'Incomplete AutoPtx')
    if 'surface' in receipts:
        require(resolve(out,'surface/rest.91k.dtseries.nii').is_file(), 'Missing surface CIFTI series')
    check_visit(out)
    metrics = {}
    idp = {'sha256': None}
    if CONFIGURED:
        idp = read(out/'idp/coverage.json')
        table = out/'idp'/relative(idp['table'])
        require(table.parent == out/'idp' and not table.is_symlink() and not idp.get('errors') and
                digest(table) == idp['sha256'], 'Invalid IDP table or extraction errors')
        metrics = table_metrics(table)
    products = {}
    for stage, folder in FOLDERS.items():
        rel = 'mni/'+folder+'/manifest.json'
        if inspect_path(out, rel) is None and stage not in receipts:
            continue
        m = read(out/rel)
        require(stage in receipts and m['receipt'] == receipts[stage] and
                m['stage'] == stage and m['files'], 'Stale MNI output '+stage)
        if stage == 'anat':
            require(.88 <= m['qc']['brain_mask_dice'] <= 1, 'T1 MNI registration QC')
        if stage == 'mra':
            require({x['label'] for x in m['files']} == MRA_LABELS, 'Incomplete MRA MNI maps')
        mm = 2 if stage in ('tbss', 'autoptx', 'bold') else 1
        for r in m['files']:
            path = relative(r['relative_path'])
            image = out/'mni'/path
            key = (stage, r['label'])
            require(path.parent == Path(folder) and r['stage'] == stage and
                    key not in products and int(r['resolution_mm']) == mm and
                    not image.is_symlink() and image.is_file() and image.stat().st_size, path)
            products[key] = r
    return receipts, products, idp['sha256'], metrics


def verify_1mm(out, record):
    """Re-read every 1 mm product used to authorize an irreversible removal."""
    import numpy as np
    p = out/'mni'/record['relative_path']
    meta = read(p.with_name(p.name[:-7]+'.json'))
    mm, im = grid(p)
    require(mm == 1 and im.ndim == 3 and list(im.shape) == meta['Shape'] and
            meta['SpatialReference'] == 'MNI152NLin6Asym' and
            '_res-1_desc-'+record['label']+'_' in p.name and
            np.allclose(im.get_qform(), im.affine, atol=.0001) and
            np.allclose(im.get_sform(), im.affine, atol=.0001) and
            digest(p) == record['sha256'], 'Invalid 1 mm image '+str(p))
    a = np.asanyarray(im.dataobj)
    require(np.isfinite(a).all() and np.count_nonzero(a) == meta['nonzero'] > 0, p)
    return dict(path='mni/'+record['relative_path'], sha256=record['sha256'], resolution_mm=1)


def candidates(out):
    """Source names produced by the individual HEAD stages. No wildcard removals."""
    for rel in DISCARD:
        yield rel, rel.split('/')[0], 'scalar'
    for rel in ('anat/T1_to_MNI_linear.mat', 'anat/T1_to_MNI_coeff.nii.gz',
                'anat/T1_to_MNI_warp.nii.gz', 'anat/MNI_to_T1_warp.nii.gz',
                'anat/first/T1_brain_to_std_sub.mat', 'anat/sienax/I2std.mat',
                'anat/sienax_ukb/I2std.mat', 'anat/sienax/I2std_inv.mat', 'anat/sienax/I2std.avscale',
                'bianca/T1_to_MNI_linear.mat', 'bianca/MNI_to_T1_warp.nii.gz',
                'tbss/FA_to_MNI_warp_s1.nii.gz', 'tbss/FA_to_MNI_warp_s2.nii.gz',
                'tbss/FA_warp_squared.nii.gz', 'tbss/FA_int.txt','tbss/FA_to_MNI_warp.msf',
                'tbss/FA_to_MNI.mat', 'tbss/FA_to_MNI_warp.nii.gz', 'tbss/MNI_to_FA_warp.nii.gz'):
        yield rel, rel.split('/')[0], 'transforms'
    for k in ('valid_brain', 'T2star_ms', 'QSM_vendor', 'QSMcsf', 'QSMcsfCoverage'):
        yield 'gre_reg/'+k+'_to_MNI1.nii.gz', 'gre_reg', 'work'
    for name in ['support', 'skeleton'] + [k+s for k in 'FA MD MO L1 L2 L3 AD RD ICVF OD ISOVF'.split()
                                            for s in ('_MNI', '_skeletonised')]:
        yield 'tbss/'+name+'.nii.gz', 'tbss', 'work'
    for tract in TRACTS:
        for name in ('tractsNorm', '0/density', '1/density'):
            yield 'autoptx/'+tract+'/'+name+'.nii.gz', 'autoptx', 'work'
    # The 91k CIFTI carries the subcortical MNI signal inside its BrainModelAxis.
    # The GIFTI time series are vertex-indexed only and remain in surface/.
    yield 'surface/rest.91k.dtseries.nii', 'surface', 'cifti'
    if inspect_path(out, 'func/qc.json') is not None:
        run = read(out/'func/qc.json')['work_dir']
        require(re.fullmatch(r'run\.[a-zA-Z0-9]+', run), 'Invalid BOLD run directory')
        yield 'func/clean_mni.nii.gz', 'bold', 'work'
        for name in ('clean_mni', 'mni_mask', 'mni_unmasked', 'aroma/melodic_IC_thr_MNI2mm'):
            yield 'func/'+run+'/'+name+'.nii.gz', 'bold', 'work'


def audit_index(path):
    """A restore may only use a matching archive record, including a pending move."""
    known = {}
    if path.exists():
        s = path.lstat()
        require(stat.S_ISREG(s.st_mode) and s.st_nlink == 1, 'Unsafe layout journal')
        with path.open(encoding='utf-8') as f:
            for line in f:
                record = json.loads(line)
                if record.get('event') == 'plan' and record.get('action') == 'archive':
                    known[record['destination']] = record['sha256']
    return known


def plan(out, restore):
    receipts, products, table_sha, metrics = ({}, {}, None, {}) if restore else validate(out)
    log = out/'mni/layout.jsonl'
    previous = audit_index(log)
    qcpath = out/'mni/structural_qc.json'
    qc = read(qcpath) if qcpath.exists() else {}
    if not restore:
        for field in METRICS.values():
            if field in qc:
                require(metrics.get(field)==qc[field]['value'], 'Structural QC cache mismatch '+field)
    items, verified, hashes = [], {}, {}
    for rel, stage, role in candidates(out):
        archive = 'mni/'+('transforms' if role == 'transforms' else 'work')+'/'+rel
        orig, saved = inspect_path(out, rel), inspect_path(out, archive)
        # A fallback hard-link move may have been interrupted after link(2)
        # and before unlink(2). Only an audited pair of the same inode can resume.
        pending = bool(orig and saved)
        if pending:
            require(archive in previous and stamp(orig)==stamp(saved) and orig.st_nlink>=2,
                    'Both locations populated '+rel)
        src, dst, s = (archive, rel, saved) if restore else (rel, archive, orig)
        if s is None:
            if saved:
                require(archive in previous, 'Untracked archive '+archive)
            continue
        require(restore or stage in receipts, 'Missing completion receipt for '+stage)
        p = out/src
        item = dict(source=src, destination=dst, stage=stage, size=s.st_size, nlink=s.st_nlink,
                    inode=s.st_ino, action='restore' if restore else 'archive')
        if stat.S_ISLNK(s.st_mode):
            target = os.readlink(p)
            require(ALIASES.get(rel) == target, 'Unexpected link '+src)
            reference = os.path.normpath(str(Path(rel).parent/target))
            require(resolve(out, reference).is_file(), 'Broken link '+src)
            item.update(link=target, sha256=hashlib.sha256(os.fsencode(target)).hexdigest())
        else:
            require(stat.S_ISREG(s.st_mode) and s.st_size > 0, 'Invalid file '+src)
            key = stamp(s)
            if key not in hashes:
                hashes[key] = digest(p)
            item['sha256'] = hashes[key]
            if role == 'cifti':
                item.update(**cifti_info(out,p))
            elif role != 'transforms':
                mm, im = grid(p)
                item.update(resolution_mm=mm, shape=list(im.shape))
                if role == 'work' and stage not in ('bold','tbss','autoptx'):
                    require(mm==1, 'Unexpected 2 mm working image '+src)
                if role == 'scalar':
                    require(im.ndim == 3, 'Expected scalar map '+src)
                    if mm == 2:
                        require(not restore and s.st_nlink == 1, 'Cannot discard linked or archived map '+src)
                        product = (stage, DISCARD[rel])
                        if product not in verified:
                            verified[product] = verify_1mm(out, products[product])
                        item.update(action='discard', destination=None, validated_by=verified[product])
                        if rel in METRICS:
                            field = METRICS[rel]
                            value = float(metrics[field])
                            require(math.isfinite(value), 'Missing structural IDP '+field)
                            proof = dict(value=value, sha256=item['sha256'])
                            require(qc.get(field, proof) == proof, 'Structural QC changed '+field)
                            qc[field] = proof
                            item.update(field=field, value=value, table_sha256=table_sha)
        if restore or pending:
            require(previous.get(archive) == item['sha256'], 'Unverified archive '+archive)
        if pending:
            item['resume_link'] = True
        require(stamp(p.lstat()) == stamp(s), 'Changed during planning '+src)
        items.append((item, stamp(s)))
    # Resolve known alias targets first. Irreversible operations always come last.
    items.sort(key=lambda v: (v[0]['action'] == 'discard', v[0].get('resume_link',False), 'link' in v[0]))
    return items, qc, table_sha


@contextmanager
def directory(root, rel, create=False):
    """Open the parent by individual components without following any directory link."""
    fd = os.dup(root)
    try:
        for part in relative(rel).parent.parts:
            if create:
                try:
                    os.mkdir(part, 0o700, dir_fd=fd)
                except FileExistsError:
                    pass
            sub = os.open(part, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=fd)
            os.close(fd)
            fd = sub
        yield fd
    finally:
        os.close(fd)


def save_qc(root, out, qc):
    if not qc:
        return
    path = out/'mni/structural_qc.json'
    if path.exists():
        require(read(path) == qc, 'Refusing to replace existing structural QC')
        return
    with directory(root, 'mni/structural_qc.json') as fd:
        tmp = '.structural-'+uuid.uuid4().hex
        stream = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600, dir_fd=fd)
        with os.fdopen(stream, 'w', encoding='utf-8') as f:
            json.dump(qc, f, indent=2, allow_nan=False)
            f.write('\n')
            f.flush()
            os.fsync(f.fileno())
        os.link(tmp, path.name, src_dir_fd=fd, dst_dir_fd=fd, follow_symlinks=False)
        os.unlink(tmp, dir_fd=fd)
        require(read(path) == qc, 'QC readback error')


def move(source_fd, name, destination_fd, expected):
    """Same-device move preserving hard links. Never replace another directory entry."""
    import ctypes
    import errno
    rename = getattr(ctypes.CDLL(None, use_errno=True), 'renameat2', None)
    if rename is not None:
        if rename(source_fd, os.fsencode(name), destination_fd, os.fsencode(name), 1) == 0:
            return
        code = ctypes.get_errno()
        if code not in (errno.ENOSYS, errno.EOPNOTSUPP, errno.EINVAL):
            raise OSError(code, os.strerror(code), name)
    # Older compute nodes or filesystems may lack RENAME_NOREPLACE. Make
    # the second name first and check both names before releasing the first.
    os.link(name, name, src_dir_fd=source_fd, dst_dir_fd=destination_fd, follow_symlinks=False)
    linked = expected[:3]+(expected[3]+1,)+expected[4:]
    for fd in (source_fd, destination_fd):
        require(stamp(os.stat(name, dir_fd=fd, follow_symlinks=False)) == linked,
                'Unexpected change while linking '+name)
    os.unlink(name, dir_fd=source_fd)


def commit(root, item, expected):
    src = item['source']
    name = Path(src).name
    with directory(root, src) as parent:
        def check():
            require(stamp(os.stat(name, dir_fd=parent, follow_symlinks=False)) == expected,
                    'Changed after preflight '+src)
        check()
        if item['action'] == 'discard':
            require(src in DISCARD and item['resolution_mm'] == 2 and item['nlink'] == 1 and
                    stat.S_ISREG(expected[2]) and item['validated_by']['resolution_mm'] == 1, src)
            proof = item['validated_by']
            with directory(root, proof['path']) as published:
                fd = os.open(Path(proof['path']).name,os.O_RDONLY|os.O_NOFOLLOW,dir_fd=published)
                with os.fdopen(fd,'rb') as stream:
                    h = hashlib.sha256()
                    for chunk in iter(lambda:stream.read(2**20),b''):
                        h.update(chunk)
                    require(h.hexdigest()==proof['sha256'],'Replacement changed '+proof['path'])
            check()
            os.unlink(name, dir_fd=parent)
        else:
            with directory(root, item['destination'], create=True) as dest:
                check()
                if item.get('resume_link'):
                    require(expected[3]>=2 and
                            stamp(os.stat(name,dir_fd=dest,follow_symlinks=False))==expected,
                            'Pending hard link changed '+name)
                    os.unlink(name,dir_fd=parent)
                    expected = expected[:3]+(expected[3]-1,)+expected[4:]
                else:
                    move(parent, name, dest, expected)
                require(stamp(os.stat(name, dir_fd=dest, follow_symlinks=False)) == expected,
                        'Move verification failed '+name)


def finish(out, execute=False, restore=False):
    import fcntl
    out = Path(out).absolute()
    require(out == out.resolve(strict=True) and re.fullmatch(r'ses-[A-Za-z0-9]+', out.name)
            and re.fullmatch(r'sub-[A-Za-z0-9]+', out.parent.name), 'Expected real sub-*/ses-* output')
    for folder in (('logs', 'mni', 'idp') if CONFIGURED else ('logs','mni')):
        require(stat.S_ISDIR((out/folder).lstat().st_mode), 'Missing or unsafe directory '+folder)
    root = os.open(out, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    journal = None
    run = uuid.uuid4().hex
    try:
        fcntl.flock(root, fcntl.LOCK_EX | fcntl.LOCK_NB)
        idle(out)
        items, qc, table_sha = plan(out, restore)
        counts = dict(Counter(v['action'] for v, _ in items))
        summary = dict(run=run, execute=execute, restore=restore, actions=counts,
                       bytes_discard=sum(v['size'] for v, _ in items if v['action'] == 'discard'),
                       idp_sha256=table_sha)
        def record(event, **details):
            line = json.dumps(dict(event=event, time=datetime.now(timezone.utc).isoformat(),
                                   **details), allow_nan=False, ensure_ascii=False)
            if journal:
                journal.write(line+'\n')
                journal.flush()
                os.fsync(journal.fileno())
            else:
                print(line)
        if execute and items:
            with directory(root, 'mni/layout.jsonl') as fd:
                raw = os.open('layout.jsonl', os.O_WRONLY | os.O_CREAT | os.O_APPEND | os.O_NOFOLLOW,
                              0o600, dir_fd=fd)
                journal = os.fdopen(raw, 'a', encoding='utf-8')
                s = os.fstat(raw)
                require(stat.S_ISREG(s.st_mode) and s.st_nlink == 1, 'Unsafe layout journal')
            idle(out)
            if not restore:
                save_qc(root, out, qc)
        record('start', **summary)
        for item, expected in items:
            record('plan', run=run, **item)
            if execute:
                if item['action'] == 'discard':
                    idle(out)
                commit(root, item, expected)
                record('committed', run=run, **item)
        record('complete', **summary)
        if journal:
            print(json.dumps(summary))
        return summary
    finally:
        if journal:
            journal.close()
        os.close(root)


if __name__ == '__main__':
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True, help='Derivative sub-*/ses-* directory')
    parser.add_argument('--execute', action='store_true', help='Apply changes and log to mni/layout.jsonl')
    parser.add_argument('--restore', action='store_true', help='Move retained work files and transforms back')
    args = parser.parse_args()
    finish(args.out, execute=args.execute, restore=args.restore)
