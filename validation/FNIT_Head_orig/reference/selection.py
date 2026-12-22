"""Select one compatible run per HEAD modality without changing the source tree."""
from collections import defaultdict
from pathlib import Path
import json
import re
import tempfile
from contextlib import contextmanager
from functools import lru_cache

import nibabel as nb
import numpy as np

NII = '.nii.gz'
ACQUISITIONS = {'t1': 'anat/*_acq-wholebrain*_T1w', 't2': 'anat/*_T2w',
                'flair': 'anat/*_FLAIR', 'mra': 'anat/*_angio',
                'bold': 'func/*_task-rest*_bold', 'sbref': 'func/*_task-rest*_sbref',
                'dwi': 'dwi/*_dwi', 'reverse': 'fmap/*_dir-*_epi'}


def _need(test, message):
    if not test:
        raise ValueError(str(message))


def _read(p):
    return json.loads(Path(p).read_text(encoding='utf-8-sig'))


def _side(path, ext='.json'):
    return path.with_name(path.name[:-7] + ext)


def _entity(path, key):
    m = re.search(r'(?:^|_)'+key+r'-([^_.]+)(?:_|$)', path.name)
    return m[1] if m else ''


def _rank_run(path):
    x = _entity(path, 'run')
    return int(x) if x.isdigit() else 0


def _grid(a, b):
    return a.shape[:3] == b.shape[:3] and np.allclose(a.affine, b.affine, rtol=0, atol=.001)


def _link(source, target):
    target.parent.mkdir(parents=True, exist_ok=True)
    target.symlink_to(source)


@contextmanager
def _subset(images, folder='anat'):
    # Used only to give the original reader one candidate group at a time.
    with tempfile.TemporaryDirectory(prefix='head-pick-') as td:
        root = Path(td).resolve()
        for p in images:
            _link(p, root / folder / p.name)
            _link(_side(p), root / folder / _side(p).name)
        yield root


def _intended(meta, scan):
    """None = unspecified. An explicit conflicting association is always rejected."""
    refs = meta.get('IntendedFor') or []
    if isinstance(refs, str):
        refs = [refs]
    if not refs:
        return None
    tail = scan.parts[-4:]
    for path in refs:
        ref = Path(str(path).replace('bids::', '')).parts
        if ref and ref[-1] == scan.name and tuple(ref[-4:]) == tail[-min(len(ref), 4):]:
            return True
    return False


def _same_run(a, b):
    return _entity(a, 'run').lstrip('0') == _entity(b, 'run').lstrip('0')


def _fov_score(obj, anatomical):
    zoom = nb.affines.voxel_sizes(obj.affine)
    span = np.asarray(obj.shape[:3]) * zoom
    # A narrow high-resolution slab cannot win over a complete structural scan.
    full = bool(min(span) >= 140 and min(obj.shape[:3]) >= 16)
    return (int(full) if anatomical else 0, min(160., round(float(min(span)), 1)),
            -round(float(max(zoom)), 4), -round(float(np.prod(zoom)), 5))


def _sdc_problem(image, meta):
    pe = meta.get("PhaseEncodingDirection")
    if not isinstance(pe, str) or not re.fullmatch("[ijk]-?", pe):
        return "missing or invalid BOLD PhaseEncodingDirection"
    steps = image.shape["ijk".index(pe[0])] - 1
    if steps < 1:
        return "invalid BOLD phase-encoding dimension"
    try:
        if any(isinstance(meta.get(k), bool) for k in ("EffectiveEchoSpacing", "TotalReadoutTime")):
            return "invalid BOLD readout"
        ees = (float(meta["EffectiveEchoSpacing"]) if "EffectiveEchoSpacing" in meta
               else float(meta["TotalReadoutTime"]) / steps)
        total = float(meta.get("TotalReadoutTime", ees * steps))
    except (KeyError, ValueError, TypeError, OverflowError):
        return "missing or invalid BOLD readout"
    if not (0 < ees < .2 and 0 < total and
            np.isclose(ees * steps, total, rtol=.005, atol=.000001)):
        return "inconsistent BOLD readout"
    return ""


def _check_bold(image, meta):
    tr, te = float(meta['RepetitionTime']), float(meta['EchoTime'])
    _need(str(meta['TaskName']).lower().startswith('rest'), 'non-rest BOLD')
    _need(0 < te < tr and np.isclose(image.header.get_zooms()[3], tr)
          and image.header.get_xyzt_units()[1] == 'sec', 'BOLD TR/TE')
    _need(image.shape[3] >= 2, 'BOLD length')


class Visit:
    """Build a transient BIDS view for the single-run reference readers."""

    def __init__(self, bids, supplemental, sub, ses):
        self.root = bids / sub / ses
        self.extra = supplemental / sub / ses
        self.prefix = sub + '_' + ses + '_'
        self.head = lru_cache(maxsize=None)(self._header)
        self.files = {}
        self.has_t1 = False
        self.skip = {}
        self.seen = {}
        self.audit = {'candidates': {}, 'selected': {}, 'excluded': {}, 'dwi': {},
                      'skipped': self.skip, 'bold_sdc_candidate': 'none'}
        self.files[Path('bids/dataset_description.json')] = bids / 'dataset_description.json'

    def _header(self, p):
        _need(p.name.startswith(self.prefix), 'Wrong visit')
        _need(_side(p).is_file(), 'Missing sidecar')
        m = _read(_side(p))
        _need(isinstance(m, dict), 'Non-object sidecar')
        im = nb.load(str(p))
        _need(im.ndim >= 3 and min(im.shape[:3]) > 1 and np.isfinite(im.affine).all()
              and abs(np.linalg.det(im.affine[:3, :3])) > 1e-8, 'Malformed geometry')
        return im, m

    def put(self, p, name=None):
        base = self.root if p.is_relative_to(self.root) else self.extra
        group = 'bids' if base == self.root else 'supplemental'
        location = Path(group) / p.relative_to(base.parent.parent)
        target = location.with_name(name) if name else location
        _need(p.is_file() and p.resolve().is_relative_to(base.resolve()), 'Invalid file '+p.name)
        _need(target not in self.files or self.files[target] == p, 'Conflicting aliases '+str(target))
        self.files[target] = p

    def volume(self, p, tag=None, gradients=False):
        stem = self.prefix + tag if tag else p.name[:-7]
        for ext in ([NII, '.json', '.bval', '.bvec'] if gradients else [NII, '.json']):
            self.put(_side(p, ext), stem + ext)

    def reject(self, p, reason):
        self.audit['excluded'][p.name] = str(reason)[:230]

    def candidates(self, key, all_paths):
        paths = sorted(all_paths)
        self.audit['candidates'][key] = [p.name for p in paths]
        self.seen[key] = paths
        return paths

    def annotate(self, key, path):
        if path:
            self.audit['selected'][key] = path.name

    def rank(self, p, key):
        im, m = self.head(p)
        _need(im.ndim == (4 if key == 'bold' else 3), 'Invalid image dimensions')
        if key == 'bold':
            _need(_entity(p, 'task') == 'rest', 'Not a task-rest acquisition')
            _check_bold(im, m)
            return (int(im.shape[3]), *_fov_score(im, False))
        if key == 'mra':
            import mra
            with _subset([p]) as root:
                _need(mra.discover(root), 'Not a 3D TOF source')
        if key == 't1':
            _need(_entity(p, 'acq') == 'wholebrain', 'Expected whole-brain T1w')
        kind = str(m.get('ImageType', '')).upper()
        desc = str(m.get('SeriesDescription', '')).upper()
        _need(not re.search(r'\b(?:LOCALIZER|SCOUT|SURVEY|MIP|MINIP)\b', desc.replace('_',' ')),
              'Scout or projection')
        _need(not re.search(r'\b(?:PHASE|ADC|TENSOR|TRACEW)\b', kind), 'Not a magnitude structural image')
        cover = _fov_score(im, key in ('t1', 't2', 'flair'))
        return (cover[0], int(str(m.get('MRAcquisitionType','')).upper() == '3D'),
                int('DERIVED' not in kind), *cover[1:], int('DIS3D' in kind))

    def ordered(self, key):
        paths = self.candidates(key, self.root.glob(ACQUISITIONS[key] + NII))
        good = []
        for path in paths:
            try:
                score = self.rank(path, key)
                good.append((score, -_rank_run(path), str(path), path))
            except (ValueError, OSError, RuntimeError, KeyError, ZeroDivisionError, TypeError,
                    nb.filebasedimages.ImageFileError) as error:
                self.reject(path, error)
        return [item[-1] for item in sorted(good, reverse=True)]

    def anatomy(self):
        for key, tag in [('t1', 'acq-wholebrain_T1w'), ('t2', 'T2w'), ('flair', 'FLAIR'), ('mra', None)]:
            old_files = self.files.copy()
            try:
                choices = self.ordered(key)
                if not choices:
                    self.skip[key] = '无可用采集' if self.seen[key] else '未找到符合要求的输入'
                    continue
                p = choices[0]
                self.annotate(key, p)
                if key != 't1' and not self.has_t1:
                    self.skip[key] = '缺少全脑 T1'
                    continue
                self.volume(p, tag)
            except (ValueError, OSError, KeyError, TypeError, nb.filebasedimages.ImageFileError) as ex:
                self.files = old_files
                self.skip[key] = type(ex).__name__+' '+str(ex)[:180]
                continue
            if key == 't1':
                self.has_t1 = True

    def diffusion(self):
        import dwi_inputs
        scans = self.candidates('dwi', self.root.glob(ACQUISITIONS['dwi'] + NII))
        refs = self.candidates('reverse', self.root.glob(ACQUISITIONS['reverse'] + NII))
        options = []
        for p in scans:
            try:
                self.head(p)
                _need(all(_side(p, ext).is_file() for ext in ('.bval', '.bvec')), 'Missing gradient files')
            except (OSError, ValueError, nb.filebasedimages.ImageFileError) as exc:
                self.reject(p, exc)
                continue
            linked = []
            label = _entity(p,'acq')
            for reverse in refs:
                if _entity(reverse,'acq') != label:
                    continue
                try:
                    _, m = self.head(reverse)
                    link = _intended(m,p)
                    if link is False:
                        continue
                    if link is None:
                        if not _same_run(p, reverse):
                            continue
                        matches = [q for q in self.seen['dwi'] if _entity(q,'acq') == label and
                                   _same_run(q, reverse)]
                        if len(matches) != 1:
                            continue
                    linked.append((link is True, reverse))
                except (OSError, ValueError, nb.filebasedimages.ImageFileError) as exc:
                    self.reject(reverse, exc)
            direct = [rev for matched, rev in linked if matched]
            linked = direct or ([linked[0][1]] if len(linked) == 1 else [])
            last = '不符合研究扩散要求'
            for reverse in linked + [None]:
                try:
                    info = dwi_inputs.classify(p, reverse)
                    last = str(info.get('reason', last))
                    if not info['eligible']:
                        continue
                    picked = reverse if info.get('topup') else None
                    score = (int(info['mode'] == 'NODDI'), int(picked is not None),
                             int(info['b1000']), int(info['b0']), -_rank_run(p))
                    options.append((score, p, picked, info))
                except (OSError, KeyError, TypeError, ValueError, RuntimeError,
                        nb.filebasedimages.ImageFileError) as exc:
                    last = str(exc)
            if not any(o[1] == p for o in options):
                self.reject(p, last)
        # Exclude empty/truncated runs before choosing among competing diffusion scans.
        for _, p, rev, info in sorted(options, key=lambda row: row[0], reverse=True):
            validation = dwi_inputs.classify(p, rev, signal=True)
            if validation['eligible']:
                break
            self.reject(rev or p, validation['reason'])
        else:
            self.skip['dwi'] = '缺少合格的研究用 b0 和 b1000 扩散采集'
            return
        mode = info['mode']
        self.audit['dwi'] = info
        self.annotate('dwi', p)
        self.volume(p, 'acq-'+mode+'_dwi', True)
        if rev:
            self.annotate('reverse', rev)
            tag = 'acq-'+mode+'_dir-'+_entity(rev,'dir')+'_epi'
            self.volume(rev, tag)
            if _side(rev, '.bval').is_file():
                self.put(_side(rev, '.bval'), self.prefix+tag+'.bval')

    def bold(self):
        ranked = self.ordered('bold')
        sbrefs = self.candidates('sbref', self.root.glob(ACQUISITIONS['sbref']+NII))
        fields = sorted((self.root/'fmap').glob('*_acq-bold*_fieldmap.nii.gz'))
        mags = sorted((self.root/'fmap').glob('*_acq-bold*_magnitude.nii.gz'))
        options = []
        for p in ranked:
            sb, pair = None, None
            for q in sbrefs:
                try:
                    if _entity(q, 'task') != 'rest':
                        continue
                    shape, meta = self.head(q)
                    association = _intended(meta,p)
                    if association is False or (association is None and not _same_run(p,q)):
                        continue
                    if association is None and not _entity(p,'run') and len(ranked)>1:
                        continue
                    if shape.ndim == 3 and _grid(shape, self.head(p)[0]):
                        sb = q
                        break
                except (ValueError, OSError, nb.filebasedimages.ImageFileError) as exc:
                    self.reject(q, exc)
            if sb is None and self.head(p)[0].shape[3] < 30:
                self.reject(p, 'BOLD fewer than 30 volumes without matched SBRef')
                continue
            for hz in fields:
                try:
                    image, metadata = self.head(hz)
                    if (metadata.get('Units') != 'Hz' or _intended(metadata,p) is not True or
                            image.ndim != 3):
                        continue
                    matching = [mag for mag in mags if hz.name[:-len('_fieldmap.nii.gz')] ==
                                mag.name[:-len('_magnitude.nii.gz')]]
                    if len(matching) != 1:
                        continue
                    mag = matching[0]
                    other, mag_meta = self.head(mag)
                    if (other.ndim == 3 and _grid(image, other) and _intended(mag_meta,p) is not False):
                        pair = hz, mag
                        break
                except (ValueError, OSError, nb.filebasedimages.ImageFileError) as exc:
                    self.reject(hz, exc)
            options.append((p,sb,pair))
        if not options:
            self.skip['bold'] = '无合格的静息态 BOLD'
            return
        # Keep the existing ranking within each eligible class. A reverse b0
        # is a TOPUP candidate, never evidence that a correction was delivered.
        usable = [v for v in options if not _sdc_problem(*self.head(v[0]))]
        p,sb,pair = next((v for v in usable if v[2]), (usable or options)[0])
        self.annotate('bold',p)
        self.annotate('sbref',sb)
        if not self.has_t1:
            self.skip['bold'] = '缺少全脑 T1'
            return
        problem = _sdc_problem(*self.head(p))
        if problem:
            pair = None
        self.audit['bold_sdc_metadata_issue'] = problem
        self.audit['bold_sdc_candidate'] = ('none' if problem else 'gre' if pair
            else 'topup' if self.audit['dwi'].get('topup') else 'none')
        self.volume(p,'task-rest_bold')
        if sb:
            self.volume(sb,'task-rest_sbref')
        if pair:
            self.volume(pair[0],'acq-bold_fieldmap')
            self.volume(pair[1],'acq-bold_magnitude')

    def gre(self):
        import susceptibility
        groups = defaultdict(list)
        for f in sorted((self.root/'anat').glob('*_MEGRE.nii.gz')):
            groups[f.name.split('_echo-')[0]].append(f)
        options = []
        for paths in groups.values():
            try:
                for p in paths:
                    self.head(p)
                with _subset(paths) as view:
                    _,_,echoes = susceptibility.discover(view)
                score = (len(echoes),
                         sum(bool(e['phase']) for e in echoes))
                options.append((score, paths, next(p for p in paths if p.name == echoes[0]['magnitude'])))
            except (KeyError, StopIteration, ValueError, OSError, TypeError,
                    nb.filebasedimages.ImageFileError) as exc:
                self.reject(paths[0], exc)
        if options:
            _, paths, ref = max(options, key=lambda row:row[0])
            self.annotate('gre',ref)
            for p in paths:
                self.volume(p)
        else:
            self.skip['gre'] = '缺少同一次采集的有效多回波 GRE'
            ref = None
        scanner = self.extra/'scanner'
        for key,tags in (('qsm', ('QSM',)),('swi', ('SWIcombined','SWI')),('delta', ('DeltaP',))):
            candidates = [p for tag in tags for p in sorted(scanner.glob('*_'+tag+NII))
                          if '_echo-' not in p.name]
            valid = []
            for p in self.candidates(key,candidates):
                try:
                    im,meta = self.head(p)
                    _need(im.ndim == 3, 'Not a 3D image')
                    if key == 'qsm':
                        _need(str(meta.get('Units','')).lower() in ('ppb','ppm') and
                              meta.get('UnitsConfirmed',True) is True, 'Unconfirmed units')
                    if ref is not None:
                        _need(_grid(im,self.head(ref)[0]), 'GRE grid mismatch')
                        if len(groups)>1 or (_entity(p,'run') and _entity(ref,'run')):
                            _need(_entity(ref,'run') and _same_run(p,ref), 'GRE run mismatch')
                    valid.append(p)
                except (ValueError, OSError, nb.filebasedimages.ImageFileError) as exc:
                    self.reject(p,exc)
            if valid:
                if key == 'swi':
                    valid.sort(key=lambda p: '_SWIcombined.' not in p.name)
                self.annotate(key,valid[0])
                if ref is not None:
                    self.volume(valid[0])
                else:
                    self.skip[key] = '缺少可匹配的多回波 GRE，保留候选记录'
            elif key == 'qsm' or candidates:
                self.skip[key] = '缺少与首回波网格一致的合法输入'

    def perfusion(self):
        scanner = self.extra/'scanner'
        audit = self.extra/'asl_dicom.json'
        folders = (self.root/'perf',self.extra/'perf_pending',scanner)
        pool = [p for parent in folders for p in sorted(parent.glob('*')) if p.is_file()
                and (parent != scanner or '_ASL' in p.name)]
        self.audit['candidates']['asl'] = [p.name for p in pool if p.name.endswith(NII)]
        if not pool:
            self.skip['asl']='未找到 ASL'
            return
        parts = defaultdict(dict)
        for p in pool:
            if p.name.endswith(NII):
                tag = p.name[:-7].split('_')[-1]
                parts[(p.parent,_entity(p,'run'))][tag] = p
        selections = []
        for (directory,run),part in parts.items():
            source = part.get('asl') or part.get('ASLsubtraction')
            if not source:
                continue
            if directory == scanner and 'ASLM0' not in part:
                continue
            members = [p for p in pool if p.parent == directory and _entity(p,'run') == run]
            selections.append((source,members))
        if not selections:
            self.skip['asl']='没有完整的同组 ASL 和 M0'
            return
        if not audit.is_file():
            if len(selections) != 1:
                self.skip['asl'] = 'Multiple ASL runs require a matching acquisition audit'
                return
            primary, chosen = selections[0]
        else:
            proof = _read(audit)
            ledger = proof.get('images_sha256', {})
            matches = [s for s in selections if s[0].name in ledger and
                       (s[0].parent == scanner) == (proof.get('mode') == 'scanner')]
            if len(matches) != 1:
                self.skip['asl'] = 'Cannot identify the audited ASL run'
                return
            primary, chosen = matches[0]
            if primary.parent != scanner:
                for p in pool:
                    if p.parent == scanner and p.name in ledger and p.name.endswith(NII):
                        chosen.extend((p, _side(p)))
            _need(set(ledger).issubset({p.name for p in chosen}), 'Missing audited ASL inputs')
            self.put(audit)
        self.annotate('asl',primary)
        for f in chosen:
            self.put(f)

    def select(self, view):
        (view/'bids'/self.root.parent.name/self.root.name).mkdir(parents=True, exist_ok=True)
        self.anatomy()
        self.diffusion()
        self.bold()
        self.gre()
        self.perfusion()
        for alias, source in self.files.items():
            _link(source, view / alias)
        self.audit['files'] = {str(alias): source.name for alias, source in self.files.items()}
        return self.audit
