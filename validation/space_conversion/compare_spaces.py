"""Run paired, public-template FNIT / CBIG / Workbench comparisons.

Linux dependencies: nibabel, NumPy, SciPy, FNIT, Connectome Workbench,
MATLAB, CBIG and FreeSurfer's MATLAB functions and fsaverage surfaces.
The adjacent official.m calls the upstream MATLAB functions unchanged.
Specify --mode reference and then --mode candidate on the same input/output.
Each run writes metrics only after checking the corresponding output images.
"""
import argparse
from contextlib import ExitStack
from functools import wraps
import hashlib
import json
import os
import re
import subprocess
import tempfile
import time
from pathlib import Path
from unittest.mock import patch

import nibabel as nib
import numpy as np
from scipy.io import loadmat, savemat


def digest(path):
    checksum = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            checksum.update(block)
    return checksum.hexdigest()


class Comparison:
    def __init__(self, args):
        self.args = args
        self.root = args.output.resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.assets = args.assets.resolve()
        self.rf = self.assets / 'rf_ants'
        self.atlas = self.assets / 'hcp_2017/resample_fsaverage'
        self.mask = self.rf / 'FSL_MNI152_FS4.5.0_cortex_estimate.nii.gz'
        self.prop = args.cbig / ('stable_projects/registration/Wu2017_RegistrationFusion/bin/final_warps_FS5.3/'
                                 'allSub_fsaverage_to_FSL_MNI152_FS4.5.0_RF_ANTs_avgMapping.prop.mat')
        self.timings = []
        self.cuda = None
        if args.mode == 'candidate' and args.device.startswith('cuda'):
            import torch
            self.cuda = torch.cuda

    def sphere_area(self, space, density, hemi):
        if space == 'fsaverage':
            mesh = {'3k': 'fsaverage4', '10k': 'fsaverage5', '41k': 'fsaverage6', '164k': 'fsaverage'}[density]
            return (self.atlas / f'{mesh}_std_sphere.{hemi}.{density}_fsavg_{hemi}.surf.gii',
                    self.atlas / f'{mesh}.{hemi}.midthickness_va_avg.{density}_fsavg_{hemi}.shape.gii')
        return (self.atlas / f'fs_LR-deformed_to-fsaverage.{hemi}.sphere.{density}_fs_LR.surf.gii',
                self.atlas / f'fs_LR.{hemi}.midthickness_va_avg.{density}_fs_LR.shape.gii')

    def run(self, args, job=None):
        env = dict(os.environ, CBIG_CODE_DIR=str(self.args.cbig), FREESURFER_HOME=str(self.args.freesurfer))
        if job:
            env['FNIT_ORACLE_JOB'] = str(job)
        start = time.perf_counter()
        # The MATLAB Service Host outlives MATLAB and can keep a pipe open.
        with tempfile.TemporaryFile(mode='w+') as stream:
            output = subprocess.run(args, env=env, stdout=stream, stderr=subprocess.STDOUT)
            stream.seek(0)
            log = stream.read()
        if output.returncode:
            raise RuntimeError(log)
        elapsed = time.perf_counter() - start
        if job:
            match = re.search(r'CBIG_SECONDS ([\d.]+)', log)
            self.timings.append({'stage': 'CBIG including MAT save', 'process_s': elapsed,
                                 'function_and_save_s': float(match.group(1))})
        else:
            self.timings.append({'stage': args[1], 'process_s': elapsed})

    def surface(self, paths, src, dst, out, label=False):
        result = []
        for hemi, path in zip('LR', paths):
            first, first_area = self.sphere_area(*src, hemi)
            second, second_area = self.sphere_area(*dst, hemi)
            target = out / f'{hemi}.{"label" if label else "func"}.gii'
            self.run([self.args.workbench, '-label-resample' if label else '-metric-resample',
                      path, first, second, 'ADAP_BARY_AREA', target, '-area-metrics', first_area, second_area])
            result.append(target)
        return result

    def matlab(self, out, job):
        work = out / 'job.json'
        job['output'] = str(out / 'reference.mat')
        work.write_text(json.dumps(job, default=str))
        script = Path(__file__).resolve().with_name('official.m')
        expr = ("try,run('" + str(script).replace("'", "''") +
                "');catch exception,disp(getReport(exception,'extended'));exit(1);end;exit(0);")
        self.run([self.args.matlab, '-nojvm', '-nosplash', '-nodesktop', '-nodisplay', '-r', expr], work)
        return loadmat(job['output'])

    def forward(self, src, density, out, label):
        mesh = {'3k': 'fsaverage4', '10k': 'fsaverage5', '41k': 'fsaverage6', '164k': 'fsaverage'}[density]
        values = self.matlab(out, {'kind': 'forward', 'input': src, 'mesh': mesh,
            'method': 'nearest' if label else 'linear',
            **{side+'_map': self.rf / f'{hemi}.avgMapping_allSub_RF_ANTs_MNI152_orig_to_fsaverage.mat'
               for side, hemi in [('left', 'lh'), ('right', 'rh')]}})
        result = []
        for hemi, side in [('L', 'left'), ('R', 'right')]:
            data = np.asarray(values[side], dtype=np.int32 if label else np.float32)
            image = nib.gifti.GiftiImage(darrays=[nib.gifti.GiftiDataArray(row, intent=1002 if label else 2005)
                                                  for row in data])
            if label:
                for key in np.unique(data):
                    entry = nib.gifti.GiftiLabel(key=int(key), red=1, green=1, blue=1, alpha=1 if key else 0)
                    entry.label = f'ROI {int(key)}' if key else 'Background'
                    image.labeltable.labels.append(entry)
            path = out / f'{hemi}.{"label" if label else "func"}.gii'
            nib.save(image, path)
            result.append(path)
        return result

    def reverse(self, paths, out, label):
        values = {k: nib.load(p).darrays[0].data[None, :] for k, p in zip(('left', 'right'), paths)}
        if label:
            # MATLAB interpn accepts floating input here; integers used by the
            # atlas are exactly representable before the original function call.
            values = {key: data.astype(np.float64) for key, data in values.items()}
        data = out / 'surface.mat'
        savemat(data, values)
        values = self.matlab(out, {'kind': 'reverse', 'input': data, 'mask': self.mask, 'prop': self.prop, 'label': label})
        mask = nib.load(self.mask)
        header = mask.header.copy()
        header.set_data_dtype(np.int32 if label else np.float32)
        path = out / 'canonical.nii.gz'
        nib.save(nib.Nifti1Image(values['volume'].transpose(1, 0, 2), mask.affine, header), path)
        return path

    def cases(self):
        t1, labels = self.args.t1, self.args.labels
        if self.args.label_directions:
            if not self.args.fslr_labels:
                raise ValueError('--fslr-labels requires two independent original left/right label maps')
            projected = self.root / 'mni_labels_fsaverage10k/reference'
            return [
                ('mni_labels_fsaverage10k', labels, 'MNI152', None, 'fsaverage', '10k', None, True),
                ('fsaverage10k_labels_mni2mm', tuple(projected / f'{h}.label.gii' for h in 'LR'),
                 'fsaverage', '10k', 'MNI152', None, t1, True),
                ('fslr32k_labels_mni2mm', tuple(self.args.fslr_labels), 'fsLR', '32k', 'MNI152', None, t1, True)]
        both = lambda space, density: tuple(self.sphere_area(space, density, h)[1] for h in 'LR')
        fsavg = both('fsaverage', '164k')
        fslr = both('fsLR', '32k')
        # A small cortical patch on an exact half-millimetre grid derived from
        # the official reference affine. Integer and half-voxel ties both occur.
        mask = nib.load(self.mask)
        vox = np.argwhere(np.asanyarray(mask.dataobj).squeeze())
        centre = vox[len(vox) // 3]
        start = np.eye(4)
        start[:3, :3] *= 0.5
        start[:3, 3] = centre - 8
        patch = self.root / 'cortical_halfmm_reference.nii.gz'
        if not patch.exists():
            nib.save(nib.Nifti1Image(np.zeros((32, 32, 32), np.uint8), mask.affine @ start), patch)
        cases = [
            ('mni_fsaverage164k', t1, 'MNI152', None, 'fsaverage', '164k', None, False),
            ('mni_fslr32k', t1, 'MNI152', None, 'fsLR', '32k', None, False),
            ('fsaverage164k_mni', fsavg, 'fsaverage', '164k', 'MNI152', None, None, False),
            ('fslr32k_mni2mm', fslr, 'fsLR', '32k', 'MNI152', None, t1, False),
            ('fsaverage41k_fslr32k', both('fsaverage', '41k'), 'fsaverage', '41k', 'fsLR', '32k', None, False),
            ('fslr32k_fsaverage41k', fslr, 'fsLR', '32k', 'fsaverage', '41k', None, False),
            ('mni_labels_fslr32k', labels, 'MNI152', None, 'fsLR', '32k', None, True),
            ('fsaverage164k_mni_halfmm', fsavg, 'fsaverage', '164k', 'MNI152', None, patch, False)]
        for den in ('3k', '10k', '41k'):
            cases.append((f'mni_fsaverage{den}', t1, 'MNI152', None, 'fsaverage', den, None, False))
            cases.append((f'fsaverage{den}_mni2mm', both('fsaverage', den), 'fsaverage', den, 'MNI152', None, t1, False))
        for den in ('59k', '164k'):
            cases.append((f'mni_fslr{den}', t1, 'MNI152', None, 'fsLR', den, None, False))
            cases.append((f'fslr{den}_mni2mm', both('fsLR', den), 'fsLR', den, 'MNI152', None, t1, False))
        if self.args.brain:
            two_frames = self.root / 'T1_and_brain.nii.gz'
            if not two_frames.exists():
                structural, brain = nib.load(t1), nib.load(self.args.brain)
                if not np.array_equal(structural.affine, brain.affine):
                    raise ValueError('The two T1 channel affines must match')
                data = np.stack([np.asanyarray(i.dataobj) for i in (structural, brain)], axis=-1)
                nib.save(nib.Nifti1Image(data, structural.affine, structural.header), two_frames)
            cases.append(('mni_two_frames_fsaverage10k', two_frames, 'MNI152', None, 'fsaverage', '10k', None, False))
        return cases

    def reference(self, src, s, sd, t, td, ref, label, out):
        tmp = out / 'intermediate'
        tmp.mkdir(exist_ok=True)
        if s == 'MNI152':
            if t == 'fsaverage':
                return self.forward(src, td, out, label)
            pair = self.forward(src, '164k', tmp, label)
            return self.surface(pair, ('fsaverage', '164k'), (t, td), out, label)
        if t != 'MNI152':
            return self.surface(src, (s, sd), (t, td), out, label)
        if s == 'fsLR' or sd == '3k':
            src = self.surface(src, (s, sd), ('fsaverage', '164k'), tmp, label)
        path = self.reverse(src, out, label)
        if ref:
            target = out / 'reference.nii.gz'
            self.run([self.args.workbench, '-volume-resample', path, ref, 'ENCLOSING_VOXEL', target])
            if label:
                # Workbench's default NIfTI storage is float32. Check integer
                # identity before writing the comparison's requested int32 type.
                image = nib.load(target)
                floats = np.array(image.dataobj)
                integers = floats.astype(np.int32)
                if not np.array_equal(floats, integers):
                    raise ValueError('Workbench returned a non-integer label')
                header = image.header.copy()
                header.set_data_dtype(np.int32)
                nib.save(nib.Nifti1Image(integers, image.affine, header), target)
            path = target
        return [path]

    def execute(self):
        failures = []
        completed = set()
        if self.args.mode == 'candidate':
            from fnit import FNIT_convert_space, space_conversion
            source_hash = digest(space_conversion.__file__)
        for case_id, src, s, sd, t, td, ref, label in self.cases():
            if self.args.cases and case_id not in self.args.cases:
                continue
            completed.add(case_id)
            run_label = self.args.result_label or ('candidate_cuda' if self.cuda else self.args.mode)
            out = self.root / case_id / run_label
            out.mkdir(parents=True, exist_ok=True)
            print(case_id, flush=True)
            self.timings = []
            if self.cuda:
                self.cuda.synchronize(self.args.device)
                self.cuda.reset_peak_memory_stats(self.args.device)
            start = time.perf_counter()
            if self.args.mode == 'reference':
                paths = self.reference(src, s, sd, t, td, ref, label, out)
            else:
                with ExitStack() as stack:
                    for name in ('_volume_to_fsaverage', '_surface_resample', '_surface_to_volume'):
                        operation = getattr(space_conversion, name)
                        stack.enter_context(patch.object(space_conversion, name, self.timed(operation)))
                    result = FNIT_convert_space(source=src, source_space=s, source_density=sd,
                            target_space=t, target_density=td, reference=ref, label=label,
                            device=self.args.device, assets_dir=self.assets, output_dir=out,
                            wb_command=self.args.workbench)
                paths = result if isinstance(result, tuple) else [result]
                if self.cuda:
                    self.cuda.synchronize(self.args.device)
            record = {'case': case_id, 'end_to_end_s': time.perf_counter() - start,
                      'stages': self.timings, 'files': [p.name for p in paths],
                      'input_sha256': [digest(x) for x in (src if isinstance(src, tuple) else (src,))]}
            if self.args.mode == 'candidate':
                record['device'] = self.args.device
                if self.cuda:
                    record['cuda_peak_memory_allocated_bytes'] = self.cuda.max_memory_allocated(self.args.device)
                    record['cuda_device'] = self.cuda.get_device_name(self.args.device)
                orig = out.parent / 'reference'
                expected = json.loads((orig / 'result.json').read_text())
                if digest(space_conversion.__file__) != source_hash:
                    raise RuntimeError('FNIT source changed during the run')
                record['space_conversion_source_sha256'] = source_hash
                if expected['input_sha256'] != record['input_sha256']:
                    raise ValueError('The candidate and reference input hashes differ')
                record['comparison'] = [self.compare(a, orig / b, label) for a, b in zip(paths, expected['files'], strict=True)]
                if any(row['different'] or row['affine_exact'] is False or row['dtype'] != row['reference_dtype']
                       or row.get('candidate_table_keys') != row.get('reference_table_keys')
                       for row in record['comparison']):
                    failures.append(case_id)
            (out / 'result.json').write_text(json.dumps(record, indent=2))
            print(json.dumps(record), flush=True)
        if self.args.cases and (unknown := set(self.args.cases) - completed):
            raise ValueError('Unknown case(s): ' + ', '.join(sorted(unknown)))
        if self.args.require_exact and failures:
            raise SystemExit('Exact-output comparison failed for ' + ', '.join(failures))

    def timed(self, operation):
        @wraps(operation)
        def measure(*args, **kwargs):
            if self.cuda:
                self.cuda.synchronize(self.args.device)
            start = time.perf_counter()
            result = operation(*args, **kwargs)
            if self.cuda:
                self.cuda.synchronize(self.args.device)
            self.timings.append({'stage': operation.__name__, 'elapsed_s': time.perf_counter() - start})
            return result
        return measure

    @staticmethod
    def compare(actual, expected, label):
        left, right = nib.load(actual), nib.load(expected)
        if isinstance(left, nib.gifti.GiftiImage):
            a, b = [np.stack([v.data for v in img.darrays]) for img in (left, right)]
            affine = None
        else:
            a, b = [np.asanyarray(img.dataobj) for img in (left, right)]
            affine = bool(np.array_equal(left.affine, right.affine))
        if a.shape != b.shape:
            raise ValueError(f'Different shapes {a.shape}, {b.shape}')
        if not np.isfinite(a).all() or not np.isfinite(b).all():
            raise ValueError('Nonfinite output')
        d = a.astype(np.float64) - b
        result = {'shape': a.shape, 'dtype': str(a.dtype), 'reference_dtype': str(b.dtype),
                  'different': int(np.count_nonzero(d)), 'total': d.size, 'affine_exact': affine,
                  'mae': float(np.abs(d).mean()), 'max_abs': float(np.max(np.abs(d))),
                  'relative_l2': float(np.linalg.norm(d.ravel()) / np.linalg.norm(b.astype(np.float64).ravel()))}
        if label:
            result.update(unique_labels=np.unique(a).tolist(), reference_labels=np.unique(b).tolist(),
                          nonbackground=int(np.count_nonzero(a)), reference_nonbackground=int(np.count_nonzero(b)))
            if not np.count_nonzero(b):
                raise ValueError('Degenerate reference label image')
            if isinstance(left, nib.gifti.GiftiImage):
                result['candidate_table_keys'] = sorted(entry.key for entry in left.labeltable.labels)
                result['reference_table_keys'] = sorted(entry.key for entry in right.labeltable.labels)
        return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('assets', 't1', 'labels', 'cbig', 'freesurfer', 'output'):
        parser.add_argument('--' + key, type=Path, required=True)
    parser.add_argument('--mode', choices=['reference', 'candidate'], required=True)
    parser.add_argument('--matlab', default='matlab')
    parser.add_argument('--workbench', default='wb_command')
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--result-label', choices=['baseline', 'candidate', 'candidate_cuda'], help='Alternative candidate output subdirectory.')
    parser.add_argument('--brain', type=Path, help='Brain-extracted version of the T1 for the two-frame comparison.')
    parser.add_argument('--label-directions', action='store_true', help='Run supplementary MNI/fsaverage5/fsLR label cases in a separate output directory.')
    parser.add_argument('--fslr-labels', nargs=2, type=Path, metavar=('LEFT', 'RIGHT'),
                        help='Original Harvard–Oxford fsLR 32k maps generated by the mni_labels_fslr32k reference case.')
    parser.add_argument('--require-exact', action='store_true', help='Exit nonzero after recording all cases if any array, dtype, or affine differs.')
    parser.add_argument('--cases', nargs='+')
    Comparison(parser.parse_args()).execute()
