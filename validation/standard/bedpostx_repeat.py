"""Read 10 paired BEDPOSTX runs and repeat only native xfibres at a second seed."""
import hashlib
import json
from pathlib import Path
import os
import shutil
import subprocess
import time

import nibabel as nib
import numpy as np


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def check(base, output, subject):
    d = base / subject / 'FNIT_bedpostx' / '1'
    record = json.loads((d / 'record.json').read_text())
    native = shutil.which('xfibres')
    if not native or sha(native) != record['executable'] or record['status'] != 'paired':
        raise ValueError(f'Unpaired or changed executable for {subject}')
    folder = output / subject
    folder.mkdir(parents=True, exist_ok=False)
    roi = d / 'roi'
    argv = ['xfibres', '-k', str(roi/'data.nii.gz'), '-m', str(roi/'nodif_brain_mask.nii.gz'),
            '-b', str(roi/'bvals'), '-r', str(roi/'bvecs'), f'--ld={d/"native"}',
            '--forcedir', '--nospat', '--nf=2', '--model=1', '--fudge=1.0', '--burnin=200',
            '--njumps=200', '--sampleevery=10', '--seed=8665904']
    if argv != record['command']:
        raise ValueError(f'Different xfibres protocol for {subject}')
    argv[-1] = '--seed=8665905'
    argv[9] = f'--ld={folder/"second"}'
    with (folder / 'second.log').open('w') as fd:
        t = time.monotonic()
        subprocess.run(argv, stdout=fd, stderr=subprocess.STDOUT, check=True, timeout=120,
                       cwd=folder, env=dict(os.environ, FSLOUTPUTTYPE='NIFTI', CUDA_VISIBLE_DEVICES=''))
        seconds = time.monotonic() - t
    receipt = dict(command=argv, executable=sha(native), seconds=seconds, subject=subject)
    for field in ('f1', 'f2', 'S0', 'd'):
        metric = record['metrics'][field]
        first = d / metric['reference_file']
        second = folder / 'second' / ('mean_' + field + 'samples.nii')
        if sha(first) != metric['reference_sha256']:
            raise ValueError(f'Changed reference at {first}')
        a, b = (nib.load(f).get_fdata() for f in (first, second))
        if a.shape != b.shape or a.shape != (8, 8, 8):
            raise ValueError('Expected a pair of 8x8x8 volumes')
        receipt[field] = dict(native1=sha(first), native2=sha(second), cross_r=metric['r'],
                              cross_mae=metric['mae'], repeat_r=float(np.corrcoef(a.ravel(), b.ravel())[0, 1]),
                              repeat_mae=float(np.abs(a-b).mean()))
    (folder / 'record.json').write_text(json.dumps(receipt, indent=2, allow_nan=False))
    print(subject, receipt['f2']['cross_r'], receipt['f2']['repeat_r'], flush=True)
    return receipt


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('paired', type=Path)
    parser.add_argument('out', type=Path)
    args = parser.parse_args()
    rows = [check(args.paired.resolve(), args.out.resolve(), f'sub-{i:02}')
            for i in range(1,11)]
    summary = {field: {key: float(np.median([row[field][key] for row in rows]))
                       for key in ('cross_r','cross_mae','repeat_r','repeat_mae')}
               for field in ('f1','f2','d','S0')}
    (args.out / 'summary.json').write_text(json.dumps(summary, indent=2, allow_nan=False))
    print(summary)
