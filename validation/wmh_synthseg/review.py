"""Recheck an archived official GPU run against one completed FNIT process."""
import argparse
import json
from pathlib import Path
import platform
import subprocess
import sys
from time import perf_counter

import nibabel as nib
import numpy as np

from validation.fsgpu_1213 import digest, validate_receipt
from validation.standard.metrics import compare


CHECKPOINT = 'WMH-SynthSeg_v10_231110.pth'
EXPECTED = '0ece39dd651357aa95222fc4d45fa32d00f11e763d2583cae3f869989ce35988'


def measure(source, candidate, weights):
    """Time the full child process separately from API + save."""
    worker = Path(__file__).with_name('run_case.py')
    if candidate.exists():
        raise FileExistsError(candidate)
    input_sha = digest(source)
    if weights.stat().st_size != 790531383 or digest(weights) != EXPECTED:
        raise ValueError('Unexpected checkpoint')
    start = perf_counter()
    subprocess.run([sys.executable, '-B', str(worker), str(source), str(candidate),
                    str(weights)], check=True)
    elapsed = perf_counter() - start
    details = json.loads((candidate / 'measurement.json').read_text())
    record = dict(details, input_sha=input_sha, wall_s=elapsed, host=platform.node(),
                  entry=digest(worker), model_sha=EXPECTED, returncode=0,
                  output=digest(candidate / 'fnit.nii.gz'))
    with (candidate / 'receipt.json').open('x') as stream:
        json.dump(record, stream, allow_nan=False)


def verify(source, reference, candidate, weights):
    """Require the same full-volume input, FP32 policy, host and GPU model."""
    receipt = json.loads((reference / 'timing.json').read_text())
    subject = receipt['subject']
    validate_receipt(receipt, 'FNIT_WMHSynthSeg', subject, reference)
    if (receipt['inputs'] != [digest(source)] or receipt['models'] != {CHECKPOINT: EXPECTED}
            or weights.stat().st_size != 790531383 or digest(weights) != EXPECTED):
        raise ValueError('Input or checkpoint mismatch')
    proof = receipt['proof']
    record = json.loads((candidate / 'measurement.json').read_text())
    case = json.loads((candidate / 'receipt.json').read_text())
    if (case['input_sha'] != receipt['inputs'][0] or case['model_sha'] != EXPECTED
            or case['output'] != digest(candidate / 'fnit.nii.gz') or case['returncode'] != 0
            or case['host'] != receipt['host'] or case['entry'] != digest(Path(__file__).with_name('run_case.py'))
            or not (case['wall_s'] > record['fnit_s'])
            or not all(case[key] == value for key, value in record.items())):
        raise ValueError('Candidate evidence mismatch')
    if (proof['tf32'] is not False or proof['conv_dtype'] != 'float32' or proof['conv3d'] != 38
            or record['tf32'] is not False or record['crop'] is not False
            or record['gpu'] != proof['gpu'] or record['torch'] != proof['version']
            or receipt['host'] != platform.node()):
        raise ValueError('Expected the same host, GPU model, PyTorch build and full-view FP32 settings')
    if not (0 < record['allocated'] <= record['reserved'] <= 20_000_000_000):
        raise ValueError('Invalid FNIT memory record')
    if not (record['fnit_s'] > 0 and all(t > 0 for t in record['steps'].values())
            and abs(record['fnit_s'] - sum(record['steps'].values())) < 1e-8):
        raise ValueError('Invalid FNIT timings')
    left, right = candidate / 'fnit.nii.gz', reference / 'native.nii.gz'
    a, b = nib.load(left), nib.load(right)
    if (not np.array_equal(a.affine, b.affine) or a.shape != b.shape
            or a.get_data_dtype() != np.float32 or b.get_data_dtype() != np.float32):
        raise ValueError('Mismatched output grids or data types')
    scores = compare(left, right, 'labels')
    return dict(wall_s=case['wall_s'], wall_ratio=receipt['seconds']/case['wall_s'],
                reference_s=receipt['seconds'], fnit_s=record['fnit_s'],
                ratio=receipt['seconds']/record['fnit_s'], steps=record['steps'],
                allocated=record['allocated'], reserved=record['reserved'],
                value=scores['dice'], lesion_dice=scores['per_label'].get('77'),
                n=scores['n'], unequal=scores['unequal'], per_label=scores['per_label'],
                same_file=digest(left) == digest(right))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for item in ('source', 'reference', 'candidate', 'weights'):
        parser.add_argument(item, type=Path)
    parser.add_argument('--measure', action='store_true', help='Run FNIT first in a new directory')
    args = parser.parse_args()
    if args.measure:
        measure(args.source, args.candidate, args.weights)
    result = verify(args.source, args.reference, args.candidate, args.weights)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
