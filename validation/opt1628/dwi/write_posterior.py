"""Isolate compression from sampling with one measured full FNIT posterior."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter
import argparse
import json

import nibabel as nib
import numpy as np
from measure import digest


def replay(pair, output):
    output.mkdir(parents=True)
    run = json.loads((pair/'paired.json').read_text())
    assert not run['different'] and run['base']['task'] == 'bedpostx'
    mask = np.asarray(nib.load(pair/'base/nodif_brain_mask.nii.gz').dataobj) > 0
    inputs = {}
    for name, checksum in run['base']['outputs'].items():
        if name.startswith('merged_'):
            src = pair/'base'/name
            assert digest(src) == checksum
            im = nib.load(src)
            inputs[name] = (im, np.asarray(im.dataobj)[mask])
    assert len(inputs)==6
    times = []
    for i, workers in enumerate((1,3,3,1)):
        folder = output/str(i)
        folder.mkdir()

        def write(name):
            im, voxels = inputs[name]
            volume = np.zeros(im.shape, dtype=np.float32)
            volume[mask] = voxels
            nib.save(nib.Nifti1Image(volume, im.affine, header=im.header.copy()), folder/name)

        start = perf_counter()
        if workers == 1:
            for name in inputs:
                write(name)
        else:
            with ThreadPoolExecutor(workers) as pool:
                list(pool.map(write, inputs))
        seconds = perf_counter()-start
        print(i, workers, seconds, flush=True)
        edited = {k:digest(folder/k) for k in inputs}
        if i == 0:
            serial = edited
        assert edited == serial
        times.append(dict(workers=workers,seconds=seconds))
    return dict(timing=times, paired=digest(pair/'paired.json'), hashes=edited, script=digest(Path(__file__)))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('pair', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    result = replay(args.pair, args.output)
    (args.output/'summary.json').write_text(json.dumps(result,indent=2)+'\n')
