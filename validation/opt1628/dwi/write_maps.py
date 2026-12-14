"""AB/BA replay of dMRI output compression using complete prior FNIT maps."""
import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import nibabel as nib
import numpy as np
import torch

from fnit.dmri_pipeline import tbss


def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def measure(source, target, branch):
    paths = sorted(source.glob('standard/*.nii.gz'))
    assert len(paths) == 9
    if branch == 'tbss':
        paths += sorted(source.glob('skeleton/*.nii.gz')) + sorted(source.glob('*.nii.gz'))
        assert len(paths) == 22
    loaded = {}
    for p in paths:
        image = nib.load(p)
        loaded[p.relative_to(source)] = nib.Nifti1Image(
            np.array(image.dataobj, order='C'), image.affine, image.header.copy())
    timings = {'serial': [], 'edited': []}
    output = {}
    for i, tag in enumerate(['serial','edited','edited','serial']):
        folder = target / str(i)
        outputs = {folder/k: im for k, im in loaded.items()}
        for parent in {p.parent for p in outputs}:
            parent.mkdir(exist_ok=True, parents=True)
        start = perf_counter()
        if tag == 'serial':
            for p, im in outputs.items():
                nib.save(im, str(p))
        else:
            tbss._save_maps(outputs)
        timings[tag].append(perf_counter()-start)
        hashes = {str(p.relative_to(folder)):digest(p) for p in outputs}
        if output:
            assert output == hashes
        output = hashes
        print(branch, tag, timings[tag][-1], flush=True)
    return dict(seconds=timings, count=len(paths), hashes=output,
                inputs={str(p.relative_to(source)):digest(p) for p in paths})


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('tbss', type=Path)
    p.add_argument('mmorf', type=Path)
    p.add_argument('output', type=Path)
    args = p.parse_args()
    torch.set_num_threads(4)
    args.output.mkdir(parents=True)
    report = dict(threads=torch.get_num_threads(), source=digest(Path(tbss.__file__)),
                  script=digest(Path(__file__)), nibabel=nib.__version__)
    for name in ('tbss', 'mmorf'):
        report[name] = measure(getattr(args, name), args.output/name, name)
    (args.output/'summary.json').write_text(json.dumps(report, indent=2)+'\n')
