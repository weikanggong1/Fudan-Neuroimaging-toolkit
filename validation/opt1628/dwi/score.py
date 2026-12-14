"""Offline, same-input checks against retained official GPU references."""
import argparse
from pathlib import Path
import json
import numpy as np
import nibabel as nib
from measure import digest


def read(path):
    return json.loads(path.read_text())


def roi(path, mask):
    image = nib.load(path)
    assert image.shape[:3] == mask.shape
    assert np.allclose(image.affine, mask.affine, atol=1e-4, rtol=0)
    values = np.asarray(image.dataobj)[np.asarray(mask.dataobj) > 0]
    assert values.size and np.isfinite(values).all()
    return values


def compare(a, b):
    assert a.shape == b.shape
    a, b = a.astype('d').ravel(), b.astype('d').ravel()
    return dict(n=len(a), r=np.corrcoef(a,b)[0,1], mae=np.abs(a-b).mean(),
                maximum=np.abs(a-b).max())


def positive(a,b):
    assert a.shape == b.shape
    tp,fp,fn = map(int, [(a & b).sum(), (~a & b).sum(), (a & ~b).sum()])
    return dict(tp=tp, fp=fp, fn=fn, dice=(2*tp/(2*tp+fp+fn) if tp+fp+fn else None))


def score(pair, ref, data):
    base, new = [pair/k for k in ('base','edited')]
    assert not base.samefile(new)
    a,b = [read(d/'timing.json')for d in (base,new)]
    assert a['inputs'] == b['inputs'] and a['config'] == b['config']
    assert a['task'] == b['task'] and a['source'] != b['source']
    assert a['outputs'].keys() == b['outputs'].keys()
    assert all(digest(data/k)==v for k,v in a['inputs'].items())
    for directory, metadata in ((base,a),(new,b)):
        assert all(digest(directory/k)==v for k,v in metadata['outputs'].items())
    keys = sorted(k for k in a['outputs'] if not k.endswith('json'))
    difference = [k for k in keys if a['outputs'][k] != b['outputs'][k]]
    report = dict(base=a, edited=b, checked=keys, different=difference, scorer=digest(Path(__file__)))
    if a['task']=='bedpostx':
        meta = read(ref/'paired.json')
        assert meta['status']=='paired' and meta['reference']=='xfibres_gpu'
        assert meta['input_sha256']==digest(data.parent/'inputs.json')
        assert read(data.parent/'inputs.json')['files']==a['inputs']
        verified = next(item['sha256']['fsl'] for item in meta.values()
                        if isinstance(item,dict) and 'sha256' in item and 'fsl' in item['sha256'])
        assert all(digest(ref/'native'/k)==v for k,v in verified.items())
        report.update(reference_receipt=digest(ref/'paired.json'), official_archived_seconds=meta['reference_s'])
        mask = nib.load(data/'nodif_brain_mask.nii.gz')
        for name in ('mean_f1samples','mean_f2samples'):
            first = roi(ref/'native'/(name+'.nii'), mask)
            second = roi(new/(name+'.nii.gz'), mask)
            report[name] = compare(first,second)
            report[name]['support_0.1'] = positive(first>=.1, second>=.1)
    else:
        meta = read(ref/'reference.json')
        assert meta['reference']=='eddy_cuda' and meta['inputs']==a['inputs']
        assert all(digest(ref/k)==v for k,v in meta['outputs'].items())
        report.update(reference_receipt=digest(ref/'reference.json'), official_archived_seconds=meta['seconds'])
        mask = nib.load(data/'mask.nii')
        actual=roi(new/'fnit.nii.gz',mask)
        report['dwi'] = compare(roi(ref/'native.nii',mask), actual)
        report['baseline_vs_edited'] = compare(roi(base/'fnit.nii.gz',mask),actual)
        labels = [np.loadtxt(p,skiprows=1)>0 for p in (ref/'native.eddy_outlier_map',new/'fnit.eddy_outlier_map')]
        report['outliers'] = positive(*labels)
        bvals = np.loadtxt(data/'bval').ravel()
        for shell in (1000,2000):
            rows = abs(bvals-shell) < 100
            report['outliers_'+str(shell)] = positive(*(x[rows]for x in labels))
    return report


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for k in ('pair','reference','data'):
        p.add_argument(k,type=Path)
    args=p.parse_args()
    values=score(args.pair,args.reference,args.data)
    print(json.dumps(values, indent=2, allow_nan=False))
