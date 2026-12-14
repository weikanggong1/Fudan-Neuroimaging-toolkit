"""Inspect all disagreeing 52-frame decisions after independent fitting."""
import argparse
import json
from pathlib import Path

import numpy as np

from measure import digest


def disagreements(pair, reference, data):
    measured = json.loads((pair / 'paired.json').read_text())
    official = json.loads((reference / 'reference.json').read_text())
    assert digest(reference / 'reference.json') == measured['reference_receipt']
    assert official['inputs'] == measured['edited']['inputs']
    assert not measured['different']
    assert digest(data / 'bval') == official['inputs']['bval']
    bvals = np.loadtxt(data / 'bval').ravel()
    assert len(bvals) == 52
    decision, scores, hashes = [], [], {}
    for directory, stem, bound in [
        (reference, 'native', official['outputs']),
        (pair / 'edited', 'fnit', measured['edited']['outputs']),
    ]:
        for suffix, out in [('outlier_map', decision), ('outlier_n_stdev_map', scores)]:
            path = directory / f'{stem}.eddy_{suffix}'
            value = digest(path)
            # The archived official receipt covers the binary map but not its
            # signed deviations. Record the latter now and check all decisions.
            if path.name in bound:
                assert value == bound[path.name]
            else:
                assert path.name == 'native.eddy_outlier_n_stdev_map'
            hashes[path.name] = value
            out.append(np.loadtxt(path, skiprows=1))
        assert np.isfinite(scores[-1]).all()
        assert decision[-1].shape[0] == len(bvals)
        assert np.array_equal(scores[-1] < -4, decision[-1])
    original, candidate = decision
    assert original.shape == candidate.shape
    rows = []
    for frame, plane in np.argwhere(original != candidate):
        rows.append(dict(frame=int(frame), plane=int(plane), b=float(bvals[frame]),
                         error='FP' if candidate[frame, plane] else 'FN',
                         official_z=float(scores[0][frame, plane]),
                         fnit_z=float(scores[1][frame, plane])))
    for shell in (1000, 2000):
        for error in ('FP', 'FN'):
            total = sum(abs(x['b']-shell)<100 and x['error']==error for x in rows)
            assert total == measured['outliers_'+str(shell)][error.lower()]
    return dict(disagreements=rows, hashes=hashes, receipt=digest(pair/'paired.json'),
                scorer=digest(Path(__file__)), decisions=int(original.size))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for key in ('pair','reference','data'):
        p.add_argument(key,type=Path)
    args=p.parse_args()
    print(json.dumps(disagreements(args.pair, args.reference, args.data), indent=2, allow_nan=False))
