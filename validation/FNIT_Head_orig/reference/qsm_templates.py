"""Fetch or verify Oxford's pinned one-dimensional CSF reference model.

The pipeline uses reference(directory, samples) offline. Input samples must
already be inside the T1 brain and the 1 mm eroded lateral ventricle mask.
The returned offset retains the input units and sign convention.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import threading
import types
import warnings
from urllib.parse import quote
from urllib.request import urlopen


COMMIT = '41a97c95cdabbddcd10b3f398e7e48d7764c6209'
BASE = 'https://git.fmrib.ox.ac.uk/api/v4/projects/1539/repository/files/'
MODEL = 'Python_Scripts/One_Dim_Mix_Mod/'
# Load dependencies before their importers. The public dispatcher imports both
# inference backends even though the CSF protocol selects method of moments.
FILES = {
    MODEL+'alb_MM_functions.py': (9409, 'e4df507cd55254a3d016fdf08360879aca3bd7b3cf94401c2e444f54abf410af'),
    MODEL+'SIN_init_VB_MM.py': (6512, 'ef302d6b0e6ad3406462c92fc430ef126f5c0adf11e635eb521466740260e55c'),
    MODEL+'SIN_VB_MixMod.py': (24752, 'd386d9559f7975dcf70f83acfb3e986322fd8fb42b326ed0324b4bb21c4f6fd6'),
    MODEL+'Mixture_Model_1Dim.py': (1013, '3e00913a2db58e508da9713cf8cfd74d96a8277ab584545196b99095d6910844'),
    'Mix_Mod_IDPs_CSF.py': (1698, 'fe9209450c80594711d10e43bd390239d78511c231b297352443d1a6abdeb71f'),
}
_LOCK = threading.RLock()


def url(name):
    return BASE+quote('bb_QSM_pipeline/'+name, safe='')+'/raw?ref='+COMMIT


def checked(name, data):
    if (len(data), hashlib.sha256(data).hexdigest()) != FILES[name]:
        raise ValueError('Size or SHA-256 mismatch for '+name)
    return data


def verify(directory):
    """Read exactly the five pinned sources, without using the network."""
    directory = Path(directory)
    loaded = {}
    for name in FILES:
        p = directory/name
        if p.is_symlink() or not p.is_file() or p.stat().st_size != FILES[name][0]:
            raise ValueError('Missing or invalid Oxford resource '+str(p))
        loaded[name] = checked(name, p.read_bytes())
    return loaded


def install(directory):
    """Install only absent resources. Never replace an existing file."""
    directory = Path(directory)
    for name, (size, _) in FILES.items():
        p = directory/name
        if p.exists() or p.is_symlink():
            if p.is_symlink() or not p.is_file():
                raise ValueError('Unexpected resource path '+str(p))
            checked(name, p.read_bytes())
            continue
        with urlopen(url(name), timeout=60) as response:
            payload = checked(name, response.read(size+1))
        p.parent.mkdir(parents=True, exist_ok=True)
        with p.open('xb') as f:
            f.write(payload)
    verify(directory)


def _fit(directory, data, options):
    """Use only verified source bytes, without sys.path changes or cached bytecode."""
    import numpy as np
    import scipy.stats
    sources = verify(directory)
    with _LOCK, warnings.catch_warnings():
        names = [Path(p).stem for p in sources if p.startswith(MODEL)]
        previous = {name: sys.modules.get(name) for name in names}
        # The upstream module calls the removed NumPy alias in its default
        # arguments and during initialization. Restore the process state below.
        needs_alias = 'int' not in vars(np)
        if needs_alias:
            np.int = int
        try:
            for name in names:
                path = MODEL+name+'.py'
                mod = types.ModuleType(name)
                mod.__file__ = str(Path(directory)/path)
                sys.modules[name] = mod
                exec(compile(sources[path], mod.__file__, 'exec'), vars(mod))
            return sys.modules['Mixture_Model_1Dim'].Mixture_Model_1Dim(data, options)
        finally:
            for name, original in previous.items():
                if original is None:
                    sys.modules.pop(name, None)
                else:
                    sys.modules[name] = original
            if needs_alias:
                del np.int


def reference(directory, samples):
    """Return the central Gaussian mean in the input units and the fit diagnostics."""
    import numpy as np
    values = np.asarray(samples).ravel()
    finite = np.isfinite(values)
    data = values[finite & (values != 0)]
    if not data.size or np.ptp(data) == 0:
        raise ValueError('No variation in valid nonzero ventricular QSM samples')
    mean, sd = np.mean(data), np.std(data)
    if not np.isfinite(mean) or not np.isfinite(sd) or sd <= 0:
        raise ValueError('Invalid ventricular QSM distribution')
    opts = dict(Inference='Method of moments', Number_of_Components=3,
                Components_Model=['Gauss', 'InvGamma', '-InvGamma'],
                init_params=[0, 1, 5, 2, -5, 2], init_pi=np.ones(3)/3,
                maxits=300, tol=1.e-8)
    fit = _fit(directory, (data-mean)/sd, opts)
    offset = float(fit['mu1'][0]*sd + mean)
    weights = np.asarray(fit['Mixing Prop.']).ravel()
    if (not np.isfinite(offset) or not np.isfinite(weights).all() or
            weights[0] <= 0 or not np.isclose(weights.sum(), 1.) or
            not np.isfinite(fit['variances'][0]) or fit['variances'][0] <= 0):
        raise ValueError('Degenerate CSF mixture fit')
    qc = dict(oxford_commit=COMMIT, method='Oxford Mix_Mod_IDPs_CSF central Gaussian mean',
              samples=int(values.size), valid_nonzero=int(data.size),
              excluded_nonfinite=int((~finite).sum()), excluded_zero=int((values == 0).sum()),
              mean=float(mean), std=float(sd), median=float(np.median(data)),
              reference=offset, iterations=int(fit['its']), weights=weights.tolist(),
              reached_iteration_limit=bool(fit['its'] > opts['maxits']))
    return offset, qc


def self_test(directory):
    """Exercise the official dispatcher with asymmetric tails and a known shift."""
    import numpy as np
    rng = np.random.default_rng(111)
    x = np.r_[rng.normal(3, 1, 5000), rng.normal(8, .8, 600), rng.normal(-2, .8, 350)]
    offset, qc = reference(directory, np.r_[x, 0., np.nan])
    shifted, _ = reference(directory, x+10)
    if abs(offset-3) > .2 or not np.isclose(shifted-offset, 10, atol=1.e-6, rtol=0):
        raise ValueError('Unexpected Gaussian center or response to a constant shift')
    print(json.dumps(qc, allow_nan=False))


if __name__ == '__main__':
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', required=True, type=Path, help='Project tools/idp/qsm directory')
    parser.add_argument('--verify', action='store_true', help='Only verify, without network access')
    parser.add_argument('--self-test', action='store_true', help='Also run the numerical check')
    args = parser.parse_args()
    if args.verify:
        verify(args.out)
    else:
        install(args.out)
    for filename, (size, checksum) in FILES.items():
        print(checksum, size, filename, url(filename))
    if args.self_test:
        self_test(args.out)
