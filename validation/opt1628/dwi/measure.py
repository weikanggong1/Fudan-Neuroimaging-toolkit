"""Pair the released and edited DWI APIs under one reserved GPU. No reference imports."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time


def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def measure(args):
    import torch
    import fnit
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    torch.cuda.set_device(0)
    gpu = torch.cuda.get_device_properties(0)
    assert 'H200' in gpu.name
    torch.cuda.set_per_process_memory_fraction(min(1., 20e9/gpu.total_memory), 0)
    src = Path(fnit.__file__).resolve().parent
    assert src == (args.source / 'fnit').resolve()
    if args.task == 'bedpostx':
        from fnit import FNIT_bedpostx
        files = ['data.nii.gz', 'bvals', 'bvecs', 'nodif_brain_mask.nii.gz']
        config = dict(nfibres=2, model=1, burnin=200, njumps=200, sample_every=10,
                      seed=8665904, chunk_size=16384)
        def run():
            return FNIT_bedpostx(device='cuda:0', **config)(args.data, args.dest)
    else:
        from fnit import FNIT_eddy
        from fnit.eddy import EDDYConfig
        files = ['dwi.nii', 'mask.nii', 'acqparams.txt', 'index.txt', 'bvec', 'bval']
        config = dict(niter=2, fwhm_mm=(4., 0.))
        def run():
            return FNIT_eddy(device='cuda:0', config=EDDYConfig(**config)).run(
                *(args.data / n for n in files), out=args.dest/'fnit', gp_seed=12345, ref_scan_no=0)
    assert not args.dest.exists()
    meta = dict(task=args.task, source={str(f.relative_to(src)):digest(f)
                for f in sorted((src/args.task).rglob('*.py'))},
                inputs={n:digest(args.data/n) for n in files},
                torch=torch.__version__, device=gpu.name, threads=torch.get_num_threads(),
                cpus=len(os.sched_getaffinity(0)), config=config, script=digest(Path(__file__)))
    torch.cuda.synchronize()
    start = time.perf_counter()
    run()
    torch.cuda.synchronize()
    meta.update(seconds=time.perf_counter()-start, reserved=torch.cuda.max_memory_reserved(),
                allocated=torch.cuda.max_memory_allocated(), tf32=torch.backends.cuda.matmul.allow_tf32)
    assert 0 < meta['allocated'] <= meta['reserved'] < 20e9
    print(args.task, args.dest.name, meta['seconds'], meta['allocated'], flush=True)
    meta['outputs']={f.name:digest(f) for f in sorted(args.dest.iterdir())}
    (args.dest/'timing.json').write_text(json.dumps(meta, indent=2)+'\n')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('task', choices=['bedpostx','eddy'])
    p.add_argument('data', type=Path)
    p.add_argument('dest', type=Path)
    p.add_argument('--base', type=Path)
    p.add_argument('--edited', type=Path)
    p.add_argument('--reverse', action='store_true')
    p.add_argument('--source', type=Path)
    a = p.parse_args()
    if a.source:
        measure(a)
    else:
        a.dest.mkdir(parents=True)
        jobs = [('base', a.base),('edited',a.edited)]
        for name, path in (jobs[::-1] if a.reverse else jobs):
            env = dict(os.environ, PYTHONPATH=str(path)+os.pathsep+os.environ.get('PYTHONPATH',''))
            subprocess.run([sys.executable, '-Bu', __file__, a.task, str(a.data),
                            str(a.dest/name),'--source',str(path)], env=env, check=True)
