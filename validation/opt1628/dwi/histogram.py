"""Time retained PyTorch and fused weighted histograms on a real DWI shell."""
from pathlib import Path
import argparse
import json
import time

import nibabel as nib
import numpy as np
import torch
from fnit.eddy.fsl2111_strict.shell_alignment import _torch_histogram
from fnit.eddy.fsl2111_strict._histogram_cuda import soft_histogram
from measure import digest


def compare(data):
    torch.cuda.set_device(0)
    props = torch.cuda.get_device_properties(0)
    assert 'H200' in props.name
    torch.cuda.set_per_process_memory_fraction(min(1.,20e9/props.total_memory),0)
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True
    bvals = np.loadtxt(data/'bval').ravel()
    img = nib.load(data/'dwi.nii')
    a = torch.as_tensor(np.asarray(img.dataobj,dtype=np.float32),device='cuda')
    valid = torch.as_tensor(np.asarray(nib.load(data/'mask.nii').dataobj)>0,device='cuda')
    xyz = [a[...,np.flatnonzero(v)].mean(-1) for v in (bvals<100,abs(bvals-1000)<100)]
    ranges = [tuple(torch.quantile(v,torch.tensor([.02,.98],device='cuda')).tolist())
              for v in xyz]
    args = (*[v[valid].contiguous() for v in xyz],torch.ones_like(xyz[0][valid]),*ranges,256)
    def run(fn):
        torch.cuda.synchronize()
        start = time.perf_counter()
        for _ in range(100):
            hist = fn(*args)
        torch.cuda.synchronize()
        return time.perf_counter()-start, hist
    expected = _torch_histogram(*args)
    edited = soft_histogram(*args)
    torch.testing.assert_close(expected,edited,atol=1e-11,rtol=1e-12)
    timing = []
    for fn in (_torch_histogram,soft_histogram,soft_histogram,_torch_histogram):
        seconds, hist = run(fn)
        torch.testing.assert_close(expected,hist,atol=1e-11,rtol=1e-12)
        timing.append(seconds)
    import inspect
    return dict(seconds_100=timing, n=int(valid.sum()),gpu=props.name, torch=torch.__version__,
                max_error=float((edited-expected).abs().max()),
                allocated=torch.cuda.max_memory_allocated(),
                inputs={k:digest(data/k) for k in ('bval','dwi.nii','mask.nii')},
                source=digest(Path(inspect.getfile(soft_histogram))),script=digest(Path(__file__)))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('data',type=Path)
    p.add_argument('output',type=Path)
    a=p.parse_args()
    results = compare(a.data)
    print(results, flush=True)
    with a.output.open('x') as f:
        json.dump(results, f, indent=2)
