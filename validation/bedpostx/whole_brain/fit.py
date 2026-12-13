"""Measure the public FNIT call on one complete native-resolution brain mask."""
import argparse
from dataclasses import asdict
import importlib.util
from pathlib import Path
import sys
import time

import torch
from fnit import FNIT_bedpostx
from fnit.bedpostx import core
from fnit.dtifit import core as tensor_core
from prepare import identity, digest, write


def old_core(path):
    if digest(path) != "a1b2f8fd430168149c00788292ae5226bda01854df8065929feb2fd4ab52cc51":
        raise ValueError("Unexpected baseline source")
    spec = importlib.util.spec_from_file_location("fnit.bedpostx._previous", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    module._cuda_energy = lambda: module._energy
    return module


def fit(root, out, old, seed):
    meta = identity(root)
    module = old_core(old) if old else core
    cls = module.TorchBEDPOSTX if old else FNIT_bedpostx
    torch.cuda.set_device(0)
    props = torch.cuda.get_device_properties(0)
    torch.cuda.set_per_process_memory_fraction(min(1., 19e9/props.total_memory), 0)
    fn = cls(device="cuda:0", seed=seed, chunk_size=16384, **meta["config"])
    print("fit", root.name, out.name, meta["nvoxels"], fn.config, flush=True)
    elapsed = []
    chunk_fn = module._sample_chunk
    init_fn = module._initial_state
    init_times = []

    def init(*args):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        result = init_fn(*args)
        end.record()
        init_times.append((start, end))
        return result

    def chunk(*args):
        start = time.perf_counter()
        result = chunk_fn(*args)
        torch.cuda.synchronize()
        seconds = time.perf_counter() - start
        elapsed.append((len(args[0]), seconds))
        print("chunk", len(elapsed), len(args[0]), round(seconds, 3), flush=True)
        return result

    module._initial_state = init
    module._sample_chunk = chunk
    try:
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        result = fn(root/"input", out)
        torch.cuda.synchronize()
        total = time.perf_counter() - start
    finally:
        module._initial_state = init_fn
        module._sample_chunk = chunk_fn
    init_s = sum(a.elapsed_time(b)/1000 for a, b in init_times)
    fit_s = sum(t for _, t in elapsed)
    if result.nvoxels != meta["nvoxels"] or sum(n for n, _ in elapsed) != result.nvoxels:
        raise ValueError("Incomplete fit")
    outputs = {p.name: digest(p) for p in sorted(out.glob("*.nii.gz"))}
    if len(outputs) != (19 if fn.config.model == 2 else 13):
        raise ValueError("Incomplete output")
    record = dict(config=asdict(fn.config), fnit_s=total, initialization_s=init_s,
                  sampling_s=fit_s-init_s, io_and_post_s=total-fit_s, chunks=elapsed,
                  nvoxels=result.nvoxels, samples=result.nsamples, input_sha256=digest(root/"inputs.json"),
                  outputs=outputs, script=digest(__file__), core=digest(module.__file__),
                  tensor_core=None if old else digest(tensor_core.__file__),
                  gpu=props.name, torch=torch.__version__, tf32=torch.backends.cuda.matmul.allow_tf32,
                  cpu_threads=torch.get_num_threads(), peak_allocated=torch.cuda.max_memory_allocated(),
                  peak_reserved=torch.cuda.max_memory_reserved(), previous_eager=bool(old))
    write(out/"receipt.json", record)
    print("completed", root.name, out.name, total, record["peak_allocated"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--case", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--seed", type=int, default=8665904)
    p.add_argument("--previous-core", type=Path)
    args = p.parse_args()
    fit(args.case, args.out, args.previous_core, args.seed)
