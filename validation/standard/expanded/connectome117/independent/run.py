"""Time one direct FNIT corrected-DWI-to-matrices call per participant."""

import functools
import os
from pathlib import Path
import socket
import sys
import time
from contextlib import ExitStack
from unittest.mock import patch

import numpy as np
import torch

from fnit import FNIT_UKBconnectomePipeline
from fnit.connectome import pipeline

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from inputs import case, load, parse, save, sha


def tick():
    torch.cuda.synchronize()
    return time.perf_counter()


def instrument(fn, phase, steps):
    @functools.wraps(fn)
    def measured(*args, **kwargs):
        print(time.strftime("%T"), phase, flush=True)
        start = tick()
        value = fn(*args, **kwargs)
        steps[phase] = tick() - start
        return value

    return measured


def setup():
    device = torch.device("cuda:0")
    total = torch.cuda.get_device_properties(device).total_memory
    torch.cuda.set_per_process_memory_fraction(min(0.95, 19e9 / total), device)
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    return device


def run(number, inp, binding, digest, out):
    out.mkdir(parents=True, exist_ok=False)
    dev = setup()
    torch.cuda.reset_peak_memory_stats(dev)
    directory = Path(pipeline.__file__).resolve().parent
    sources = {f.name: sha(f) for f in sorted(directory.glob("*.py"))}
    assert pipeline.CONNECTOME_NUMERICAL_REVISION == "torch-ifod2-act-v3"
    assert "native_runtime.py" not in sources
    steps = {}
    phases = {
        "tensor": "fit_mrtrix_dhollander_tensor",
        "five": "freesurfer_five_tissue",
        "gmwmi": "gmwmi_from_five_tissue",
        "response": "estimate_mrtrix_dhollander",
        "fod": "fit_mrtrix_msmt_csd",
        "normalise": "normalise_mrtrix_three_tissue",
        "track": "probabilistic_tractography",
        "sift2": "estimate_sift2_weights",
        "sample": "sample_streamline_mean_precise",
        "matrices": "build_connectomes",
    }
    with ExitStack() as stack:
        for phase, key in phases.items():
            wrapped = instrument(getattr(pipeline, key), phase, steps)
            stack.enter_context(patch.object(pipeline, key, wrapped))
        start = tick()
        result = FNIT_UKBconnectomePipeline(device=str(dev))(
            **inp,
            response_mask=inp["brain_mask"],
            dwi_to_t1_world=np.asarray(binding["DWI_to_T1"]),
            n_seeds=10000,
            seed=0,
            assignment_radius=4.0,
            checkpoint_dir=None,
        )
        api = tick() - start
    t = tick()
    for name in ("count", "sift2_fbc", "mean_length", "mean_fa"):
        a = result.matrices[name].cpu().numpy()
        np.savetxt(out / (name + ".csv"), a, delimiter=",")
    steps["write"] = tick() - t
    seconds = tick() - start
    tracks = result.tractogram
    n = len(tracks.paths)
    assert set(steps) == {*phases, "write"} and n > 0
    assert tracks.seeds_attempted == 10000 and tracks.accepted_seeds.shape == (n, 3)
    assert tracks.native_provenance["backend"] == "fnit-torch-ifod2-act"
    assert result.cache_status["enabled"] is False
    assert result.sift2_weights.shape == tracks.mean_fa.shape == (n,)
    assert (
        torch.isfinite(result.sift2_weights).all()
        and torch.isfinite(tracks.mean_fa).all()
    )
    assert (
        min(map(len, tracks.paths)) >= 2
        and torch.isfinite(torch.cat(tracks.paths)).all()
    )
    assert all(
        t.device == dev for t in (tracks.endpoints, result.wm_sh, result.sift2_weights)
    )
    assert all(sha(inp[k]) == value for k, value in binding["files"].items())
    assert sources == {f.name: sha(f) for f in sorted(directory.glob("*.py"))}
    data = dict(
        case=number,
        binding=digest,
        host=socket.gethostname(),
        seed=0,
        seeds=10000,
        gpu=torch.cuda.get_device_name(dev),
        torch=str(torch.__version__),
        gpu_ordinal=os.environ.get("CUDA_VISIBLE_DEVICES"),
        source_sha256=sources,
        steps=steps,
        seconds=seconds,
        api=api,
        max_allocated_bytes=torch.cuda.max_memory_allocated(dev),
        max_reserved_bytes=torch.cuda.max_memory_reserved(dev),
        track_count=n,
        length_mm=float(tracks.lengths_mm.mean()),
        fa=float(tracks.mean_fa.mean()),
        tracking=tracks.native_provenance,
        tf32=torch.backends.cuda.matmul.allow_tf32,
        artifacts={f.name: sha(f) for f in out.glob("*.csv")},
    )
    save(out / "final.json", data)
    print("complete", number, n, seconds, steps, flush=True)


if __name__ == "__main__":
    args = parse()
    if args.task != "independent":
        raise ValueError("choose independent")
    for i in args.cases:
        inp, binding = load(args, i)
        run(
            i,
            inp,
            binding,
            sha(args.output / "bindings" / case(i) / "binding.json"),
            args.output / "independent" / case(i),
        )
