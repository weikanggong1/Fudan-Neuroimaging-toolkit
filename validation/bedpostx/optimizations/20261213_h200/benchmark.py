"""Run paired, deterministic BEDPOSTX checks from a local checkout.

Example usage, fixed inputs, timings and interpretation are in README.md.
"""
import argparse
from collections import defaultdict
from contextlib import contextmanager
import importlib.util
import json
from pathlib import Path
import statistics
import sys
import time

import nibabel as nib
import numpy as np
import torch

from reference import MAPS, PROTOCOLS, SEEDS, digest, identity, roi_path


BASELINE_SHA = "a1b2f8fd430168149c00788292ae5226bda01854df8065929feb2fd4ab52cc51"
median = statistics.median


def baseline(path):
    if digest(path) != BASELINE_SHA:
        raise ValueError("Expected BEDPOSTX from commit 760d6eea")
    spec = importlib.util.spec_from_file_location("bedpostx_baseline", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    # Same eager fallback as the frozen standard benchmark. No global change.
    module._cuda_energy = lambda: module._energy
    return module


@contextmanager
def profile(module, times):
    """Instrument the initialiser and sampler at boundaries outside capture."""
    def timed(name, function):
        def wrapper(*args, **kwargs):
            torch.cuda.synchronize()
            start = time.perf_counter()
            result = function(*args, **kwargs)
            torch.cuda.synchronize()
            times[name] += time.perf_counter() - start
            return result
        return wrapper
    init, sampler = module._initial_state, module._sample_chunk
    module._initial_state = timed("initialization", init)
    module._sample_chunk = timed("fit", sampler)
    try:
        yield
    finally:
        module._initial_state, module._sample_chunk = init, sampler


def fit(module, roi, out, config):
    times = defaultdict(float)
    torch.cuda.reset_peak_memory_stats()
    with profile(module, times):
        torch.cuda.synchronize()
        start = time.perf_counter()
        result = module.TorchBEDPOSTX(device="cuda:0", **config)(roi, out)
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - start
    if result.nvoxels != 512 or result.nsamples != config["njumps"] // config["sample_every"]:
        raise ValueError("Unexpected posterior dimensions")
    files = {p.name: digest(p) for p in sorted(out.glob("*.nii.gz"))}
    if len(files) != 13:
        raise ValueError("Missing output")
    return dict(seconds=elapsed, init_s=times["initialization"],
                sampling_s=times["fit"] - times["initialization"],
                io_and_post_s=elapsed - times["fit"], peak_bytes=torch.cuda.max_memory_allocated(),
                reserved_bytes=torch.cuda.max_memory_reserved(), outputs=files)


def execute(a):
    from fnit.bedpostx import core
    old = baseline(a.baseline_core)
    torch.cuda.set_device(0)
    torch.cuda.set_per_process_memory_fraction(
        min(1., 19e9 / torch.cuda.get_device_properties(0).total_memory), 0)
    burn, jumps, interval = PROTOCOLS[a.protocol]
    config = dict(nfibres=2, model=1, burnin=burn, njumps=jumps, sample_every=interval,
                  ard_weight=1., seed=SEEDS[0], chunk_size=16384)
    meta = dict(baseline_core=BASELINE_SHA, candidate_core=digest(core.__file__),
                script=digest(__file__), torch=torch.__version__, cuda=torch.version.cuda,
                gpu=torch.cuda.get_device_name(), config=config)
    dest = a.out / a.protocol
    dest.mkdir(parents=True, exist_ok=False)
    (dest/"meta.json").write_text(json.dumps(meta, indent=2))
    roi = roi_path(a.standard_run, a.cases[0])
    for name, module in (("candidate", core), ("baseline", old)):
        # Exercise the exact model without consuming a measured repeat.
        print("warmup", name, flush=True)
        fit(module, roi, dest/"warmup"/name, dict(config, burnin=10, njumps=interval))
    for n in a.cases:
        roi = roi_path(a.standard_run, n)
        case = dest / f"{n:02d}"
        record = dict(case=n, inputs=identity(roi))
        order = [("baseline", old), ("candidate", core)]
        if n % 2 == 0:
            order.reverse()
        for name, module in order:
            record[name] = fit(module, roi, case/name, config)
            print(a.protocol, n, name, record[name]["seconds"], flush=True)
        if record["baseline"]["outputs"] != record["candidate"]["outputs"]:
            raise ValueError(f"Eager and graph files differ in case {n}")
        (case/"paired.json").write_text(json.dumps(record, indent=2))


def compare(left, right):
    l, r = nib.load(left), nib.load(right)
    if l.shape != (8, 8, 8) or l.shape != r.shape or not np.allclose(l.affine, r.affine, atol=1e-3, rtol=0):
        raise ValueError("Grid mismatch")
    x, y = [img.get_fdata().ravel() for img in (l, r)]
    if not (np.isfinite(x).all() and np.isfinite(y).all()):
        raise ValueError("Nonfinite data")
    err = abs(x-y)
    return dict(r=float(np.corrcoef(x, y)[0, 1]), mae=float(err.mean()),
                rmse=float(np.sqrt(np.mean(err**2))), p99=float(np.percentile(err, 99)),
                max_abs=float(err.max()))


def review(a):
    from fnit.bedpostx import core
    root = a.out / a.protocol
    metadata = json.loads((root/"meta.json").read_text())
    if metadata["candidate_core"] != digest(core.__file__):
        raise ValueError("The benchmarked source differs from the local module")
    summaries = []
    for n in a.cases:
        case = root / f"{n:02d}"
        row = json.loads((case/"paired.json").read_text())
        if row["case"] != n or row["inputs"] != identity(roi_path(a.standard_run, n)):
            raise ValueError("Wrong case or changed inputs")
        for key in ("baseline", "candidate"):
            if row[key]["outputs"] != {p.name: digest(p) for p in (case/key).glob("*.nii.gz")}:
                raise ValueError("Stale posterior files")
        if len(row["baseline"]["outputs"]) != 13 or row["baseline"]["outputs"] != row["candidate"]["outputs"]:
            raise ValueError("Output mismatch")
        row["identical_files"] = len(row["candidate"].pop("outputs"))
        row["output_sha256"] = row["baseline"].pop("outputs")
        scores = row["scores"] = {}
        row["reference"] = []
        controls = [a.reference/a.protocol/f"{n:02d}"/str(seed) for seed in SEEDS]
        for folder, seed in zip(controls, SEEDS):
            receipt = json.loads((folder/"receipt.json").read_text())
            if (receipt["case"] != n or receipt["protocol"] != a.protocol or receipt["seed"] != seed
                    or receipt["inputs"] != row["inputs"] or receipt["reference_s"] <= 0):
                raise ValueError("FSL input, case, protocol or timing mismatch")
            if receipt["maps"] != {k: digest(folder/f"mean_{k}samples.nii") for k in MAPS}:
                raise ValueError("FSL map mismatch")
            row["reference"].append({k: receipt[k] for k in ("seed", "reference_s", "executable", "maps")})
        for k in MAPS:
            filename = f"mean_{k}samples.nii"
            left, right = [p/filename for p in controls]
            scores[k] = dict(fnit=compare(case/"candidate"/(filename+".gz"), left),
                             fsl_repeat=compare(right, left))
        row["baseline_ratio"] = row["baseline"]["seconds"]/row["candidate"]["seconds"]
        row["fsl_ratio"] = row["reference"][0]["reference_s"]/row["candidate"]["seconds"]
        summaries.append(row)
    def center(fn):
        return median(fn(item) for item in summaries)
    overview = dict(n=len(summaries), identical_files=sum(x["identical_files"] for x in summaries),
                    baseline_ratio=center(lambda x: x["baseline_ratio"]),
                    fsl_ratio=center(lambda x: x["fsl_ratio"]),
                    reference_s=center(lambda x: x["reference"][0]["reference_s"]))
    for name in ("baseline", "candidate"):
        overview[name] = {k: center(lambda x: x[name][k]) for k in (
            "seconds", "init_s", "sampling_s", "io_and_post_s")}
        for key in ("peak_bytes", "reserved_bytes"):
            overview[name][key] = max(x[name][key] for x in summaries)
    for k in MAPS:
        overview[k] = {source: {m: center(lambda x: x["scores"][k][source][m])
                                for m in ("mae", "rmse", "r", "p99", "max_abs")}
                       for source in ("fnit", "fsl_repeat")}
    report = dict(protocol=a.protocol, metadata=metadata, summary=overview, cases=summaries)
    print(json.dumps(overview, indent=2, allow_nan=False))
    with a.report.open("x") as f:
        f.write(json.dumps(report, indent=2, allow_nan=False)+"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--standard-run", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--baseline-core", type=Path)
    parser.add_argument("--protocol", choices=PROTOCOLS, required=True)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--report", type=Path)
    parser.add_argument("--cases", type=int, nargs="+", default=list(range(1, 11)))
    args = parser.parse_args()
    if len(set(args.cases)) != len(args.cases) or not set(args.cases) <= set(range(1, 11)):
        parser.error("use distinct case numbers from 1 to 10")
    if args.report:
        if not args.reference:
            parser.error("supply the root of the independent FSL runs")
        review(args)
    else:
        if not args.baseline_core:
            parser.error("supply the pinned earlier implementation")
        execute(args)
